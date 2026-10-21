"""Extract, validate, and persist one versioned Py-Feat AU bundle."""

import importlib
import importlib.metadata
import json
import sys
from pathlib import Path
from unittest.mock import patch

from facsPipeline import __version__
from facsPipeline.bundle import (
    actionUnitsFile,
    buildQc,
    exportSchemaVersion,
    ffmpegVersion,
    manifestFile,
    normalizePredictions,
    qcFile,
    runtimeMetadata,
    sha256File,
    utcNow,
    writeCsvAtomic,
    writeJsonAtomic,
)
from facsPipeline.provenance import getExtractorProvenance


def videoMetadata(path):
    """Decode a video header and return normalized dimensions and timing."""
    from feat.utils.io import decode_video

    try:
        metadata = decode_video(str(path)).metadata
    except Exception as exception:
        raise ValueError(f"Could not open video: {path}") from exception

    frameCount = int(metadata.num_frames) if metadata.num_frames else None
    frameWidth = int(metadata.width) if metadata.width else None
    frameHeight = int(metadata.height) if metadata.height else None
    return {
        "frame_count": frameCount,
        "frame_width": frameWidth,
        "frame_height": frameHeight,
    }


def packageVersion(packageName):
    """Return an installed package version, or ``None`` when unavailable."""
    try:
        return importlib.metadata.version(packageName)
    except importlib.metadata.PackageNotFoundError:
        return None


def matchingExport(outputFolder, inputIdentity, extractionConfig):
    """Return a verified matching AU manifest, or ``None`` when incompatible."""
    files = [manifestFile, actionUnitsFile, qcFile]
    if not all((outputFolder / file).is_file() for file in files):
        return None

    try:
        manifest = json.loads((outputFolder / manifestFile).read_text(encoding="utf-8"))
        qc = json.loads((outputFolder / qcFile).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict) or not isinstance(qc, dict):
        return None

    matches = (
        manifest.get("export_schema_version") == exportSchemaVersion
        and manifest.get("extractor_version") == __version__
        and manifest.get("input_video_identity") == inputIdentity
        and manifest.get("extraction_config") == extractionConfig
        and isinstance(qc.get("sampled_frame_count"), int)
    )
    if not matches:
        return None
    try:
        if (
            manifest.get("action_units_sha256")
            != sha256File(outputFolder / actionUnitsFile)
            or manifest.get("qc_sha256") != sha256File(outputFolder / qcFile)
        ):
            return None
    except OSError:
        return None
    return manifest


def _loadTestFrames(
    inputVideo,
    metadata,
    testStartFrame,
    testDurationFrames,
    frameStep,
):
    """Decode and sample a bounded test segment from a source frame.

    Returns the sampled tensor frames and the unsampled decoded frame count.
    """
    if metadata["frame_count"] is not None:
        if testStartFrame >= metadata["frame_count"]:
            raise ValueError(
                f"testStartFrame {testStartFrame} is outside the "
                f"{metadata['frame_count']}-frame video"
            )

    from feat.utils.io import decode_video

    endFrame = (
        testStartFrame + testDurationFrames
        if testDurationFrames is not None
        else None
    )
    decodedFrames = decode_video(str(inputVideo))[
        testStartFrame:endFrame
    ]
    analyzedFrameCount = len(decodedFrames)
    if analyzedFrameCount == 0:
        raise ValueError(f"No frames could be decoded from video: {inputVideo}")
    return decodedFrames[::frameStep], analyzedFrameCount


def _analyzedMetadata(sourceMetadata, analyzedFrameCount, testStartFrame):
    """Return source metadata adjusted to one bounded analysis segment."""
    metadata = sourceMetadata.copy()
    metadata["frame_count"] = analyzedFrameCount
    metadata["start_frame"] = testStartFrame
    return metadata


def _detectStreamingSegment(
    detector, inputVideo, detectionArguments, startFrame, durationFrames, frameStep,
):
    """Detect a bounded segment using Py-Feat's incremental video dataset.

    Return predictions and the unsampled segment length. Py-Feat 2.0.3 has no
    frame-bound argument, so temporarily replace its dataset factory with a
    subclass that limits frame indices, not decoded images. This scoped swap
    is intended for isolated benchmark processes, not concurrent threads.
    """
    detectorModule = importlib.import_module(type(detector).__module__)
    videoDataset = detectorModule.VideoDataset
    analyzedFrameCount = None

    class SegmentVideoDataset(videoDataset):
        """Keep normal lazy decoding while selecting only the requested indices."""

        def __init__(self, *args, **kwargs):
            """Initialize native video decoding and bound the source-frame list."""
            nonlocal analyzedFrameCount
            super().__init__(*args, **kwargs)
            endFrame = len(self.video_frames)
            if durationFrames is not None:
                endFrame = min(endFrame, startFrame + durationFrames)
            if startFrame >= endFrame:
                raise ValueError("The streaming test starts outside the video")
            analyzedFrameCount = endFrame - startFrame
            self.video_frames = self.video_frames[startFrame:endFrame:frameStep]

    # Each GPU benchmark worker is a separate interpreter. Restore the native
    # factory even on failure; do not modify installed Py-Feat files.
    with patch.object(detectorModule, "VideoDataset", SegmentVideoDataset):
        predictions = detector.detect(
            str(inputVideo), data_type="video", **detectionArguments,
        )
    if analyzedFrameCount is None:
        raise RuntimeError("Py-Feat did not initialize its video dataset")
    # The normalizer adds the segment's source offset below. Native video
    # predictions already contain that offset, so make it relative first.
    predictions = predictions.copy()
    if len(predictions) and "frame" in predictions.columns:
        predictions["frame"] = predictions["frame"] - startFrame
    return predictions, analyzedFrameCount


def extractBundle(
    inputVideo,
    outputFolder,
    detectorName="v2",
    device="auto",
    frameStep=1,
    batchSize=8,
    faceDetectionThreshold=0.95,
    progress=True,
    overwrite=False,
    testStartFrame=0,
    testDurationFrames=None,
    detectorProvider=None,
    inputVideoSha256=None,
    extractorProvenance=None,
    streamTest=False,
):
    """Create or reuse one validated AU CSV, QC, and manifest bundle.

    ``inputVideo`` supplies frames, ``outputFolder`` receives artifacts, and
    detector/device/batch parameters fully describe extraction. Short-test
    frame bounds limit analysis to the selected segment. The returned
    dictionary is the completed manifest and contains a ``reused`` flag.
    ``streamTest=True`` uses incremental video decoding for a bounded test in
    an isolated process; regular short tests retain their tensor-loading path.
    """
    inputVideo = Path(inputVideo).resolve()
    outputFolder = Path(outputFolder).resolve()

    if not inputVideo.is_file():
        raise FileNotFoundError(f"Input video not found: {inputVideo}")
    if frameStep < 1 or batchSize < 1:
        raise ValueError("frameStep and batchSize must be at least 1")
    if detectorName not in ("v1", "v2"):
        raise ValueError("detectorName must be v1 or v2")
    if not 0 <= faceDetectionThreshold <= 1:
        raise ValueError("faceDetectionThreshold must be between 0 and 1")
    if not isinstance(testStartFrame, int) or testStartFrame < 0:
        raise ValueError("testStartFrame must be a nonnegative integer")
    if (testDurationFrames is not None and
            (not isinstance(testDurationFrames, int) or testDurationFrames < 1)):
        raise ValueError("testDurationFrames must be a positive integer")

    from facsPipeline.detectors import createDetector, resolveDevice

    if extractorProvenance is None:
        extractorProvenance = getExtractorProvenance()
    resolvedDevice = resolveDevice(device)
    extractionConfig = {
        "detector": detectorName,
        "requested_device": device,
        "device": resolvedDevice,
        "frame_step": frameStep,
        "batch_size": batchSize,
        "face_detection_threshold": faceDetectionThreshold,
        "test_start_frame": testStartFrame,
        "test_duration_frames": testDurationFrames,
        "contract_version": exportSchemaVersion,
        "extractor_release": extractorProvenance,
    }
    sourceMetadata = videoMetadata(inputVideo)
    isTest = testStartFrame != 0 or testDurationFrames is not None
    if streamTest:
        if not isTest:
            raise ValueError("streamTest requires a bounded test segment")
        extractionConfig["test_frame_loading"] = "video"
    if inputVideoSha256 is None and not isTest:
        inputVideoSha256 = sha256File(inputVideo)
    inputStat = inputVideo.stat()
    inputIdentity = {
        "size_bytes": inputStat.st_size,
        "modified_time_ns": inputStat.st_mtime_ns,
        "sha256": inputVideoSha256,
        "sha256_scope": (
            "full_file"
            if inputVideoSha256 is not None
            else "not_computed_for_short_test"
        ),
    }
    manifest = matchingExport(outputFolder, inputIdentity, extractionConfig)
    if manifest and not overwrite:
        manifest["reused"] = True
        return manifest

    outputFiles = [manifestFile, actionUnitsFile, qcFile]
    if not overwrite and any((outputFolder / file).exists() for file in outputFiles):
        raise FileExistsError(
            f"Output exists but does not match this extraction: {outputFolder}. "
            "Use overwrite=True to replace it."
        )

    if detectorProvider is None:
        if progress:
            print(
                f"Loading Py-Feat detector {detectorName} on {resolvedDevice}, "
                f"batch size: {batchSize}",
                file=sys.stderr,
                flush=True,
            )
        detector = createDetector(
            detectorName,
            resolvedDevice,
            faceDetectionThreshold,
            announce=False,
        )
    else:
        detector = detectorProvider()

    detectionArguments = {
        "batch_size": batchSize,
        "face_detection_threshold": faceDetectionThreshold,
        "progress_bar": progress,
    }
    if not isTest:
        detectionArguments["data_type"] = "video"
        if frameStep > 1:
            detectionArguments["skip_frames"] = frameStep
        predictions = detector.detect(str(inputVideo), **detectionArguments)
        analyzedMetadata = sourceMetadata
    elif streamTest:
        predictions, analyzedFrameCount = _detectStreamingSegment(
            detector, inputVideo, detectionArguments,
            testStartFrame, testDurationFrames, frameStep,
        )
        analyzedMetadata = _analyzedMetadata(
            sourceMetadata, analyzedFrameCount, testStartFrame,
        )
    else:
        frames, analyzedFrameCount = _loadTestFrames(
            inputVideo,
            sourceMetadata,
            testStartFrame,
            testDurationFrames,
            frameStep,
        )
        detectionArguments["data_type"] = "tensor"
        predictions = detector.detect(frames, **detectionArguments)
        predictions = predictions.copy()
        if len(predictions) and "frame" in predictions.columns:
            predictions["frame"] = predictions["frame"] * frameStep
        analyzedMetadata = _analyzedMetadata(
            sourceMetadata,
            analyzedFrameCount,
            testStartFrame,
        )

    actionUnits = normalizePredictions(
        predictions,
        analyzedMetadata["frame_count"],
        frameStep,
        frameOffset=testStartFrame if isTest else 0,
    )
    qc = buildQc(actionUnits)

    outputFolder.mkdir(parents=True, exist_ok=True)
    (outputFolder / manifestFile).unlink(missing_ok=True)
    writeCsvAtomic(actionUnits, outputFolder / actionUnitsFile)
    writeJsonAtomic(qc, outputFolder / qcFile)

    manifest = {
        "export_schema_version": exportSchemaVersion,
        "export_id": f"pyfeat-{detectorName}",
        "extractor": "glare-py-feat-extractor",
        "extractor_version": __version__,
        "extractor_release": extractorProvenance,
        "pyfeat_version": packageVersion("py-feat"),
        "torch_version": packageVersion("torch"),
        "torchvision_version": packageVersion("torchvision"),
        "opencv_version": packageVersion("opencv-python"),
        "torchcodec_version": packageVersion("torchcodec"),
        "runtime": runtimeMetadata(),
        "ffmpeg_version": ffmpegVersion(),
        "detector": detectorName,
        "model_id": "face_multitask_v2" if detectorName == "v2" else "xgb",
        "au_measurement": "model_score",
        "au_range": [0.0, 1.0],
        "au_columns": [
            column for column in actionUnits.columns if column.startswith("au")
        ],
        "face_selection_policy": "highest_confidence_per_frame",
        "source_video_file": inputVideo.name,
        "input_video_sha256": inputVideoSha256,
        "input_video_identity": inputIdentity,
        "source_video": sourceMetadata,
        "video": analyzedMetadata,
        "extraction_config": extractionConfig,
        "action_units_file": actionUnitsFile,
        "action_units_sha256": sha256File(outputFolder / actionUnitsFile),
        "qc_file": qcFile,
        "qc_sha256": sha256File(outputFolder / qcFile),
        "generated_at": utcNow(),
        "reused": False,
    }
    writeJsonAtomic(manifest, outputFolder / manifestFile)
    return manifest
