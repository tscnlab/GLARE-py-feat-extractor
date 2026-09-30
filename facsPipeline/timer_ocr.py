"""Extract frame-to-clock mappings from a timer burned into a video."""

import importlib.metadata
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

from facsPipeline import __version__
from facsPipeline.bundle import (
    ffmpegVersion,
    runtimeMetadata,
    sha256File,
    utcNow,
    writeCsvAtomic,
    writeJsonAtomic,
)
from facsPipeline.provenance import getExtractorProvenance


timestampExportSchemaVersion = "1.0.0"
timestampFolderName = "timestamps"
timerObservationsFile = "digital_timer_observations.csv"
timerFramesFile = "digital_timer_frames.csv"
timerQcFile = "qc.json"
timerManifestFile = "manifest.json"
defaultTimerModel = "PP-OCRv6_medium_rec"


def packageVersion(packageName):
    """Return the installed version of a package, or ``None`` when absent."""
    try:
        return importlib.metadata.version(packageName)
    except importlib.metadata.PackageNotFoundError:
        return None


def parseTimerText(value):
    """Normalize an OCR string and parse a valid 24-hour ``HH:MM:SS`` clock.

    Parameters
    ----------
    value
        Raw text returned by the OCR model.

    Returns
    -------
    tuple
        Normalized text, the canonical clock string (or ``None``), and seconds
        since midnight (or ``None``).
    """
    normalized = (
        str(value)
        .upper()
        .replace("O", "0")
        .replace("I", "1")
        .replace("L", "1")
        .replace("S", "5")
        .replace(" ", "")
    )
    match = re.fullmatch(r"(\d{1,2}):(\d{2}):(\d{2})", normalized)
    if match is None:
        return normalized, None, None
    hour, minute, second = map(int, match.groups())
    if hour > 23 or minute > 59 or second > 59:
        return normalized, None, None
    timerValue = f"{hour:02d}:{minute:02d}:{second:02d}"
    return timerValue, timerValue, hour * 3600 + minute * 60 + second


def buildTimerSeconds(observations):
    """Collapse accepted per-frame OCR readings into clock-second intervals.

    Rejected frames remain available in the observations table and create an
    auditable gap between intervals instead of being silently interpolated.

    Parameters
    ----------
    observations : pandas.DataFrame
        Per-frame OCR observations made by :func:`extractTimerBundle`.

    Returns
    -------
    pandas.DataFrame
        Recognized timer intervals with their first and last video frames.
    """
    recognized = observations.loc[
        observations["recognition_status"] == "recognized"
    ].copy()
    if recognized.empty:
        raise ValueError("No timer values were recognized")
    recognized = recognized.sort_values("frame_index").reset_index(drop=True)
    clockDifference = recognized["clock_second"].diff().dropna()
    if (clockDifference < 0).any():
        raise ValueError("Timer values are not monotonic")

    newSegment = (
        recognized["clock_second"].ne(recognized["clock_second"].shift())
        | recognized["frame_index"].diff().ne(1)
    )
    recognized["segment_id"] = newSegment.cumsum()
    timerSeconds = (
        recognized.groupby(
            ["segment_id", "timer_value", "clock_second"],
            sort=False,
            as_index=False,
        )
        .agg(
            frame_count=("frame_index", "size"),
            first_frame=("frame_index", "min"),
            last_frame=("frame_index", "max"),
            mean_confidence=("confidence", "mean"),
        )
        .sort_values("first_frame")
        .reset_index(drop=True)
    )
    timerSeconds["video_second"] = (
        timerSeconds["clock_second"] - timerSeconds["clock_second"].iloc[0]
    )
    timerSeconds["clock_gap_from_previous"] = (
        timerSeconds["clock_second"].diff().fillna(0).astype(int)
    )
    return timerSeconds[
        [
            "timer_value",
            "clock_second",
            "video_second",
            "frame_count",
            "first_frame",
            "last_frame",
            "mean_confidence",
            "clock_gap_from_previous",
        ]
    ]


def buildTimerQc(observations, timerSeconds, processedFrameCount):
    """Build quality-control metrics for a burned-in timer export."""
    observationCount = len(observations)
    recognized = observations["recognition_status"].eq("recognized")
    recognizedCount = int(recognized.sum())
    rejectedCount = observationCount - recognizedCount
    clockGaps = timerSeconds["clock_gap_from_previous"]
    gapsLargerThanOne = clockGaps.gt(1)
    recognizedObservations = observations.loc[recognized]

    return {
        "processed_frame_count": int(processedFrameCount),
        "observation_count": observationCount,
        "recognized_frame_count": recognizedCount,
        "rejected_frame_count": rejectedCount,
        "recognized_frame_fraction": (
            recognizedCount / observationCount if observationCount else None
        ),
        "timer_interval_count": len(timerSeconds),
        "unique_clock_second_count": int(
            recognizedObservations["clock_second"].nunique()
        ),
        "first_recognized_frame": int(recognizedObservations["frame_index"].iloc[0]),
        "last_recognized_frame": int(recognizedObservations["frame_index"].iloc[-1]),
        "first_timer_value": str(recognizedObservations["timer_value"].iloc[0]),
        "last_timer_value": str(recognizedObservations["timer_value"].iloc[-1]),
        "mean_confidence": float(observations["confidence"].mean()),
        "mean_recognized_confidence": float(
            recognizedObservations["confidence"].mean()
        ),
        "clock_gap_count": int(gapsLargerThanOne.sum()),
        "maximum_clock_gap_seconds": int(clockGaps.max()),
        "timer_values_monotonic": True,
    }


def _videoMetadata(path):
    """Read video metadata with OpenCV without retaining an open handle."""
    import cv2

    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        video.release()
        raise ValueError(f"Could not open video: {path}")
    try:
        fpsValue = float(video.get(cv2.CAP_PROP_FPS))
        frameCountValue = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        frameWidthValue = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        frameHeightValue = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        video.release()

    fps = fpsValue if math.isfinite(fpsValue) and fpsValue > 0 else None
    frameCount = frameCountValue if frameCountValue > 0 else None
    frameWidth = frameWidthValue if frameWidthValue > 0 else None
    frameHeight = frameHeightValue if frameHeightValue > 0 else None
    return {
        "fps": fps,
        "frame_count": frameCount,
        "frame_width": frameWidth,
        "frame_height": frameHeight,
        "duration_s": frameCount / fps if frameCount and fps else None,
        "time_source": "burned_in_digital_clock_ocr",
    }


def _validateTimerOptions(
    roi,
    scale,
    batchSize,
    minConfidence,
    progressStep,
    testDurationSeconds,
):
    """Validate timer options and return the canonical integer ROI tuple."""
    if len(roi) != 4:
        raise ValueError("roi must contain x, y, width, and height")
    if any(isinstance(value, bool) or int(value) != value for value in roi):
        raise ValueError("roi values must be integers")
    x, y, width, height = map(int, roi)
    if x < 0 or y < 0 or width < 1 or height < 1:
        raise ValueError(
            "roi must have non-negative coordinates and positive dimensions"
        )
    if scale <= 0:
        raise ValueError("scale must be greater than 0")
    if batchSize < 1:
        raise ValueError("batchSize must be at least 1")
    if not 0 <= minConfidence <= 1:
        raise ValueError("minConfidence must be between 0 and 1")
    if progressStep < 1:
        raise ValueError("progressStep must be at least 1")
    if testDurationSeconds is not None and testDurationSeconds <= 0:
        raise ValueError("testDurationSeconds must be greater than 0")
    return x, y, width, height


def _frameLimit(metadata, testDurationSeconds, inputVideo):
    """Return the number of leading frames to read, or ``None`` for all."""
    if testDurationSeconds is None:
        return None
    if metadata["fps"] is None:
        raise ValueError(
            "Cannot apply a duration limit because the video FPS is unavailable: "
            f"{inputVideo}"
        )
    limit = max(1, math.ceil(testDurationSeconds * metadata["fps"]))
    if metadata["frame_count"] is not None:
        limit = min(limit, metadata["frame_count"])
    return limit


def _recognizerResult(result):
    """Return text and confidence from PaddleOCR's recognition result object."""
    try:
        values = result.json["res"]
        return values["rec_text"], float(values["rec_score"])
    except (AttributeError, KeyError, TypeError, ValueError) as exception:
        raise ValueError(
            "PaddleOCR returned an invalid recognition result"
        ) from exception


def _readTimerObservations(
    inputVideo,
    recognizer,
    roi,
    scale,
    batchSize,
    minConfidence,
    progress,
    progressStep,
    frameLimit,
    expectedFrameCount,
):
    """Read video frames and return all accepted and rejected OCR observations."""
    import cv2

    video = cv2.VideoCapture(str(inputVideo))
    if not video.isOpened():
        video.release()
        raise ValueError(f"Could not open video: {inputVideo}")

    x, y, width, height = roi
    timerImages = []
    timerFrameNumbers = []
    observationRows = []
    frameNumber = 0
    processedFrames = 0
    recognizedFrames = 0
    lastProgressFrame = 0
    totalFrames = frameLimit if frameLimit is not None else expectedFrameCount

    def recognizeBatch():
        """Recognize and append the currently buffered timer crops."""
        nonlocal processedFrames, recognizedFrames
        results = recognizer.predict(timerImages, batch_size=batchSize)
        if len(results) != len(timerFrameNumbers):
            raise ValueError("OCR returned a different number of results")
        for timerFrameNumber, timerResult in zip(timerFrameNumbers, results):
            rawText, confidence = _recognizerResult(timerResult)
            normalizedText, timerValue, clockSecond = parseTimerText(rawText)
            recognized = timerValue is not None and confidence >= minConfidence
            observationRows.append(
                {
                    "frame_index": timerFrameNumber,
                    "raw_text": rawText,
                    "normalized_text": normalizedText,
                    "timer_value": timerValue if recognized else None,
                    "clock_second": clockSecond if recognized else None,
                    "confidence": confidence,
                    "recognition_status": "recognized" if recognized else "rejected",
                }
            )
            recognizedFrames += int(recognized)
        processedFrames += len(timerImages)

    try:
        while frameLimit is None or frameNumber < frameLimit:
            frameRead, frame = video.read()
            if not frameRead:
                break
            timerImage = frame[y : y + height, x : x + width]
            if timerImage.size == 0:
                raise ValueError(
                    f"Timer ROI {list(roi)} is outside video frame {frame.shape[1]}x"
                    f"{frame.shape[0]}: {inputVideo}"
                )
            timerImage = cv2.resize(
                timerImage,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC,
            )
            timerImages.append(timerImage)
            timerFrameNumbers.append(frameNumber)
            frameNumber += 1

            if len(timerImages) == batchSize:
                recognizeBatch()
                timerImages = []
                timerFrameNumbers = []

            if progress and (
                processedFrames - lastProgressFrame >= progressStep
                or (totalFrames and processedFrames == totalFrames)
            ):
                percentage = processedFrames / totalFrames * 100 if totalFrames else 0
                totalLabel = totalFrames if totalFrames is not None else "?"
                print(
                    f"\rProcessed timer frames {processedFrames}/{totalLabel} "
                    f"({percentage:.1f}%) | recognized: {recognizedFrames}",
                    end="",
                    file=sys.stderr,
                    flush=True,
                )
                lastProgressFrame = processedFrames

        if timerImages:
            recognizeBatch()
    finally:
        video.release()

    if progress and processedFrames:
        print(file=sys.stderr)
    if processedFrames == 0:
        raise ValueError(f"No frames could be decoded from video: {inputVideo}")
    return pd.DataFrame(observationRows), processedFrames


def matchingTimerExport(outputFolder, inputIdentity, extractionConfig):
    """Return a verified matching timestamp manifest, or ``None``."""
    outputFolder = Path(outputFolder)
    files = [
        timerManifestFile,
        timerObservationsFile,
        timerFramesFile,
        timerQcFile,
    ]
    if not all((outputFolder / file).is_file() for file in files):
        return None
    try:
        manifest = json.loads(
            (outputFolder / timerManifestFile).read_text(encoding="utf-8")
        )
        qc = json.loads((outputFolder / timerQcFile).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict) or not isinstance(qc, dict):
        return None

    matches = (
        manifest.get("export_schema_version") == timestampExportSchemaVersion
        and manifest.get("extractor_version") == __version__
        and manifest.get("input_video_identity") == inputIdentity
        and manifest.get("extraction_config") == extractionConfig
        and isinstance(qc.get("processed_frame_count"), int)
    )
    if not matches:
        return None
    expectedHashes = {
        "timer_observations_sha256": outputFolder / timerObservationsFile,
        "timer_frames_sha256": outputFolder / timerFramesFile,
        "qc_sha256": outputFolder / timerQcFile,
    }
    try:
        if any(
            manifest.get(field) != sha256File(path)
            for field, path in expectedHashes.items()
        ):
            return None
    except OSError:
        return None
    return manifest


def createTimerRecognizer(device="cpu", modelName=defaultTimerModel):
    """Create the PaddleOCR text recognizer used for burned-in clocks."""
    from paddleocr import TextRecognition

    return TextRecognition(
        model_name=modelName,
        device=device,
        enable_mkldnn=False,
    )


def extractTimerBundle(
    inputVideo,
    outputFolder,
    roi=(238, 2, 141, 36),
    device="cpu",
    modelName=defaultTimerModel,
    scale=3.0,
    batchSize=32,
    minConfidence=0.9,
    progress=True,
    progressStep=300,
    overwrite=False,
    testDurationSeconds=None,
    recognizerProvider=None,
    inputVideoSha256=None,
    extractorProvenance=None,
):
    """Extract a reproducible burned-in timer bundle from one video.

    Parameters mirror the original GLARE timer OCR implementation. The bundle
    contains raw per-frame observations, recognized clock intervals, QC, and a
    provenance manifest.

    Returns
    -------
    dict
        The timestamp export manifest.
    """
    inputVideo = Path(inputVideo).resolve()
    outputFolder = Path(outputFolder).resolve()
    if not inputVideo.is_file():
        raise FileNotFoundError(f"Input video not found: {inputVideo}")
    roi = _validateTimerOptions(
        roi,
        scale,
        batchSize,
        minConfidence,
        progressStep,
        testDurationSeconds,
    )
    if not str(device).strip():
        raise ValueError("device must not be empty")
    if not str(modelName).strip():
        raise ValueError("modelName must not be empty")

    if extractorProvenance is None:
        extractorProvenance = getExtractorProvenance()
    extractionConfig = {
        "model": modelName,
        "device": device,
        "roi": list(roi),
        "scale": scale,
        "batch_size": batchSize,
        "min_confidence": minConfidence,
        "test_duration_seconds": testDurationSeconds,
        "contract_version": timestampExportSchemaVersion,
        "extractor_release": extractorProvenance,
    }
    sourceMetadata = _videoMetadata(inputVideo)
    x, y, width, height = roi
    if (
        sourceMetadata["frame_width"] is not None
        and sourceMetadata["frame_height"] is not None
        and (
            x + width > sourceMetadata["frame_width"]
            or y + height > sourceMetadata["frame_height"]
        )
    ):
        raise ValueError(
            f"Timer ROI {list(roi)} is outside video frame "
            f"{sourceMetadata['frame_width']}x{sourceMetadata['frame_height']}: "
            f"{inputVideo}"
        )
    frameLimit = _frameLimit(sourceMetadata, testDurationSeconds, inputVideo)
    if inputVideoSha256 is None and testDurationSeconds is None:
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
    manifest = matchingTimerExport(outputFolder, inputIdentity, extractionConfig)
    if manifest and not overwrite:
        manifest["reused"] = True
        return manifest

    outputFiles = [
        timerManifestFile,
        timerObservationsFile,
        timerFramesFile,
        timerQcFile,
    ]
    if not overwrite and any((outputFolder / file).exists() for file in outputFiles):
        raise FileExistsError(
            f"Output exists but does not match this extraction: {outputFolder}. "
            "Use overwrite=True to replace it."
        )

    recognizer = (
        createTimerRecognizer(device, modelName)
        if recognizerProvider is None
        else recognizerProvider()
    )
    observations, processedFrameCount = _readTimerObservations(
        inputVideo=inputVideo,
        recognizer=recognizer,
        roi=roi,
        scale=scale,
        batchSize=batchSize,
        minConfidence=minConfidence,
        progress=progress,
        progressStep=progressStep,
        frameLimit=frameLimit,
        expectedFrameCount=sourceMetadata["frame_count"],
    )
    timerSeconds = buildTimerSeconds(observations)
    qc = buildTimerQc(observations, timerSeconds, processedFrameCount)
    analyzedMetadata = sourceMetadata.copy()
    analyzedMetadata["frame_count"] = processedFrameCount
    analyzedMetadata["duration_s"] = (
        processedFrameCount / sourceMetadata["fps"]
        if sourceMetadata["fps"]
        else None
    )

    outputFolder.mkdir(parents=True, exist_ok=True)
    (outputFolder / timerManifestFile).unlink(missing_ok=True)
    writeCsvAtomic(observations, outputFolder / timerObservationsFile)
    writeCsvAtomic(timerSeconds, outputFolder / timerFramesFile)
    writeJsonAtomic(qc, outputFolder / timerQcFile)

    manifest = {
        "export_schema_version": timestampExportSchemaVersion,
        "export_id": "burned-in-timestamps",
        "extractor": "glare-py-feat-extractor",
        "extractor_version": __version__,
        "extractor_release": extractorProvenance,
        "paddleocr_version": packageVersion("paddleocr"),
        "paddlepaddle_version": packageVersion("paddlepaddle"),
        "opencv_version": packageVersion("opencv-contrib-python"),
        "runtime": runtimeMetadata(),
        "ffmpeg_version": ffmpegVersion(),
        "model_id": modelName,
        "source_video_file": inputVideo.name,
        "input_video_sha256": inputVideoSha256,
        "input_video_identity": inputIdentity,
        "source_video": sourceMetadata,
        "video": analyzedMetadata,
        "extraction_config": extractionConfig,
        "timer_observations_file": timerObservationsFile,
        "timer_observations_sha256": sha256File(
            outputFolder / timerObservationsFile
        ),
        "timer_frames_file": timerFramesFile,
        "timer_frames_sha256": sha256File(outputFolder / timerFramesFile),
        "qc_file": timerQcFile,
        "qc_sha256": sha256File(outputFolder / timerQcFile),
        "generated_at": utcNow(),
        "reused": False,
    }
    writeJsonAtomic(manifest, outputFolder / timerManifestFile)
    return manifest
