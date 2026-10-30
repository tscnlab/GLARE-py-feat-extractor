"""Discover participant videos and coordinate all requested exports."""

import stat
import sys
from dataclasses import dataclass
from pathlib import Path

from facsPipeline.bundle import sha256File
from facsPipeline.provenance import (
    getExtractorProvenance,
    requireReleasedCheckout,
)


videoExtensions = frozenset(
    {
        ".avi",
        ".m4v",
        ".mkv",
        ".mov",
        ".mp4",
        ".mpeg",
        ".mpg",
        ".webm",
        ".wmv",
    }
)


@dataclass(frozen=True)
class ParticipantVideo:
    """Identify one participant and the single video assigned to that person."""

    participantId: str
    videoPath: Path


def _isVideo(path):
    """Return whether a path is a supported video file."""
    return path.is_file() and path.suffix.lower() in videoExtensions


def _isHidden(path, dataFolder):
    """Return whether a path or any relative parent is hidden."""
    current = dataFolder
    for part in path.relative_to(dataFolder).parts:
        current = current / part
        if part.startswith("."):
            return True
        attributes = getattr(current.stat(), "st_file_attributes", 0)
        if attributes & getattr(stat, "FILE_ATTRIBUTE_HIDDEN", 0):
            return True
    return False


def discoverParticipantVideos(dataFolder, recursive=False):
    """Find exactly one supported video for each participant.

    ``dataFolder`` is either one participant directory or, when ``recursive``
    is true, a root whose first-level directories define participant IDs. The
    returned list is deterministically sorted by participant ID.
    """
    dataFolder = Path(dataFolder).resolve()
    if not dataFolder.is_dir():
        raise NotADirectoryError(f"Data folder not found: {dataFolder}")

    paths = dataFolder.rglob("*") if recursive else dataFolder.iterdir()
    videos = sorted(
        (
            path
            for path in paths
            if not _isHidden(path, dataFolder) and _isVideo(path)
        ),
        key=lambda path: str(path).casefold(),
    )
    if not videos:
        scope = "recursively " if recursive else ""
        raise FileNotFoundError(
            f"No supported video files found {scope}in data folder: {dataFolder}"
        )

    participants = {}
    for videoPath in videos:
        if recursive:
            relativeParts = videoPath.relative_to(dataFolder).parts
            participantId = (
                relativeParts[0] if len(relativeParts) > 1 else dataFolder.name
            )
        else:
            participantId = dataFolder.name
        participants.setdefault(participantId, []).append(videoPath)

    duplicates = {
        participantId: participantVideos
        for participantId, participantVideos in participants.items()
        if len(participantVideos) > 1
    }
    if duplicates:
        details = "; ".join(
            f"{participantId}: {', '.join(str(path) for path in participantVideos)}"
            for participantId, participantVideos in sorted(duplicates.items())
        )
        raise ValueError(
            "Each participant must contain exactly one video. "
            f"Multiple videos were found for {details}"
        )

    return [
        ParticipantVideo(participantId, participantVideos[0])
        for participantId, participantVideos in sorted(participants.items())
    ]


def _detectorProvider(
    detectorName,
    device,
    faceDetectionThreshold,
    batchSize,
    progress,
):
    """Return a lazy provider that shares one configured Py-Feat detector."""
    detectorCache = []

    def provideDetector():
        """Create the detector on first use and return the cached instance."""
        if not detectorCache:
            from facsPipeline.detectors import createDetector, resolveDevice

            resolvedDevice = resolveDevice(device)
            if progress:
                print(
                    f"Loading Py-Feat detector {detectorName} on {resolvedDevice}, "
                    f"batch size: {batchSize}",
                    file=sys.stderr,
                    flush=True,
                )
            detectorCache.append(
                createDetector(
                    detectorName,
                    resolvedDevice,
                    faceDetectionThreshold,
                    announce=False,
                )
            )
        return detectorCache[0]

    return provideDetector


def _extractBundle(**options):
    """Import and invoke AU bundle extraction lazily with keyword options."""
    from facsPipeline.extraction import extractBundle

    return extractBundle(**options)


def extractDataFolder(
    dataFolder,
    outputFolder,
    recursive=False,
    device="auto",
    frameStep=1,
    batchSize=8,
    faceDetectionThreshold=0.95,
    progress=True,
    testStartFrame=0,
    testDurationFrames=None,
    requireRelease=False,
    outputs=("v1", "v2"),
):
    """Extract requested AU exports for participants.

    ``dataFolder`` identifies one participant or a recursive participant root;
    ``outputFolder`` receives the versioned bundles. Parameters use camelCase
    to preserve this module's existing public API. ``outputs`` may contain
    Py-Feat ``"v1"``, ``"v2"``, or both. Absolute source frame indices are
    retained for downstream alignment with separate clock exports.

    Returns
    -------
    list of dict
        One result record for every participant/export combination.
    """
    if isinstance(outputs, str):
        outputs = (outputs,)
    outputs = tuple(dict.fromkeys(outputs))
    supportedOutputs = {"v1", "v2"}
    if not outputs or any(output not in supportedOutputs for output in outputs):
        raise ValueError("outputs must contain v1, v2, or both")
    if not isinstance(testStartFrame, int) or testStartFrame < 0:
        raise ValueError("testStartFrame must be a nonnegative integer")
    if (testDurationFrames is not None and
            (not isinstance(testDurationFrames, int) or testDurationFrames < 1)):
        raise ValueError("testDurationFrames must be a positive integer")
    isTest = testStartFrame != 0 or testDurationFrames is not None

    extractorProvenance = getExtractorProvenance()
    if requireRelease:
        requireReleasedCheckout(extractorProvenance)

    participantVideos = discoverParticipantVideos(dataFolder, recursive=recursive)
    outputFolder = Path(outputFolder).resolve()
    if any((outputFolder / video.participantId / f"py-feat-{detector}" / name).exists()
           for video in participantVideos for detector in outputs
           for name in ("action_units.csv", "qc.json", "manifest.json")):
        raise FileExistsError("Measurement outputs already exist; use a new output folder")
    inputHashes = {}
    results = []

    for detectorName in outputs:
        detectorProvider = _detectorProvider(
            detectorName,
            device,
            faceDetectionThreshold,
            batchSize,
            progress,
        )
        for participantVideo in participantVideos:
            participantOutput = (
                outputFolder
                / participantVideo.participantId
                / f"py-feat-{detectorName}"
            )
            if progress:
                print(
                    f"Extracting {participantVideo.participantId} with Py-Feat "
                    f"{detectorName}: {participantVideo.videoPath}",
                    flush=True,
                )
            inputHash = None
            if not isTest:
                if participantVideo.videoPath not in inputHashes:
                    inputHashes[participantVideo.videoPath] = sha256File(
                        participantVideo.videoPath
                    )
                inputHash = inputHashes[participantVideo.videoPath]
            manifest = _extractBundle(
                inputVideo=participantVideo.videoPath,
                outputFolder=participantOutput,
                detectorName=detectorName,
                device=device,
                frameStep=frameStep,
                batchSize=batchSize,
                faceDetectionThreshold=faceDetectionThreshold,
                progress=progress,
                testStartFrame=testStartFrame,
                testDurationFrames=testDurationFrames,
                detectorProvider=detectorProvider,
                inputVideoSha256=inputHash,
                extractorProvenance=extractorProvenance,
            )
            results.append(
                {
                    "participant": participantVideo.participantId,
                    "export_type": "action_units",
                    "detector": detectorName,
                    "input": str(participantVideo.videoPath),
                    "output": str(participantOutput),
                    "reused": manifest.get("reused", False),
                }
            )

    return results
