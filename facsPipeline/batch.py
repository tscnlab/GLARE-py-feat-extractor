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
    participantId: str
    videoPath: Path


def _isVideo(path):
    return path.is_file() and path.suffix.lower() in videoExtensions


def _isHidden(path, dataFolder):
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
    detectorCache = []

    def provideDetector():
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
    from facsPipeline.extraction import extractBundle

    return extractBundle(**options)


def extractDataFolder(
    dataFolder,
    outputFolder,
    recursive=False,
    detectors=("v1", "v2"),
    device="auto",
    frameStep=1,
    batchSize=8,
    faceDetectionThreshold=0.95,
    progress=True,
    overwrite=False,
    testDurationSeconds=None,
    requireRelease=False,
):
    if isinstance(detectors, str):
        detectors = (detectors,)
    detectors = tuple(dict.fromkeys(detectors))
    if not detectors or any(detector not in ("v1", "v2") for detector in detectors):
        raise ValueError("detectors must contain v1, v2, or both")

    extractorProvenance = getExtractorProvenance()
    if requireRelease:
        requireReleasedCheckout(extractorProvenance)

    participantVideos = discoverParticipantVideos(dataFolder, recursive=recursive)
    outputFolder = Path(outputFolder).resolve()
    inputHashes = {}
    results = []

    for detectorName in detectors:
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
            if testDurationSeconds is None:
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
                overwrite=overwrite,
                testDurationSeconds=testDurationSeconds,
                detectorProvider=detectorProvider,
                inputVideoSha256=inputHash,
                extractorProvenance=extractorProvenance,
            )
            results.append(
                {
                    "participant": participantVideo.participantId,
                    "detector": detectorName,
                    "input": str(participantVideo.videoPath),
                    "output": str(participantOutput),
                    "reused": manifest.get("reused", False),
                }
            )

    return results
