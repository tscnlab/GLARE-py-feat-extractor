"""Normalize AU predictions and provide atomic bundle and integrity helpers."""

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from facsPipeline.constants import auColumns


exportSchemaVersion = "1.4.0"
actionUnitsFile = "action_units.csv"
qcFile = "qc.json"
manifestFile = "manifest.json"
auScorePattern = re.compile(r"^au(\d{2})_score$", re.IGNORECASE)


def readActionUnitsCsv(sourceFile):
    """Read an Action Unit CSV path and return its pandas data frame."""
    return pd.read_csv(Path(sourceFile))


def normalizeActionUnitColumns(data, sourceFile=None):
    """Return a copy with ``au##_score`` columns normalized to ``AU##``."""
    renameColumns = {}
    for column in data.columns:
        match = auScorePattern.fullmatch(column)
        if match:
            renameColumns[column] = f"AU{match.group(1)}"
    if not renameColumns:
        location = f" in {sourceFile}" if sourceFile is not None else ""
        raise ValueError(f"No Action Unit score columns found{location}")
    normalized = data.rename(columns=renameColumns).copy()
    for column in renameColumns.values():
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    return normalized


def readManifest(outputFolder):
    """Read a bundle manifest dictionary, returning empty data when absent."""
    path = Path(outputFolder) / manifestFile
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def runtimeMetadata():
    """Return portable Python and operating-system runtime metadata."""
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
    }


def ffmpegVersion():
    """Return FFmpeg's version banner, or ``None`` when it is unavailable."""
    executable = shutil.which("ffmpeg")
    if executable is None:
        return None
    try:
        completed = subprocess.run(
            [executable, "-version"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = completed.stdout.strip().splitlines()
    return output[0] if completed.returncode == 0 and output else None


def sha256File(path, chunkSize=1024 * 1024):
    """Return the SHA-256 digest of a file read in configurable chunks."""
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(chunkSize), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalizePredictions(predictions, frameCount, frameStep, frameOffset=0):
    """Convert raw Py-Feat predictions into one auditable row per sampled frame.

    The highest-confidence detected face supplies AU scores. Frames without a
    face remain present with missing scores. ``frameCount`` and ``frameStep``
    define the expected frame grid. ``frameOffset`` maps a bounded-test tensor
    back to absolute source-video frame indices.
    """
    if frameStep < 1:
        raise ValueError("frameStep must be at least 1")

    # Py-Feat returns a wide Fex subclass. Retain only export inputs in a plain
    # DataFrame: landmarks, embeddings, and their metadata are not needed here.
    data = pd.DataFrame(predictions, copy=False)
    columns = [name for name in ("frame", "FaceScore", *auColumns) if name in data]
    data = data.loc[:, columns].copy()
    if len(data) and "frame" not in data.columns:
        raise ValueError("Py-Feat output is missing the frame column")

    if "frame" in data.columns:
        data["frame"] = pd.to_numeric(data["frame"], errors="coerce")
        if data["frame"].isna().any():
            raise ValueError("Py-Feat output contains invalid frame indices")
        data["frame"] = data["frame"].astype(int)

    observedFrames = sorted(data["frame"].unique()) if len(data) else []
    frames = list(range(0, frameCount, frameStep)) if frameCount else observedFrames
    frames = sorted(set(frames).union(observedFrames))

    if not frames:
        return pd.DataFrame()
    if len(data):
        scores = pd.to_numeric(data["FaceScore"], errors="coerce")
        faces = data.loc[scores.gt(0)]
        counts = faces.groupby("frame", sort=False).size().reindex(frames, fill_value=0)
        # One stable sort preserves the original prediction order on ties.
        # Unlike repeated frame masks, this does not rescan all predictions
        # for every source frame. Sort the original scores as before.
        selected = faces.sort_values("FaceScore", ascending=False, kind="stable")
        selected = selected.drop_duplicates("frame").set_index("frame")
    else:
        counts = pd.Series(0, index=frames)
        selected = pd.DataFrame()
    selected = selected.reindex(index=frames, columns=["FaceScore", *auColumns])
    result = pd.DataFrame({
        "frame_index": [int(frameOffset + frame) for frame in frames],
        "face_detected": counts.to_numpy() > 0,
        "face_count": counts.to_numpy(),
        "face_selection_status": [
            "no_face" if count == 0 else "single_face" if count == 1 else "highest_confidence"
            for count in counts
        ],
    })
    for source, target in [("FaceScore", "face_score"),
                           *((name, f"{name.lower()}_score") for name in auColumns)]:
        # Match the previous float/None conversion, including blank AU scores.
        result[target] = selected[source].map(
            lambda value: float(value) if pd.notna(value) else None,
        ).tolist()
    return result


def buildQc(data):
    """Summarize face detection and multiple-face rates for normalized rows."""
    frameCount = len(data)
    detectedCount = int(data["face_detected"].sum()) if frameCount else 0
    multipleCount = int((data["face_count"] > 1).sum()) if frameCount else 0

    return {
        "sampled_frame_count": frameCount,
        "detected_frame_count": detectedCount,
        "missing_face_frame_count": frameCount - detectedCount,
        "missing_face_fraction": (
            (frameCount - detectedCount) / frameCount if frameCount else None
        ),
        "multiple_face_frame_count": multipleCount,
        "multiple_face_fraction": multipleCount / frameCount if frameCount else None,
    }


def writeJsonAtomic(value, path):
    """Serialize a JSON-compatible value and atomically replace the target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporaryPath = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporaryPath.write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
        os.replace(temporaryPath, path)
    finally:
        temporaryPath.unlink(missing_ok=True)


def writeCsvAtomic(data, path, **csvOptions):
    """Serialize a data frame and atomically replace the target CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporaryPath = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        data.to_csv(temporaryPath, index=False, **csvOptions)
        os.replace(temporaryPath, path)
    finally:
        temporaryPath.unlink(missing_ok=True)


def utcNow():
    """Return the current timezone-aware UTC time in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()
