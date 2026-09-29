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


exportSchemaVersion = "1.2.0"
actionUnitsFile = "action_units.csv"
qcFile = "qc.json"
manifestFile = "manifest.json"
auScorePattern = re.compile(r"^au(\d{2})_score$", re.IGNORECASE)


def readActionUnitsCsv(sourceFile):
    return pd.read_csv(Path(sourceFile))


def normalizeActionUnitColumns(data, sourceFile=None):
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
    path = Path(outputFolder) / manifestFile
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def runtimeMetadata():
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
    }


def ffmpegVersion():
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
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(chunkSize), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalizePredictions(predictions, frameCount, frameStep, fps):
    if frameStep < 1:
        raise ValueError("frameStep must be at least 1")

    data = predictions.copy()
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

    rows = []
    for frameIndex in frames:
        frameData = data[data["frame"] == frameIndex].copy() if len(data) else data.copy()
        if len(frameData):
            faceScores = pd.to_numeric(frameData["FaceScore"], errors="coerce")
            faces = frameData[faceScores.gt(0)].copy()
        else:
            faces = frameData
        faceCount = len(faces)
        selectedFace = None

        if faceCount:
            faces = faces.sort_values("FaceScore", ascending=False, kind="stable")
            selectedFace = faces.iloc[0]

        row = {
            "frame_index": int(frameIndex),
            "video_time_s": frameIndex / fps if fps else None,
            "face_detected": selectedFace is not None,
            "face_count": faceCount,
            "face_selection_status": (
                "no_face"
                if selectedFace is None
                else "single_face"
                if faceCount == 1
                else "highest_confidence"
            ),
            "face_score": (
                float(selectedFace.get("FaceScore"))
                if selectedFace is not None and pd.notna(selectedFace.get("FaceScore"))
                else None
            ),
        }

        for auColumn in auColumns:
            value = selectedFace.get(auColumn) if selectedFace is not None else None
            row[f"{auColumn.lower()}_score"] = (
                float(value) if value is not None and pd.notna(value) else None
            )
        rows.append(row)

    return pd.DataFrame(rows)


def buildQc(data):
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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporaryPath = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporaryPath.write_text(
            json.dumps(value, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temporaryPath, path)
    finally:
        temporaryPath.unlink(missing_ok=True)


def writeCsvAtomic(data, path, **csvOptions):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporaryPath = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        data.to_csv(temporaryPath, index=False, **csvOptions)
        os.replace(temporaryPath, path)
    finally:
        temporaryPath.unlink(missing_ok=True)


def utcNow():
    return datetime.now(timezone.utc).isoformat()
