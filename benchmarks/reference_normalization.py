"""Frozen pre-optimization normalizer from commit 5c29a43; benchmark use only."""

import pandas as pd
from facsPipeline.constants import auColumns


def normalizePredictions(predictions, frameCount, frameStep, frameOffset=0):
    """Convert raw Py-Feat predictions into one auditable row per sampled frame.

    The highest-confidence detected face supplies AU scores. Frames without a
    face remain present with missing scores. ``frameCount`` and ``frameStep``
    define the expected frame grid. ``frameOffset`` maps a bounded-test tensor
    back to absolute source-video frame indices.
    """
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

        sourceFrameIndex = frameOffset + frameIndex
        row = {
            "frame_index": int(sourceFrameIndex),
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
