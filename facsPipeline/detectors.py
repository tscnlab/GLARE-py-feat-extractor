import torch
from feat import Detectorv1, Detectorv2


def getAutoDevice():
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolveDevice(device="auto"):
    return getAutoDevice() if device == "auto" else device


def createDetectorV1(device="auto", announce=True):
    device = resolveDevice(device)
    if announce:
        print(f"Using device: {device}", flush=True)

    return Detectorv1(
        face_model="retinaface",
        landmark_model="mobilefacenet",
        au_model="xgb",
        emotion_model=None,
        identity_model=None,
        gaze_model=None,
        device=device,
    )


def createDetectorV2(device="auto", faceDetectionThreshold=0.95, announce=True):
    device = resolveDevice(device)
    if announce:
        print(f"Using device: {device}", flush=True)

    return Detectorv2(
        device=device,
        face_detection_threshold=faceDetectionThreshold,
        identity_model=None,
        amp=False,
    )


def createDetector(
    detectorName,
    device="auto",
    faceDetectionThreshold=0.95,
    announce=True,
):
    if detectorName == "v1":
        return createDetectorV1(device, announce=announce)
    if detectorName == "v2":
        return createDetectorV2(
            device,
            faceDetectionThreshold,
            announce=announce,
        )
    raise ValueError("detectorName must be v1 or v2")
