"""Resolve compute devices and construct supported Py-Feat detectors."""

import torch


def getAutoDevice():
    """Return the preferred available device in CUDA, MPS, CPU order."""
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def resolveDevice(device="auto"):
    """Resolve and validate a requested compute device string."""
    if device == "auto":
        return getAutoDevice()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available to PyTorch")
    if device == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("MPS was requested but is not available to PyTorch")
    if device not in ("cpu", "cuda", "mps"):
        raise ValueError("device must be auto, cpu, cuda, or mps")
    return device


def createDetectorV1(device="auto", announce=True):
    """Create and return the configured legacy Py-Feat v1 detector."""
    from feat import Detectorv1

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
    """Create and return Py-Feat v2 with the requested device and threshold."""
    from feat import Detectorv2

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
    """Create the named Py-Feat detector and return its initialized model."""
    if detectorName == "v1":
        return createDetectorV1(device, announce=announce)
    if detectorName == "v2":
        return createDetectorV2(
            device,
            faceDetectionThreshold,
            announce=announce,
        )
    raise ValueError("detectorName must be v1 or v2")
