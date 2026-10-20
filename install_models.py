"""Download and load the extractor's Py-Feat models during an image build."""

from pathlib import Path


def install_models() -> Path:
    """Install both configured detectors on CPU and return their shared cache.

    Matches facsPipeline.detectors without importing the extractor, so only
    this script is needed in the image. No GPU or input video is needed.
    Download or model-loading errors propagate to fail the image build.
    """
    # Import feat first so its OpenMP/XGBoost initialization precedes torch.
    from feat import Detectorv1, Detectorv2
    from feat.utils.io import get_resource_path
    from feat.utils.face_pose_mlp import _load_pose_mlp

    model_path = Path(get_resource_path())
    # Keep these configurations aligned with facsPipeline/detectors.py.
    configurations = (
        ("v1", Detectorv1, dict(
            face_model="retinaface", landmark_model="mobilefacenet", au_model="xgb",
            emotion_model=None, identity_model=None, gaze_model=None, device="cpu",
        )),
        ("v2", Detectorv2, dict(
            device="cpu", face_detection_threshold=0.95, identity_model=None, amp=False,
        )),
    )
    for detector_name, detector_class, options in configurations:
        print(f"Installing Py-Feat {detector_name} on CPU", flush=True)
        detector = detector_class(**options)
        if detector_name == "v1":
            # v1 downloads this auxiliary model on first inference rather than
            # in its constructor. The pinned upstream loader returns None on
            # download failure, so turn that fallback into a build failure.
            if _load_pose_mlp(device="cpu") is None:
                raise RuntimeError("Py-Feat could not install the v1 pose MLP model")
        del detector
        print(f"Installed Py-Feat {detector_name} in {model_path}", flush=True)

    return model_path


def main() -> None:
    """Install every model required by the extractor's default outputs."""
    install_models()


if __name__ == "__main__":
    main()
