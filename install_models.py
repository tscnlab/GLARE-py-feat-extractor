"""Download and load the extractor's Py-Feat models during an image build."""

from pathlib import Path


def install_models() -> Path:
    """Install both configured detectors on CPU and return their shared cache.

    Uses the runtime detector factories so disabled emotion, identity, and gaze
    models are not downloaded. No GPU or input video is needed. Download or
    model-loading errors propagate to fail the image build.
    """
    # Import feat first so its OpenMP/XGBoost initialization precedes torch.
    from feat.utils.io import get_resource_path
    from feat.utils.face_pose_mlp import _load_pose_mlp

    from facsPipeline.detectors import createDetector

    model_path = Path(get_resource_path())
    for detector_name in ("v1", "v2"):
        print(f"Installing Py-Feat {detector_name} on CPU", flush=True)
        detector = createDetector(detector_name, device="cpu", announce=False)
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
