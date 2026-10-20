"""Verify build-time model loading without downloading weights in unit tests."""

import contextlib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import install_models


class InstallModelsTests(unittest.TestCase):
    """Check CPU installation and failures that must stop an image build."""

    @contextlib.contextmanager
    def model_dependencies(self, pose_model=object()):
        """Yield fake detector and pose loaders for the given pose-load result."""
        detector_v1, detector_v2 = Mock(), Mock()
        load_pose = Mock(return_value=pose_model)
        modules = {
            "feat": SimpleNamespace(Detectorv1=detector_v1, Detectorv2=detector_v2),
            "feat.utils.io": SimpleNamespace(
                get_resource_path=lambda: "image-env/feat/resources",
            ),
            "feat.utils.face_pose_mlp": SimpleNamespace(_load_pose_mlp=load_pose),
        }
        with patch.dict("sys.modules", modules), patch("builtins.print"):
            yield (detector_v1, detector_v2), load_pose

    def test_loads_both_detectors_and_lazy_pose_model_on_cpu(self):
        """Default installation covers both outputs and the inference-only model."""
        from facsPipeline.detectors import createDetector

        with self.model_dependencies() as (detectors, load_pose):
            cache = install_models.install_models()
            installation_calls = [detector.call_args for detector in detectors]
            for name, detector in zip(("v1", "v2"), detectors):
                detector.assert_called_once()
                detector.reset_mock()
                createDetector(name, device="cpu", announce=False)
            runtime_calls = [detector.call_args for detector in detectors]

        self.assertEqual(cache, Path("image-env/feat/resources"))
        self.assertEqual(installation_calls, runtime_calls)
        for call in installation_calls:
            self.assertEqual(call.kwargs["device"], "cpu")
        load_pose.assert_called_once_with(device="cpu")

    def test_missing_pose_model_fails_the_build(self):
        """Upstream's silent pose fallback becomes a build-time error."""
        with self.model_dependencies(pose_model=None):
            with self.assertRaisesRegex(RuntimeError, "pose MLP"):
                install_models.install_models()

    def test_detector_load_failure_propagates(self):
        """A failed download or incompatible checkpoint cannot report success."""
        with self.model_dependencies() as (detectors, _):
            detectors[0].side_effect = OSError("unreadable checkpoint")
            with self.assertRaisesRegex(OSError, "unreadable checkpoint"):
                install_models.main()


if __name__ == "__main__":
    unittest.main()
