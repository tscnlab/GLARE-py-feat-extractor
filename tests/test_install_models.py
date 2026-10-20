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
        create_detector = Mock()
        load_pose = Mock(return_value=pose_model)
        modules = {
            "feat.utils.io": SimpleNamespace(
                get_resource_path=lambda: "image-env/feat/resources",
            ),
            "feat.utils.face_pose_mlp": SimpleNamespace(_load_pose_mlp=load_pose),
            "facsPipeline.detectors": SimpleNamespace(createDetector=create_detector),
        }
        with patch.dict("sys.modules", modules), patch("builtins.print"):
            yield create_detector, load_pose

    def test_loads_both_detectors_and_lazy_pose_model_on_cpu(self):
        """Default installation covers both outputs and the inference-only model."""
        with self.model_dependencies() as (create_detector, load_pose):
            cache = install_models.install_models()

        self.assertEqual(cache, Path("image-env/feat/resources"))
        self.assertEqual(
            [call.args[0] for call in create_detector.call_args_list], ["v1", "v2"],
        )
        for call in create_detector.call_args_list:
            self.assertEqual(call.kwargs["device"], "cpu")
        load_pose.assert_called_once_with(device="cpu")

    def test_missing_pose_model_fails_the_build(self):
        """Upstream's silent pose fallback becomes a build-time error."""
        with self.model_dependencies(pose_model=None):
            with self.assertRaisesRegex(RuntimeError, "pose MLP"):
                install_models.install_models()

    def test_detector_load_failure_propagates(self):
        """A failed download or incompatible checkpoint cannot report success."""
        with self.model_dependencies() as (create_detector, _):
            create_detector.side_effect = OSError("unreadable checkpoint")
            with self.assertRaisesRegex(OSError, "unreadable checkpoint"):
                install_models.main()


if __name__ == "__main__":
    unittest.main()
