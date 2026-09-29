import unittest
from unittest.mock import Mock, patch

from facsPipeline import detectors


class DeviceResolutionTests(unittest.TestCase):
    def test_auto_prefers_cuda(self):
        with patch.object(detectors.torch.cuda, "is_available", return_value=True):
            self.assertEqual(detectors.getAutoDevice(), "cuda")

    def test_auto_uses_mps_when_cuda_is_unavailable(self):
        mps = Mock()
        mps.is_available.return_value = True
        with (
            patch.object(detectors.torch.cuda, "is_available", return_value=False),
            patch.object(detectors.torch.backends, "mps", mps),
        ):
            self.assertEqual(detectors.getAutoDevice(), "mps")

    def test_rejects_unavailable_requested_cuda(self):
        with patch.object(detectors.torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA was requested"):
                detectors.resolveDevice("cuda")


if __name__ == "__main__":
    unittest.main()
