"""Tests for bounded Py-Feat frame selection."""

import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from facsPipeline.extraction import _detectStreamingSegment, _loadTestFrames


class TestFrameLoadingTests(unittest.TestCase):
    """Verify short tests select exact source-frame slices before sampling."""

    def test_loads_frame_count_from_selected_start_frame(self):
        """The decoded segment starts at the requested zero-based source frame."""
        decoded = np.arange(10)
        ioModule = types.ModuleType("feat.utils.io")
        ioModule.decode_video = lambda path: decoded
        utilsModule = types.ModuleType("feat.utils")
        utilsModule.io = ioModule
        featModule = types.ModuleType("feat")
        featModule.utils = utilsModule

        with patch.dict(
            sys.modules,
            {
                "feat": featModule,
                "feat.utils": utilsModule,
                "feat.utils.io": ioModule,
            },
        ):
            frames, analyzedFrameCount = _loadTestFrames(
                "video.mp4",
                {"frame_count": 10},
                testStartFrame=3,
                testDurationFrames=4,
                frameStep=2,
            )

        np.testing.assert_array_equal(frames, [3, 5])
        self.assertEqual(analyzedFrameCount, 4)

    def test_omitted_duration_loads_all_frames_after_start(self):
        """A start frame alone analyzes every remaining decoded frame."""
        decoded = np.arange(7)
        ioModule = types.ModuleType("feat.utils.io")
        ioModule.decode_video = lambda path: decoded
        utilsModule = types.ModuleType("feat.utils")
        utilsModule.io = ioModule
        featModule = types.ModuleType("feat")
        featModule.utils = utilsModule

        with patch.dict(
            sys.modules,
            {
                "feat": featModule,
                "feat.utils": utilsModule,
                "feat.utils.io": ioModule,
            },
        ):
            frames, analyzedFrameCount = _loadTestFrames(
                "video.mp4",
                {"frame_count": 7},
                testStartFrame=4,
                testDurationFrames=None,
                frameStep=1,
            )

        np.testing.assert_array_equal(frames, [4, 5, 6])
        self.assertEqual(analyzedFrameCount, 3)


class StreamingFrameTests(unittest.TestCase):
    """Verify bounded decoding through the native video dataset factory."""

    def test_streams_exact_indices_and_restores_factory_on_success_or_failure(self):
        """Boundaries, sampling, and cleanup hold without preloading images."""
        for fail in (False, True):
            with self.subTest(fail=fail):
                decoded = []
                module = types.ModuleType("benchmark_fake_detector")

                class VideoDataset:
                    """Simulate an indexed video with lazy image decoding."""

                    def __init__(self, *args, **kwargs):
                        """Read metadata only, leaving images undecoded."""
                        self.video_frames = np.arange(10)

                    def __len__(self):
                        """Return the selected frame count without decoding."""
                        return len(self.video_frames)

                    def __getitem__(self, index):
                        """Decode just the indexed source frame."""
                        frame = int(self.video_frames[index])
                        decoded.append(frame)
                        return frame

                class Detector:
                    """Exercise the same dataset-factory lookup as Py-Feat."""

                    def detect(self, path, data_type):
                        """Iterate the video dataset and optionally fail."""
                        self.data_type = data_type
                        dataset = module.VideoDataset(path)
                        if decoded:
                            raise AssertionError("The constructor preloaded images")
                        frames = [dataset[index] for index in range(len(dataset))]
                        if fail:
                            raise RuntimeError("inference failed")
                        return pd.DataFrame({"frame": frames})

                Detector.__module__ = module.__name__
                module.VideoDataset = VideoDataset
                detector = Detector()
                with patch.dict(sys.modules, {module.__name__: module}):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "inference failed"):
                            _detectStreamingSegment(detector, "video.avi", {}, 5, 4, 2)
                    else:
                        result, count = _detectStreamingSegment(
                            detector, "video.avi", {}, 5, 4, 2,
                        )
                        self.assertEqual(result["frame"].tolist(), [0, 2])
                        self.assertEqual(count, 4)
                self.assertEqual(decoded, [5, 7])
                self.assertEqual(detector.data_type, "video")
                self.assertIs(module.VideoDataset, VideoDataset)


if __name__ == "__main__":
    unittest.main()
