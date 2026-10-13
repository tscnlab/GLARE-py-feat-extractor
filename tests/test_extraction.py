"""Tests for bounded Py-Feat frame selection."""

import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from facsPipeline.extraction import _loadTestFrames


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


if __name__ == "__main__":
    unittest.main()
