"""Tests for AU table normalization helpers."""

import unittest

import pandas as pd

from facsPipeline.bundle import normalizePredictions


class PredictionNormalizationTests(unittest.TestCase):
    """Verify source-frame identity in normalized output tables."""

    def test_frame_offset_preserves_absolute_source_indices(self):
        """A bounded segment reports absolute source-frame indices."""
        predictions = pd.DataFrame(columns=["frame", "FaceScore"])

        normalized = normalizePredictions(
            predictions,
            frameCount=4,
            frameStep=2,
            frameOffset=5,
        )

        self.assertEqual(normalized["frame_index"].tolist(), [5, 7])
        self.assertNotIn("video_time_s", normalized.columns)


if __name__ == "__main__":
    unittest.main()
