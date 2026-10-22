"""Tests for AU table normalization helpers."""

import unittest

import pandas as pd
import numpy as np

from facsPipeline.bundle import normalizePredictions
from facsPipeline.constants import auColumns
from benchmarks.reference_normalization import normalizePredictions as reference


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

    def test_matches_reference_for_missing_faces_ties_and_sampling(self):
        """Stable face choice, missing values, and source grids stay byte-identical."""
        predictions = pd.DataFrame({
            "frame": [0, 0, 0, 2, 2, 3, 6, 7],
            "FaceScore": [0.8, 0.9, 0.9, 0, float("nan"), 0.7, 0.5, -1],
            "AU01": [0.1, 0.2, 0.3, 0.4, None, 0.6, 0.7, 0.8],
            "AU43": [None, 0.2, 0.3, 0.4, None, 0.6, 0.7, 0.8],
            "unused_embedding": [999] * 8,
        }, index=[0, 0, 1, 2, 3, 4, 5, 6])
        for frameCount, frameStep, offset in ((9, 1, 0), (8, 2, 10), (None, 1, 0)):
            with self.subTest(frameCount=frameCount, frameStep=frameStep):
                expected = reference(predictions, frameCount, frameStep, offset)
                actual = normalizePredictions(predictions, frameCount, frameStep, offset)
                self.assertEqual(actual.to_csv(index=False), expected.to_csv(index=False))
        self.assertEqual(normalizePredictions(predictions, 9, 1).iloc[0]["au01_score"], 0.2)

    def test_matches_reference_for_seeded_multiface_tables(self):
        """A randomized wide prediction table yields unchanged exported bytes."""
        rng = np.random.default_rng(20261022)
        data = pd.DataFrame(rng.random((400, len(auColumns))), columns=auColumns)
        data["frame"] = rng.integers(0, 120, size=len(data))
        data["FaceScore"] = rng.choice([0.0, 0.8, 0.95, np.nan], size=len(data))
        data.loc[::11, "AU01"] = np.nan
        data["unused"] = 123
        self.assertEqual(normalizePredictions(data, 125, 1).to_csv(index=False),
                         reference(data, 125, 1).to_csv(index=False))

    def test_empty_and_string_scores_retain_previous_conversion(self):
        """Empty inputs and string-valued scores keep existing export semantics."""
        for data, count in ((pd.DataFrame(), 0), (pd.DataFrame(), 3),
                            (pd.DataFrame({"frame": [0, 0], "FaceScore": ["0.8", "0.9"],
                                           "AU01": ["0.3", "nan"]}), 2)):
            with self.subTest(count=count):
                self.assertEqual(normalizePredictions(data, count, 1).to_csv(index=False),
                                 reference(data, count, 1).to_csv(index=False))


if __name__ == "__main__":
    unittest.main()
