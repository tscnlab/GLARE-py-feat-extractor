"""Tests for timer parsing, QC, integrity, and bundle reuse."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from facsPipeline.timer_ocr import (
    buildTimerQc,
    buildTimerSeconds,
    extractTimerBundle,
    matchingTimerExport,
    parseTimerText,
    timerFramesFile,
    timerManifestFile,
    timerObservationsFile,
    timerQcFile,
)


def exampleObservations():
    """Return deterministic accepted and rejected OCR rows for tests."""
    return pd.DataFrame(
        {
            "frame_index": [0, 1, 2, 3],
            "raw_text": ["1O:59:59", "10:59:59", "bad", "11:00:00"],
            "normalized_text": ["10:59:59", "10:59:59", "BAD", "11:00:00"],
            "timer_value": ["10:59:59", "10:59:59", None, "11:00:00"],
            "clock_second": [39599, 39599, None, 39600],
            "confidence": [0.99, 0.95, 0.98, 0.97],
            "recognition_status": [
                "recognized",
                "recognized",
                "rejected",
                "recognized",
            ],
        }
    )


class TimerSequenceTests(unittest.TestCase):
    """Verify OCR normalization and construction of timer intervals."""

    def test_normalizes_clock_text_and_keeps_auditable_gaps(self):
        """Common OCR substitutions normalize while rejected gaps persist."""
        normalized, timerValue, clockSecond = parseTimerText("1O:59:59")

        self.assertEqual(normalized, "10:59:59")
        self.assertEqual(timerValue, "10:59:59")
        self.assertEqual(clockSecond, 39599)

        seconds = buildTimerSeconds(exampleObservations())

        self.assertEqual(seconds["video_second"].tolist(), [0.0, 1.0])
        self.assertEqual(seconds["first_frame"].tolist(), [0, 3])
        self.assertEqual(seconds["last_frame"].tolist(), [1, 3])
        self.assertEqual(seconds["clock_gap_from_previous"].tolist(), [0, 1])

    def test_rejects_nonmonotonic_clock_values(self):
        """Clock values that run backward invalidate the timer sequence."""
        observations = exampleObservations()
        observations.loc[3, "clock_second"] = 39598
        observations.loc[3, "timer_value"] = "10:59:58"

        with self.assertRaisesRegex(ValueError, "not monotonic"):
            buildTimerSeconds(observations)

    def test_builds_qc_for_accepted_and_rejected_frames(self):
        """QC reports frame coverage and interval metrics."""
        observations = exampleObservations()
        seconds = buildTimerSeconds(observations)

        qc = buildTimerQc(observations, seconds, processedFrameCount=4)

        self.assertEqual(qc["processed_frame_count"], 4)
        self.assertEqual(qc["recognized_frame_count"], 3)
        self.assertEqual(qc["rejected_frame_count"], 1)
        self.assertEqual(qc["recognized_frame_fraction"], 0.75)
        self.assertEqual(qc["timer_interval_count"], 2)
        self.assertTrue(qc["timer_values_monotonic"])

class TimerBundleTests(unittest.TestCase):
    """Verify timestamp artifact writing, hashing, and safe reuse."""

    metadata = {
        "fps": 30.0,
        "frame_count": 300,
        "frame_width": 640,
        "frame_height": 480,
        "duration_s": 10.0,
        "time_source": "burned_in_digital_clock_ocr",
    }
    provenance = {
        "release_id": "v0.2.0",
        "is_release": True,
        "git_commit": "a" * 40,
    }

    def test_writes_and_reuses_complete_timestamp_bundle(self):
        """A valid timestamp bundle is written once and then reused."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            video = root / "recording.avi"
            video.write_bytes(b"video")
            output = root / "timestamps"
            recognizerProvider = Mock(return_value=object())

            with (
                patch(
                    "facsPipeline.timer_ocr._videoMetadata",
                    return_value=self.metadata,
                ),
                patch(
                    "facsPipeline.timer_ocr._readTimerObservations",
                    return_value=(exampleObservations(), 4),
                ) as readTimerObservations,
            ):
                manifest = extractTimerBundle(
                    inputVideo=video,
                    outputFolder=output,
                    testDurationSeconds=1,
                    progress=False,
                    recognizerProvider=recognizerProvider,
                    extractorProvenance=self.provenance,
                )
                reused = extractTimerBundle(
                    inputVideo=video,
                    outputFolder=output,
                    testDurationSeconds=1,
                    progress=False,
                    recognizerProvider=recognizerProvider,
                    extractorProvenance=self.provenance,
                )

            self.assertFalse(manifest["reused"])
            self.assertTrue(reused["reused"])
            self.assertEqual(recognizerProvider.call_count, 1)
            self.assertEqual(readTimerObservations.call_count, 1)
            self.assertTrue((output / timerObservationsFile).is_file())
            self.assertTrue((output / timerFramesFile).is_file())
            self.assertTrue((output / timerQcFile).is_file())
            self.assertTrue((output / timerManifestFile).is_file())
            self.assertEqual(manifest["video"]["frame_count"], 4)
            self.assertEqual(
                manifest["input_video_identity"]["sha256_scope"],
                "not_computed_for_short_test",
            )

    def test_tampered_timestamp_table_is_not_reused(self):
        """Changing an interval table after export invalidates reuse."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            video = root / "recording.avi"
            video.write_bytes(b"video")
            output = root / "timestamps"

            with (
                patch(
                    "facsPipeline.timer_ocr._videoMetadata",
                    return_value=self.metadata,
                ),
                patch(
                    "facsPipeline.timer_ocr._readTimerObservations",
                    return_value=(exampleObservations(), 4),
                ),
            ):
                manifest = extractTimerBundle(
                    inputVideo=video,
                    outputFolder=output,
                    testDurationSeconds=1,
                    progress=False,
                    recognizerProvider=lambda: object(),
                    extractorProvenance=self.provenance,
                )

            (output / timerFramesFile).write_text("tampered", encoding="utf-8")

            self.assertIsNone(
                matchingTimerExport(
                    output,
                    manifest["input_video_identity"],
                    manifest["extraction_config"],
                )
            )


if __name__ == "__main__":
    unittest.main()
