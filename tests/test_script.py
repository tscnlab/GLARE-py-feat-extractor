"""Tests for script arguments and platform-specific FFmpeg setup."""

import unittest
from os import pathsep
from pathlib import Path
from unittest.mock import patch

from extract_action_units import (
    _configureMacosFfmpegLibraries,
    _requireFfmpeg,
    buildParser,
    main,
)


class ScriptArgumentTests(unittest.TestCase):
    """Verify command arguments and their portable defaults."""

    def test_defaults_run_all_outputs(self):
        """Omitting output selection schedules v1, v2, and timestamps."""
        args = buildParser().parse_args(
            ["--data-folder", "data/300", "--output-folder", "exports"]
        )

        self.assertEqual(args.data_folder, Path("data/300"))
        self.assertEqual(args.output_folder, Path("exports"))
        self.assertEqual(tuple(args.outputs), ("v1", "v2", "timestamps"))
        self.assertEqual(tuple(args.timer_roi), (238, 2, 141, 36))
        self.assertEqual(args.timer_device, "cpu")
        self.assertFalse(args.recursive)
        self.assertFalse(args.overwrite)
        self.assertFalse(args.require_release)
        self.assertIsNone(args.test_duration_seconds)

    def test_allows_selected_outputs_and_test_duration(self):
        """Explicit output, ROI, duration, overwrite, and release flags parse."""
        args = buildParser().parse_args(
            [
                "--data-folder",
                "data",
                "--output-folder",
                "exports",
                "--recursive",
                "--outputs",
                "v1",
                "timestamps",
                "--timer-roi",
                "10",
                "20",
                "100",
                "30",
                "--timer-min-confidence",
                "0.8",
                "--test-duration-seconds",
                "2.5",
                "--overwrite",
                "--require-release",
            ]
        )

        self.assertEqual(args.outputs, ["v1", "timestamps"])
        self.assertEqual(args.timer_roi, [10, 20, 100, 30])
        self.assertEqual(args.timer_min_confidence, 0.8)
        self.assertTrue(args.recursive)
        self.assertTrue(args.overwrite)
        self.assertTrue(args.require_release)
        self.assertEqual(args.test_duration_seconds, 2.5)


class MacosFfmpegTests(unittest.TestCase):
    """Verify Homebrew library discovery and one-time process replacement."""

    def test_restarts_with_homebrew_ffmpeg_library_path(self):
        """macOS restarts with the discovered Homebrew library path."""
        libraryFolder = Path("/opt/homebrew/opt/ffmpeg/lib")
        with (
            patch("extract_action_units.sys.platform", "darwin"),
            patch(
                "extract_action_units._homebrewFfmpegLibraryFolder",
                return_value=libraryFolder,
            ),
            patch.dict(
                "extract_action_units.os.environ",
                {"DYLD_FALLBACK_LIBRARY_PATH": "/existing/lib"},
                clear=True,
            ),
            patch("extract_action_units.os.execve") as execve,
        ):
            restarted = _configureMacosFfmpegLibraries()

        self.assertTrue(restarted)
        environment = execve.call_args.args[2]
        self.assertEqual(
            environment["DYLD_FALLBACK_LIBRARY_PATH"],
            f"{libraryFolder}{pathsep}/existing/lib",
        )
        self.assertEqual(
            environment["_PY_FEAT_EXTRACTOR_FFMPEG_CONFIGURED"],
            "1",
        )

    def test_does_not_restart_twice(self):
        """The environment marker prevents a process replacement loop."""
        with (
            patch("extract_action_units.sys.platform", "darwin"),
            patch.dict(
                "extract_action_units.os.environ",
                {"_PY_FEAT_EXTRACTOR_FFMPEG_CONFIGURED": "1"},
                clear=True,
            ),
            patch("extract_action_units.os.execve") as execve,
        ):
            restarted = _configureMacosFfmpegLibraries()

        self.assertFalse(restarted)
        execve.assert_not_called()


class FfmpegPreflightTests(unittest.TestCase):
    """Verify when the script requires a system FFmpeg executable."""

    def test_reports_missing_ffmpeg_with_actionable_message(self):
        """AU extraction reports how to verify a missing FFmpeg install."""
        with patch("extract_action_units.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "ffmpeg -version"):
                _requireFfmpeg()

    def test_timestamp_only_run_does_not_require_system_ffmpeg(self):
        """Timestamp-only extraction bypasses the AU FFmpeg preflight."""
        with (
            patch("extract_action_units._requireFfmpeg") as requireFfmpeg,
            patch("extract_action_units.extractDataFolder", return_value=[]),
            patch("builtins.print"),
        ):
            main(
                [
                    "--data-folder",
                    "data/300",
                    "--output-folder",
                    "exports",
                    "--outputs",
                    "timestamps",
                ]
            )

        requireFfmpeg.assert_not_called()


if __name__ == "__main__":
    unittest.main()
