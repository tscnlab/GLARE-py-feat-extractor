"""Tests for script arguments and platform-specific FFmpeg setup."""

import contextlib
import io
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
        """Omitting output selection schedules only the two AU detectors."""
        args = buildParser().parse_args(
            ["--data-folder", "data/300", "--output-folder", "exports"]
        )

        self.assertEqual(args.data_folder, Path("data/300"))
        self.assertEqual(args.output_folder, Path("exports"))
        self.assertEqual(tuple(args.outputs), ("v1", "v2"))
        self.assertFalse(args.recursive)
        self.assertFalse(args.overwrite)
        self.assertFalse(args.require_release)
        self.assertIsNone(args.test_duration_frames)
        self.assertEqual(args.test_start_frame, 0)

    def test_allows_selected_outputs_and_test_frame_bounds(self):
        """Explicit output, frame bounds, overwrite, and release flags parse."""
        args = buildParser().parse_args(
            [
                "--data-folder",
                "data",
                "--output-folder",
                "exports",
                "--recursive",
                "--outputs",
                "v1",
                "v2",
                "--test-duration-frames",
                "300",
                "--test-start-frame",
                "120",
                "--overwrite",
                "--require-release",
            ]
        )

        self.assertEqual(args.outputs, ["v1", "v2"])
        self.assertTrue(args.recursive)
        self.assertTrue(args.overwrite)
        self.assertTrue(args.require_release)
        self.assertEqual(args.test_duration_frames, 300)
        self.assertEqual(args.test_start_frame, 120)

    def test_rejects_removed_timestamp_options(self):
        """Legacy timestamp selection and timer flags fail before extraction."""
        for option in (["--outputs", "timestamps"], ["--timer-scale", "3"]):
            with self.subTest(option=option), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    buildParser().parse_args(
                        ["--data-folder", "data/300", "--output-folder", "exports", *option]
                    )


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

    def test_default_run_requires_ffmpeg_and_forwards_only_au_options(self):
        """Default execution checks FFmpeg and forwards only AU settings."""
        with (
            patch("extract_action_units._requireFfmpeg") as requireFfmpeg,
            patch("extract_action_units.extractDataFolder", return_value=[]) as extract,
            patch("builtins.print"),
        ):
            main(
                [
                    "--data-folder",
                    "data/300",
                    "--output-folder",
                    "exports",
                ]
            )

        requireFfmpeg.assert_called_once_with()
        self.assertEqual(tuple(extract.call_args.kwargs["outputs"]), ("v1", "v2"))
        self.assertFalse(any(key.startswith("timer") for key in extract.call_args.kwargs))


if __name__ == "__main__":
    unittest.main()
