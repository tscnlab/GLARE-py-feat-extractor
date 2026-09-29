import unittest
from os import pathsep
from pathlib import Path
from unittest.mock import patch

from extract_action_units import (
    _configureMacosFfmpegLibraries,
    _requireFfmpeg,
    buildParser,
)


class ScriptArgumentTests(unittest.TestCase):
    def test_defaults_run_both_detectors(self):
        args = buildParser().parse_args(
            ["--data-folder", "data/300", "--output-folder", "exports"]
        )

        self.assertEqual(args.data_folder, Path("data/300"))
        self.assertEqual(args.output_folder, Path("exports"))
        self.assertEqual(tuple(args.detectors), ("v1", "v2"))
        self.assertFalse(args.recursive)
        self.assertFalse(args.overwrite)
        self.assertFalse(args.require_release)
        self.assertIsNone(args.test_duration_seconds)

    def test_allows_one_detector_and_test_duration(self):
        args = buildParser().parse_args(
            [
                "--data-folder",
                "data",
                "--output-folder",
                "exports",
                "--recursive",
                "--detectors",
                "v1",
                "--test-duration-seconds",
                "2.5",
                "--overwrite",
                "--require-release",
            ]
        )

        self.assertEqual(args.detectors, ["v1"])
        self.assertTrue(args.recursive)
        self.assertTrue(args.overwrite)
        self.assertTrue(args.require_release)
        self.assertEqual(args.test_duration_seconds, 2.5)


class MacosFfmpegTests(unittest.TestCase):
    def test_restarts_with_homebrew_ffmpeg_library_path(self):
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
    def test_reports_missing_ffmpeg_with_actionable_message(self):
        with patch("extract_action_units.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "ffmpeg -version"):
                _requireFfmpeg()


if __name__ == "__main__":
    unittest.main()
