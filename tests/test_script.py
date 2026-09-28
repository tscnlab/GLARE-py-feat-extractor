import unittest
from pathlib import Path

from extract_action_units import buildParser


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
            ]
        )

        self.assertEqual(args.detectors, ["v1"])
        self.assertTrue(args.recursive)
        self.assertTrue(args.overwrite)
        self.assertEqual(args.test_duration_seconds, 2.5)


if __name__ == "__main__":
    unittest.main()
