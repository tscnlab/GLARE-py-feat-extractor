"""Check the one-node production launcher, allocation guards and fresh outputs."""

import argparse
import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import extract_parallel as production
from facsPipeline.batch import ParticipantVideo
from facsPipeline import parallel


class ProductionTests(unittest.TestCase):
    """Verify complete one-node scheduling and refusal of existing outputs."""

    def makeVideos(self, root, count=24):
        """Create ordered source fixtures with varying sizes and return their IDs."""
        videos = []
        for index in range(count):
            participant = str(300 + index)
            video = root / participant / "recording.avi"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"x" * (index + 1))
            videos.append(ParticipantVideo(participant, video))
        return videos

    def test_production_runs_one_full_phase_on_all_participants(self):
        """Production omits the sequential baseline and forwards the frozen source ID."""
        import torch

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.makeVideos(root / "data")
            with (
                patch.object(production, "getExtractorProvenance", return_value={
                    "working_tree_dirty": False, "source_fingerprint": "git:fixed"}),
                patch.object(torch.cuda, "device_count", return_value=4),
                patch.object(production, "runPhase") as phase,
                patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "32"}),
            ):
                production.main(["run", "--data-folder", str(root / "data"),
                                 "--output-folder", str(root / "out"),
                                 "--expected-participants", "24"])
            phase.assert_called_once()
            self.assertEqual(len(phase.call_args.args[0]), 24)
            self.assertEqual(phase.call_args.args[2:5], (4, 16, 8))
            self.assertEqual(phase.call_args.kwargs["frames"], 0)
            self.assertEqual(phase.call_args.kwargs["expectedSource"], "git:fixed")

    def test_wrong_participant_count_fails_before_workers(self):
        """A misplaced data root cannot silently launch an incomplete dataset."""
        import torch

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.makeVideos(root / "data", 4)
            with (
                patch.object(production, "getExtractorProvenance", return_value={"working_tree_dirty": False}),
                patch.object(torch.cuda, "device_count", return_value=4),
                patch.object(production, "runPhase") as phase,
            ):
                with self.assertRaisesRegex(ValueError, "Expected 24.*found 4"):
                    production.main(["run", "--data-folder", str(root / "data"),
                                     "--output-folder", str(root / "out"),
                                     "--expected-participants", "24"])
            phase.assert_not_called()

    def test_changed_checkout_fails_before_cuda_or_extraction(self):
        """Queued workers cannot silently switch to new source after a git pull."""
        with patch.object(parallel, "getExtractorProvenance", return_value={
            "source_fingerprint": "git:new",
        }):
            with self.assertRaisesRegex(RuntimeError, "checkout changed"):
                parallel.extractVideo(argparse.Namespace(expected_source="git:old"))

    def test_existing_participant_is_refused_before_workers(self):
        """A production rerun cannot overwrite or reuse measurements."""
        import torch
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.makeVideos(root / "data", 1)
            (root / "out/300").mkdir(parents=True)
            with patch.object(production, "getExtractorProvenance", return_value={"working_tree_dirty": False}), \
                    patch.object(torch.cuda, "device_count", return_value=4), \
                    patch.object(production, "runPhase") as phase:
                with self.assertRaises(FileExistsError):
                    production.main(["run", "--data-folder", str(root / "data"), "--output-folder", str(root / "out")])
            phase.assert_not_called()


class ShellLauncherTests(unittest.TestCase):
    """Check the actual production shell command without a cluster or GPU."""

    def test_single_node_submission_keeps_logs_outside_publication_tree(self):
        """The launcher records its command, binds separate logs and refuses a rerun."""
        script = Path(__file__).resolve().parents[1] / "run.sh"
        with tempfile.TemporaryDirectory(prefix="pyfeat paths ") as temporary:
            root = Path(temporary)
            (root / "run.sh").symlink_to(script)
            (root / "data").mkdir()
            (root / "GLARE-py-feat-extractor.sif").touch()
            executables = {
                "srun": f'''#!{sys.executable}
import json,os,sys
from pathlib import Path
Path(os.environ['CALL_LOG']).write_text(json.dumps(sys.argv[1:]))
''',
                "sha256sum": '#!/bin/sh\nprintf "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  image\\n"\n',
                "nvidia-smi": '#!/bin/sh\nexit 0\n',
            }
            for name, content in executables.items():
                executable = root / name
                executable.write_text(content)
                executable.chmod(0o755)
            environment = {**os.environ, "PATH": str(root) + os.pathsep + os.environ["PATH"],
                           "DATA_ROOT": str(root / "data"), "OUTPUT_ROOT": str(root / "out"),
                           "SLURM_JOB_ID": "123", "SLURM_CPUS_PER_TASK": "32", "SLURM_JOB_NUM_NODES": "1",
                           "CALL_LOG": str(root / "call.json")}
            result = subprocess.run(["bash", str(script)], cwd=root, env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            args = json.loads((root / "call.json").read_text())
            for flag, value in (("--workers", "4"), ("--threads", "8"), ("--batch-size", "16"),
                                ("--expected-participants", "24"), ("--log-folder", "/logs")):
                self.assertEqual(args[args.index(flag) + 1], value)
            self.assertIn(str((root / "logs/pyfeat-123").resolve()) + ":/logs", args)
            self.assertTrue((root / "logs/pyfeat-123/command.txt").exists())
            # Replay the recorded command through a stub, including paths with spaces.
            recorded = (root / "logs/pyfeat-123/command.txt").read_text()
            replay = subprocess.run(["bash", "-c", 'sbatch() { printf "<%s>\n" "$@"; }; ' + recorded],
                                    capture_output=True, text=True, check=True)
            self.assertEqual(replay.stdout.splitlines(), ["<run.sh>"])
            self.assertFalse(list((root / "out").iterdir()))
            again = subprocess.run(["bash", str(script)], cwd=root, env=environment, capture_output=True, text=True)
            self.assertNotEqual(again.returncode, 0)


    def test_missing_input_or_image_reports_path_before_creating_outputs(self):
        """Early path failures must explain empty jobs without touching export folders."""
        script = Path(__file__).resolve().parents[1] / "run.sh"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            environment = {**os.environ, "DATA_ROOT": str(root / "missing-data"),
                           "OUTPUT_ROOT": str(root / "out"), "CONTAINER_IMAGE": str(root / "missing.sif"),
                           "SLURM_JOB_ID": "test", "SLURM_CPUS_PER_TASK": "32"}
            result = subprocess.run(["bash", str(script)], cwd=root, env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(environment["DATA_ROOT"], result.stderr)
            self.assertIn("Input directory", result.stderr)
            self.assertFalse((root / "out").exists())
            (root / "missing-data").mkdir()
            result = subprocess.run(["bash", str(script)], cwd=root, env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(environment["CONTAINER_IMAGE"], result.stderr)
            self.assertIn("Container image", result.stderr)
            self.assertFalse((root / "out").exists())



if __name__ == "__main__":
    unittest.main()
