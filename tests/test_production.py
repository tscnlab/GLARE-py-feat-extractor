"""Check production partitioning, allocation guards, and safe worker reuse."""

import argparse
import fcntl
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
    """Verify all inputs are scheduled once across modular node assignments."""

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

    def test_one_and_two_node_partitions_cover_each_video_once(self):
        """Switching node count changes assignments without duplication or omissions."""
        with tempfile.TemporaryDirectory() as temporary:
            videos = self.makeVideos(Path(temporary))
            single = production.partitionVideos(videos)
            left = production.partitionVideos(videos, 0, 2)
            right = production.partitionVideos(videos, 1, 2)
        self.assertEqual(len(single), 24)
        self.assertFalse(set(left).intersection(right))
        self.assertEqual(set(left + right), set(videos))
        self.assertEqual(single[0].participantId, "323")
        with self.assertRaises(ValueError):
            production.partitionVideos([], 2, 2)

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

    def test_participant_lock_rejects_concurrent_writer(self):
        """Two controllers cannot process the same participant output simultaneously."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            locks = root / "run_metadata/locks"
            locks.mkdir(parents=True)
            with (locks / "300.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    parallel.runVideo(ParticipantVideo("300", root / "recording.avi"),
                                      root, 0, 16, 8, 0)

    def test_submission_launches_one_controller_per_node_and_forwards_resume(self):
        """Exercise the actual shell launcher with two simulated Slurm nodes."""
        script = Path(__file__).resolve().parents[1] / "run.sh"
        with tempfile.TemporaryDirectory(prefix="production paths ") as temporary:
            root = Path(temporary).resolve()
            (root / "run.sh").symlink_to(script)
            (root / "GLARE-py-feat-extractor.sif").touch()
            commands = {
                "srun": f'''#!{sys.executable}
import os, subprocess, sys
command = sys.argv[sys.argv.index("bash"):]
for node in range(int(os.environ["SLURM_JOB_NUM_NODES"])):
    subprocess.run(command, env=dict(os.environ, SLURM_NODEID=str(node)), check=True)
''',
                "apptainer": f'''#!{sys.executable}
import json, os, sys
with open(os.environ["CALL_LOG"], "a") as handle:
    handle.write(json.dumps({{"args": sys.argv[1:], "gpu_limit": os.environ.get("APPTAINERENV_CUDA_VISIBLE_DEVICES"), "threads": os.environ["APPTAINERENV_OMP_NUM_THREADS"]}}) + "\\n")
''',
                "nvidia-smi": "#!/bin/sh\nexit 0\n",
                "sha256sum": "#!/bin/sh\nprintf 'image hash fixture\\n'\n",
            }
            for name, content in commands.items():
                executable = root / name
                executable.write_text(content)
                executable.chmod(0o755)
            environment = dict(os.environ, PATH=f"{root}:" + os.environ["PATH"],
                               DATA_ROOT=str(root), SLURM_JOB_ID="12345",
                               SLURM_CPUS_PER_TASK="32", SLURM_JOB_NUM_NODES="2",
                               CALL_LOG=str(root / "calls.jsonl"),
                               APPTAINERENV_CUDA_VISIBLE_DEVICES="0")
            completed = subprocess.run(["bash", str(script)], cwd=root, env=environment,
                                       capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            calls = [json.loads(line) for line in (root / "calls.jsonl").read_text().splitlines()]
            self.assertEqual(len(calls), 2)
            for node, call in enumerate(calls):
                args = call["args"]
                self.assertEqual(args[args.index("--node-index") + 1], str(node))
                self.assertEqual(args[args.index("--node-count") + 1], "2")
                self.assertEqual(args[args.index("--expected-participants") + 1], "24")
                self.assertIsNone(call["gpu_limit"])
                self.assertEqual(call["threads"], "8")
                self.assertNotIn("--resume", args)
            environment.update(RESUME="1", SLURM_JOB_ID="12346",
                               OUTPUT_ROOT=str(root / "exports/full-12345"))
            completed = subprocess.run(["bash", str(script)], cwd=root, env=environment,
                                       capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            calls = [json.loads(line) for line in (root / "calls.jsonl").read_text().splitlines()]
            self.assertTrue(all("--resume" in call["args"] for call in calls[2:]))


if __name__ == "__main__":
    unittest.main()
