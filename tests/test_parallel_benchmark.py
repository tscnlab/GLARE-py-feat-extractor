"""Verify GPU isolation, streaming extraction, and benchmark validation."""

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from benchmarks import benchmark_parallel as benchmark
from facsPipeline import parallel
from facsPipeline.batch import ParticipantVideo
from facsPipeline.bundle import sha256File, writeJsonAtomic


class WorkerTests(unittest.TestCase):
    """Check real subprocess boundaries and per-GPU scheduling contracts."""

    def test_four_workers_use_distinct_gpus_concurrently(self):
        """Four simultaneously active tasks must receive four different GPUs."""
        barrier = threading.Barrier(4)
        lock = threading.Lock()
        assigned = []

        def fakeRun(video, folder, gpu, batchSize, threads, frames, **options):
            """Hold each task until all four GPU assignments are active."""
            with lock:
                assigned.append(gpu)
            barrier.wait(timeout=5)
            return {"participant": video.participantId}

        videos = [ParticipantVideo(str(i), Path(f"{i}.avi")) for i in range(4)]
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(parallel, "runVideo", side_effect=fakeRun),
            patch.object(parallel.subprocess, "Popen") as monitor,
        ):
            result = parallel.runPhase(videos, Path(temporary) / "parallel", 4, 16, 8)
        self.assertEqual(sorted(assigned), [0, 1, 2, 3])
        self.assertEqual(len(result["videos"]), 4)
        monitor.return_value.terminate.assert_called_once()

    def test_subprocess_gets_its_gpu_and_thread_limits(self):
        """Worker settings override inherited values before Python imports."""
        with tempfile.TemporaryDirectory(prefix="benchmark paths ") as temporary:
            root = Path(temporary)
            video = ParticipantVideo("300", root / "recording.avi")

            def fakeRun(command, **options):
                """Return a worker report without starting CUDA inference."""
                writeJsonAtomic({"participant": "300"}, root / "300" / "worker.json")

            with patch.object(parallel.subprocess, "run", side_effect=fakeRun) as run:
                parallel.runVideo(video, root, 3, 16, 8)
            command = run.call_args.args[0]
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3")
            self.assertTrue(all(env[name] == "8" for name in parallel.THREAD_VARIABLES))
            self.assertIn(str(video.videoPath), command)
            self.assertIn("worker", command)
            self.assertNotIn("--test-duration-frames", command)
            self.assertEqual(command[command.index("--frames") + 1], "2000")
            self.assertTrue(run.call_args.kwargs["check"])

    def test_worker_sets_streaming_bounds_and_hashes_only_full_sources(self):
        """Both detectors share a full-source hash or receive streaming bounds."""
        import torch

        for frames, resume in ((0, False), (2000, False), (0, True)):
            with self.subTest(frames=frames, resume=resume), tempfile.TemporaryDirectory() as temporary:
                args = argparse.Namespace(video=Path(temporary) / "recording.avi",
                                          participant="300", output_folder=Path(temporary),
                                          batch_size=16, frames=frames, resume=resume)
                if resume:
                    completed = Path(temporary) / "300/py-feat-v1/manifest.json"
                    completed.parent.mkdir(parents=True)
                    completed.touch()
                with (
                    patch("facsPipeline.extraction.extractBundle", return_value={"reused": False}) as extract,
                    patch.object(parallel, "sha256File", return_value="source-hash") as digest,
                    patch.object(parallel, "getExtractorProvenance", return_value={}),
                    patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2"}),
                    patch.object(torch.cuda, "is_available", return_value=True),
                    patch.object(torch.cuda, "get_device_properties",
                                 return_value=argparse.Namespace(name="test", uuid="uuid")),
                    patch.object(torch.cuda, "synchronize"),
                    patch.object(torch, "ones"),
                ):
                    parallel.extractVideo(args)
                if frames:
                    digest.assert_not_called()
                else:
                    digest.assert_called_once_with(args.video)
                self.assertEqual([call.kwargs["detectorName"] for call in extract.call_args_list],
                                 ["v1", "v2"])
                for call in extract.call_args_list:
                    self.assertEqual(call.kwargs["inputVideoSha256"], None if frames else "source-hash")
                    self.assertEqual(call.kwargs["batchSize"], 16)
                    self.assertEqual(call.kwargs["device"], "cuda")
                    self.assertEqual(call.kwargs["testDurationFrames"], frames or None)
                    self.assertEqual(call.kwargs["streamTest"], bool(frames))
                    self.assertEqual(call.kwargs["overwrite"], resume and call.kwargs["detectorName"] == "v2")
                self.assertTrue((Path(temporary) / "300" / "worker.json").is_file())


class BundleComparisonTests(unittest.TestCase):
    """Distinguish acceptable score differences from invalid exports."""

    def makeBundle(self, folder, scores=(0.1, 0.2), duration=None):
        """Write a small full-video or bounded-streaming bundle fixture."""
        folder.mkdir()
        with (folder / "action_units.csv").open("w") as handle:
            writer = csv.writer(handle)
            writer.writerow(("frame_index", "face_detected", "face_count",
                             "face_selection_status", "au01_score"))
            for frame, score in enumerate(scores):
                writer.writerow((frame, True, 1, "single_face", score))
        qc = {"sampled_frame_count": len(scores), "detected_frame_count": len(scores),
              "missing_face_frame_count": 0, "multiple_face_frame_count": 0}
        writeJsonAtomic(qc, folder / "qc.json")
        manifest = {
            "reused": False,
            "input_video_identity": {
                "sha256_scope": "full_file" if duration is None else "not_computed_for_short_test",
                "sha256": "source" if duration is None else None,
            },
            "source_video_file": "recording.avi", "source_video": {"frame_count": 2},
            "video": {"frame_count": 2, "start_frame": 0},
            "extraction_config": {"test_duration_frames": duration, "batch_size": 16},
            "au_columns": ["au01_score"], "model_id": "xgb", "pyfeat_version": "test",
            "torch_version": "test", "torchvision_version": "test",
            "torchcodec_version": "test",
            "action_units_sha256": sha256File(folder / "action_units.csv"),
            "qc_sha256": sha256File(folder / "qc.json"),
        }
        if duration is not None:
            manifest["extraction_config"]["test_frame_loading"] = "video"
        writeJsonAtomic(manifest, folder / "manifest.json")

    def test_reports_score_differences_without_rejecting_them(self):
        """Changed AU scores are measured, rather than silently treated as equal."""
        with tempfile.TemporaryDirectory() as temporary:
            left, right = Path(temporary) / "serial", Path(temporary) / "parallel"
            self.makeBundle(left)
            self.makeBundle(right, (0.1, 0.5))
            result = benchmark.compareBundles(left, right)
        self.assertEqual(result["frames"], 2)
        self.assertAlmostEqual(result["mean_absolute_au_difference"], 0.15)
        self.assertAlmostEqual(result["max_absolute_au_difference"], 0.3)

    def test_rejects_corrupted_csv_and_incomplete_video(self):
        """Neither a broken hash nor a self-consistent truncated CSV passes."""
        for corrupt in (True, False):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as temporary:
                left, right = Path(temporary) / "serial", Path(temporary) / "parallel"
                self.makeBundle(left)
                self.makeBundle(right, (0.1,))
                if corrupt:
                    with (right / "action_units.csv").open("a") as handle:
                        handle.write("broken\n")
                with self.assertRaises(ValueError):
                    benchmark.compareBundles(left, right)

    def test_rejects_changed_source_identity(self):
        """A phase cannot substitute a different source under the same ID."""
        with tempfile.TemporaryDirectory() as temporary:
            left, right = Path(temporary) / "serial", Path(temporary) / "parallel"
            self.makeBundle(left)
            self.makeBundle(right)
            manifest = json.loads((right / "manifest.json").read_text())
            manifest["input_video_identity"]["sha256"] = "different-source"
            writeJsonAtomic(manifest, right / "manifest.json")
            with self.assertRaisesRegex(ValueError, "input_video_identity"):
                benchmark.compareBundles(left, right)

    def test_controller_summarizes_both_phases_and_all_eight_pairs(self):
        """Exercise discovery, scheduling, validation, and summary generation."""
        import torch

        def fakeRun(video, folder, gpu, batchSize, threads, frames, **options):
            """Create fresh complete exports for both detectors in each phase."""
            participant = folder / video.participantId
            participant.mkdir()
            for detector in ("v1", "v2"):
                self.makeBundle(participant / f"py-feat-{detector}", duration=frames or None)
            return {"participant": video.participantId, "gpu": gpu}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for participant in ("300", "301", "302", "303"):
                source = root / "data" / participant / "recording.avi"
                source.parent.mkdir(parents=True)
                source.touch()
            output = root / "results"
            with (
                patch.object(torch.cuda, "device_count", return_value=4),
                patch.object(torch.cuda, "get_device_properties", return_value="test GPU"),
                patch.object(benchmark, "getExtractorProvenance", return_value={}),
                patch.object(parallel, "runVideo", side_effect=fakeRun),
                patch.object(parallel.subprocess, "Popen"),
                patch("builtins.print"),
            ):
                benchmark.main(["run", "--data-folder", str(root / "data"),
                                "--output-folder", str(output), "--parallel-first"])
            summary = json.loads((output / "summary.json").read_text())
            plan = json.loads((output / "plan.json").read_text())
            self.assertEqual(plan["phase_order"], ["parallel", "sequential"])
            self.assertEqual(plan["frames_per_video"], 2000)
            self.assertEqual(summary["source_frames"], 8)
            self.assertEqual(len(summary["comparisons"]), 8)
            self.assertEqual(summary["parallel"]["workers"], 4)
            self.assertEqual(summary["sequential"]["workers"], 1)
            self.assertTrue(all(pair["max_absolute_au_difference"] == 0
                                for pair in summary["comparisons"].values()))

    def test_bounded_streaming_compares_only_requested_source_frames(self):
        """A complete two-frame segment from a longer source passes validation."""
        with tempfile.TemporaryDirectory() as temporary:
            left, right = Path(temporary) / "serial", Path(temporary) / "parallel"
            for folder in (left, right):
                self.makeBundle(folder, duration=2)
                manifest = json.loads((folder / "manifest.json").read_text())
                manifest["source_video"]["frame_count"] = 10
                writeJsonAtomic(manifest, folder / "manifest.json")
            result = benchmark.compareBundles(left, right)
        self.assertEqual(result["frames"], 2)


if __name__ == "__main__":
    unittest.main()
