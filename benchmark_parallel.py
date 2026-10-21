"""Compare one and four GPU workers using bounded, incrementally decoded video."""

import argparse
from concurrent.futures import as_completed, ThreadPoolExecutor
import csv
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import queue
import resource
import subprocess
import sys
import time

from facsPipeline.batch import discoverParticipantVideos
from facsPipeline.bundle import sha256File, utcNow, writeJsonAtomic
from facsPipeline.provenance import getExtractorProvenance


THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def extractVideo(args):
    """Extract both detector bundles in this isolated GPU worker.

    ``args`` supplies the source, participant, batch size, and output root.
    Write standard bundles plus worker timing and peak host-memory metrics.
    """
    from facsPipeline.extraction import extractBundle
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The benchmark requires CUDA; CPU fallback is disabled")
    # CUDA_VISIBLE_DEVICES maps the worker's assigned physical GPU to cuda:0.
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()
    gpu = torch.cuda.get_device_properties(0)
    print(f"Participant {args.participant}: GPU {gpu.uuid}, "
          f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}", flush=True)
    provenance = getExtractorProvenance()
    # Bounded tests identify the source by size/mtime, matching existing short
    # tests. Avoid reading the entire source just to benchmark its first frames.
    sourceHash = sha256File(args.video) if args.frames == 0 else None
    durations = {}
    for detector in ("v1", "v2"):
        started = time.perf_counter()
        extractBundle(
            args.video,
            args.output_folder / args.participant / f"py-feat-{detector}",
            detectorName=detector,
            device="cuda",
            batchSize=args.batch_size,
            inputVideoSha256=sourceHash,
            extractorProvenance=provenance,
            testDurationFrames=args.frames or None,
            streamTest=args.frames > 0,
        )
        durations[detector] = time.perf_counter() - started
    usage = resource.getrusage(resource.RUSAGE_SELF)
    writeJsonAtomic({
        "participant": args.participant,
        "gpu": gpu.name,
        "gpu_uuid": str(gpu.uuid),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "detector_seconds": durations,
        "cpu_seconds": usage.ru_utime + usage.ru_stime,
        "peak_host_memory_bytes": int(
            usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        ),
    }, args.output_folder / args.participant / "worker.json")


def runVideo(video, folder, gpu, batchSize, threads, frames=2000):
    """Run one participant in a fresh interpreter and return elapsed metrics."""
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment["PYTHONUNBUFFERED"] = "1"
    environment.update({name: str(threads) for name in THREAD_VARIABLES})
    command = [
        sys.executable, str(Path(__file__).resolve()), "worker",
        "--video", str(video.videoPath),
        "--participant", video.participantId,
        "--output-folder", str(folder),
        "--batch-size", str(batchSize),
        "--frames", str(frames),
    ]
    started = time.perf_counter()
    with (folder / f"{video.participantId}.log").open("w") as log:
        subprocess.run(command, env=environment, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    metrics = json.loads(
        (folder / video.participantId / "worker.json").read_text()
    )
    metrics["wall_seconds"] = time.perf_counter() - started
    return metrics


def runPhase(videos, folder, workers, batchSize, threads, frames=2000):
    """Time the same video workload with bounded workers and unique GPUs.

    Save per-video metrics and one-second GPU utilization/memory samples.
    Worker failure propagates after already-running workers finish.
    """
    folder.mkdir()
    availableGpus = queue.Queue()
    for gpu in range(workers):
        availableGpus.put(gpu)

    def runAssignedVideo(video):
        """Borrow one GPU for the whole participant and return it afterward."""
        gpu = availableGpus.get()
        try:
            return runVideo(video, folder, gpu, batchSize, threads, frames)
        finally:
            availableGpus.put(gpu)

    with (folder / "gpu.csv").open("w") as gpuLog:
        monitor = subprocess.Popen([
            "nvidia-smi",
            "--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total",
            "--format=csv", "--loop=1",
        ], stdout=gpuLog, stderr=subprocess.STDOUT)
        started = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(runAssignedVideo, video) for video in videos]
                try:
                    metrics = [future.result() for future in as_completed(futures)]
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
            elapsed = time.perf_counter() - started
        finally:
            monitor.terminate()
            monitor.wait()
    result = {"workers": workers, "wall_seconds": elapsed,
              "videos": sorted(metrics, key=lambda item: item["participant"])}
    writeJsonAtomic(result, folder / "timing.json")
    print(f"{folder.name}: {elapsed:.2f} seconds", flush=True)
    return result


def compareBundles(sequential, parallel):
    """Validate complete bundles and report paired score and detection changes.

    Inputs are the two bundle directories. Stream their CSVs to avoid holding
    video tables in the controller. Raise for corrupt or mismatched inputs.
    """
    manifests = []
    qcs = []
    for folder in (sequential, parallel):
        manifest = json.loads((folder / "manifest.json").read_text())
        qc = json.loads((folder / "qc.json").read_text())
        for name, key in (("action_units.csv", "action_units_sha256"),
                          ("qc.json", "qc_sha256")):
            if sha256File(folder / name) != manifest[key]:
                raise ValueError(f"Invalid {name} hash: {folder}")
        config = manifest["extraction_config"]
        bounded = config["test_duration_frames"] is not None
        expectedScope = "not_computed_for_short_test" if bounded else "full_file"
        if (manifest["reused"] or config.get("test_start_frame", 0) != 0 or
                manifest["input_video_identity"]["sha256_scope"] != expectedScope or
                (bounded and config.get("test_frame_loading") != "video")):
            raise ValueError(f"Expected a fresh streaming extraction: {folder}")
        manifests.append(manifest)
        qcs.append(qc)
    for key in ("input_video_identity", "source_video_file", "source_video", "video",
                "extraction_config", "au_columns", "model_id", "pyfeat_version",
                "torch_version", "torchvision_version", "torchcodec_version"):
        if manifests[0][key] != manifests[1][key]:
            raise ValueError(f"Different {key}: {parallel}")
    columns = manifests[0]["au_columns"]
    count = compared = missingChanges = faceChanges = 0
    totalDifference = maximumDifference = 0.0
    detected = [0, 0]
    multiple = [0, 0]
    with ((sequential / "action_units.csv").open() as first,
          (parallel / "action_units.csv").open() as second):
        for left, right in zip_longest(csv.DictReader(first), csv.DictReader(second)):
            if left is None or right is None:
                raise ValueError("Different CSV row counts")
            if int(left["frame_index"]) != count or left["frame_index"] != right["frame_index"]:
                raise ValueError("Missing, duplicated, or misaligned source frames")
            for index, row in enumerate((left, right)):
                detected[index] += row["face_detected"] == "True"
                multiple[index] += int(row["face_count"]) > 1
            faceChanges += any(left[key] != right[key] for key in
                               ("face_detected", "face_count", "face_selection_status"))
            for column in columns:
                values = [float(row[column]) if row[column] else None
                          for row in (left, right)]
                if any(value is not None and
                       (not math.isfinite(value) or not 0 <= value <= 1)
                       for value in values):
                    raise ValueError(f"Invalid AU score at frame {count}")
                if None in values:
                    missingChanges += (values[0] is None) != (values[1] is None)
                else:
                    difference = abs(values[0] - values[1])
                    totalDifference += difference
                    maximumDifference = max(maximumDifference, difference)
                    compared += 1
            count += 1
    expectedFrames = manifests[0]["source_video"]["frame_count"]
    duration = manifests[0]["extraction_config"]["test_duration_frames"]
    if duration is not None:
        expectedFrames = min(expectedFrames, duration)
    if count != expectedFrames or count != manifests[0]["video"]["frame_count"]:
        raise ValueError("CSV does not cover the requested video frames")
    for index, qc in enumerate(qcs):
        if (qc["sampled_frame_count"] != count or
                qc["detected_frame_count"] != detected[index] or
                qc["missing_face_frame_count"] != count - detected[index] or
                qc["multiple_face_frame_count"] != multiple[index]):
            raise ValueError("QC counts do not match the CSV")
    return {
        "frames": count, "qc": qcs,
        "face_metadata_changed_frames": faceChanges,
        "missing_au_value_changes": missingChanges,
        "compared_au_values": compared,
        "mean_absolute_au_difference": totalDifference / compared if compared else None,
        "max_absolute_au_difference": maximumDifference if compared else None,
    }


def benchmark(args):
    """Select four sources, run both phases, validate outputs, and save results."""
    import torch

    if torch.cuda.device_count() < 4:
        raise RuntimeError("Four visible CUDA GPUs are required for this benchmark")
    cpuBudget = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
    if cpuBudget and args.threads * 4 > cpuBudget:
        raise ValueError("Worker thread limits exceed the allocated CPU count")
    discovered = discoverParticipantVideos(args.data_folder, recursive=True)
    byId = {video.participantId: video for video in discovered}
    ids = args.participants or list(byId)[:4]
    if len(set(ids)) != 4 or any(participant not in byId for participant in ids):
        raise ValueError("Select four distinct participants present in the data root")
    videos = [byId[participant] for participant in ids]
    folder = args.output_folder.resolve()
    folder.mkdir()  # Existing outputs must never turn a timed run into a reuse.
    plan = {
        "started_at": utcNow(), "hostname": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "extractor_release": getExtractorProvenance(),
        "participants": ids, "sources": [str(video.videoPath) for video in videos],
        "outputs": ["v1", "v2"], "batch_size": args.batch_size,
        "frames_per_video": args.frames or None,
        "frame_loading": "video",
        "cpu_threads_per_worker": args.threads,
        "phase_order": (["parallel", "sequential"] if args.parallel_first
                        else ["sequential", "parallel"]),
        "gpus": [str(torch.cuda.get_device_properties(i)) for i in range(4)],
    }
    writeJsonAtomic(plan, folder / "plan.json")
    print(json.dumps(plan, indent=2), flush=True)
    phases = {}
    for phase in plan["phase_order"]:
        phases[phase] = runPhase(videos, folder / phase, 1 if phase == "sequential" else 4,
                                 args.batch_size, args.threads, args.frames)
    sequential, parallel = phases["sequential"], phases["parallel"]
    comparisons = {}
    for participant in ids:
        for detector in ("v1", "v2"):
            relative = Path(participant) / f"py-feat-{detector}"
            comparisons[f"{participant}/{detector}"] = compareBundles(
                folder / "sequential" / relative, folder / "parallel" / relative,
            )
    speedup = sequential["wall_seconds"] / parallel["wall_seconds"]
    frames = sum(comparisons[f"{participant}/v1"]["frames"] for participant in ids)
    summary = {
        "completed_at": utcNow(), "sequential": sequential, "parallel": parallel,
        "throughput_speedup": speedup, "four_gpu_scaling_efficiency": speedup / 4,
        "source_frames": frames,
        "source_frames_per_second_both_detectors": {
            "sequential": frames / sequential["wall_seconds"],
            "parallel": frames / parallel["wall_seconds"],
        },
        "comparisons": comparisons,
    }
    writeJsonAtomic(summary, folder / "summary.json")
    print(f"Four-GPU throughput speedup: {speedup:.2f}x; "
          f"scaling efficiency: {100 * speedup / 4:.1f}%", flush=True)


def main(arguments=None):
    """Parse benchmark/worker arguments and execute the selected operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    controller = modes.add_parser("run", help="Benchmark the same four video segments")
    controller.add_argument("--data-folder", type=Path, required=True)
    controller.add_argument("--participants", nargs=4,
                            help="Four IDs; default: the first four discovered IDs")
    controller.add_argument("--threads", type=int, default=8)
    controller.add_argument("--parallel-first", action="store_true",
                            help="Reverse phase order to check cache/order effects")
    worker = modes.add_parser("worker", help="Internal: extract one assigned video")
    worker.add_argument("--video", type=Path, required=True)
    worker.add_argument("--participant", required=True)
    for mode in (controller, worker):
        mode.add_argument("--output-folder", type=Path, required=True)
        mode.add_argument("--batch-size", type=int, default=16)
        mode.add_argument("--frames", type=int, default=2000,
                          help="First source frames per video (default: 2000; 0: full video)")
    args = parser.parse_args(arguments)
    if args.batch_size < 1 or args.frames < 0 or (args.mode == "run" and args.threads < 1):
        parser.error("batch size/threads must be positive; frames must be nonnegative")
    if args.mode == "worker":
        extractVideo(args)
    else:
        benchmark(args)


if __name__ == "__main__":
    main()
