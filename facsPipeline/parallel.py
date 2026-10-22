"""GPU-isolated participant workers shared by production and benchmarks."""

from concurrent.futures import as_completed, ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import queue
import resource
import subprocess
import sys
import time

from facsPipeline.bundle import sha256File, writeJsonAtomic
from facsPipeline.provenance import getExtractorProvenance, requireReleasedCheckout

THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
)


def extractVideo(args):
    """Extract both detector bundles in this isolated GPU worker.

    ``args`` supplies the source, participant, batch size, and output root.
    Write standard bundles plus worker timing and peak host-memory metrics.
    """
    from facsPipeline.extraction import extractBundle
    import torch

    provenance = getExtractorProvenance()
    expected = getattr(args, "expected_source", None)
    if expected and provenance["source_fingerprint"] != expected:
        raise RuntimeError("The checkout changed during the run; restore its planned commit")
    if getattr(args, "require_release", False):
        requireReleasedCheckout(provenance)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU extraction requires CUDA; CPU fallback is disabled")
    # CUDA_VISIBLE_DEVICES maps the worker's assigned physical GPU to cuda:0.
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()
    gpu = torch.cuda.get_device_properties(0)
    print(f"Participant {args.participant}: GPU {gpu.uuid}, "
          f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}", flush=True)
    # Bounded tests identify the source by size/mtime, matching existing short
    # tests. Avoid reading the entire source just to benchmark its first frames.
    sourceHash = sha256File(args.video) if args.frames == 0 else None
    durations = {}
    reused = {}
    for detector in ("v1", "v2"):
        started = time.perf_counter()
        bundleFolder = args.output_folder / args.participant / f"py-feat-{detector}"
        manifest = extractBundle(
            args.video,
            bundleFolder,
            detectorName=detector,
            device="cuda",
            batchSize=args.batch_size,
            inputVideoSha256=sourceHash,
            extractorProvenance=provenance,
            testDurationFrames=args.frames or None,
            streamTest=args.frames > 0,
            # A manifest is the completion marker. Resume may regenerate an
            # interrupted write, but never overwrite a completed/conflicting bundle.
            overwrite=(getattr(args, "resume", False) and
                       not (bundleFolder / "manifest.json").exists()),
        )
        durations[detector] = time.perf_counter() - started
        reused[detector] = bool(manifest.get("reused", False))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    writeJsonAtomic({
        "participant": args.participant,
        "gpu": gpu.name,
        "gpu_uuid": str(gpu.uuid),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "detector_seconds": durations,
        "reused": reused,
        "cpu_seconds": usage.ru_utime + usage.ru_stime,
        "peak_host_memory_bytes": int(
            usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        ),
    }, args.output_folder / args.participant / "worker.json")


def runVideo(video, folder, gpu, batchSize, threads, frames=2000,
             metadataFolder=None, resume=False, requireRelease=False, expectedSource=None):
    """Run one participant in a fresh interpreter and return elapsed metrics."""
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment["PYTHONUNBUFFERED"] = "1"
    environment.update({name: str(threads) for name in THREAD_VARIABLES})
    command = [
        sys.executable, str(Path(__file__).resolve().parents[1] / "extract_parallel.py"), "worker",
        "--video", str(video.videoPath),
        "--participant", video.participantId,
        "--output-folder", str(folder),
        "--batch-size", str(batchSize),
        "--frames", str(frames),
    ]
    if resume:
        command.append("--resume")
    if requireRelease:
        command.append("--require-release")
    if expectedSource:
        command.extend(["--expected-source", expectedSource])
    started = time.perf_counter()
    logFolder = metadataFolder or folder
    # Lock files stay in place so all jobs/nodes lock the same inode. The lock
    # is inherited by the worker, so a controller crash cannot unlock an output
    # that its still-running child is writing. Both processes must close it.
    lockFolder = folder / "run_metadata" / "locks"
    lockFolder.mkdir(parents=True, exist_ok=True)
    with (lockFolder / f"{video.participantId}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (logFolder / f"{video.participantId}.log").open("w") as log:
            subprocess.run(command, env=environment, stdout=log,
                           stderr=subprocess.STDOUT, check=True,
                           pass_fds=(lock.fileno(),))
    metrics = json.loads(
        (folder / video.participantId / "worker.json").read_text()
    )
    metrics["wall_seconds"] = time.perf_counter() - started
    return metrics


def runPhase(videos, folder, workers, batchSize, threads, frames=2000,
             metadataFolder=None, resume=False, requireRelease=False, expectedSource=None):
    """Time the same video workload with bounded workers and unique GPUs.

    Save per-video metrics and one-second GPU utilization/memory samples.
    Worker failure propagates after already-running workers finish.
    """
    if metadataFolder is None:
        folder.mkdir()
        metadataFolder = folder
    else:
        folder.mkdir(parents=True, exist_ok=True)
        metadataFolder.mkdir(parents=True)
    availableGpus = queue.Queue()
    for gpu in range(workers):
        availableGpus.put(gpu)

    def runAssignedVideo(video):
        """Borrow one GPU for the whole participant and return it afterward."""
        gpu = availableGpus.get()
        try:
            return runVideo(video, folder, gpu, batchSize, threads, frames,
                            metadataFolder=metadataFolder, resume=resume,
                            requireRelease=requireRelease, expectedSource=expectedSource)
        finally:
            availableGpus.put(gpu)

    with (metadataFolder / "gpu.csv").open("w") as gpuLog:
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
    writeJsonAtomic(result, metadataFolder / "timing.json")
    print(f"{folder.name}: {elapsed:.2f} seconds", flush=True)
    return result
