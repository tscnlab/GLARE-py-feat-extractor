"""Run full participant videos on one GPU per worker, partitioned across nodes."""

import argparse
import os
from pathlib import Path

from facsPipeline.batch import discoverParticipantVideos
from facsPipeline.bundle import utcNow, writeJsonAtomic
from facsPipeline.parallel import extractVideo, runPhase
from facsPipeline.provenance import getExtractorProvenance, requireReleasedCheckout


def partitionVideos(videos, nodeIndex=0, nodeCount=1):
    """Return this node's deterministic, disjoint share, largest files first.

    File size is a cheap approximation of work for these similarly encoded
    videos. Striding spreads the largest inputs across nodes; the per-node
    worker queue assigns the next video to whichever GPU becomes free.
    """
    if nodeCount < 1 or not 0 <= nodeIndex < nodeCount:
        raise ValueError("Require 0 <= node index < node count")
    ordered = sorted(videos, key=lambda video: (-video.videoPath.stat().st_size,
                                               video.participantId))
    return ordered[nodeIndex::nodeCount]


def production(args):
    """Validate the source/allocation, queue complete videos, and save a run plan."""
    import torch

    provenance = getExtractorProvenance()
    if provenance["working_tree_dirty"] is not False:
        raise RuntimeError("Commit the intended code before a production run")
    if args.require_release:
        requireReleasedCheckout(provenance)
    if torch.cuda.device_count() < args.workers:
        raise RuntimeError("Fewer visible CUDA GPUs than requested workers")
    budget = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
    if budget and args.workers * args.threads > budget:
        raise ValueError("Worker thread limits exceed this node's CPU allocation")
    videos = discoverParticipantVideos(args.data_folder, recursive=True)
    if args.expected_participants is not None and len(videos) != args.expected_participants:
        raise ValueError(f"Expected {args.expected_participants} participants; found {len(videos)}")
    assigned = partitionVideos(videos, args.node_index, args.node_count)
    if not args.resume and any((args.output_folder / video.participantId).exists()
                               for video in assigned):
        raise FileExistsError("Participant outputs already exist; use --resume to verify/reuse them")
    runId = os.environ.get("SLURM_JOB_ID") or utcNow().replace(":", "-")
    metadata = args.output_folder / "run_metadata" / runId / f"node-{args.node_index}"
    metadata.parent.mkdir(parents=True, exist_ok=True)
    plan = {
        "started_at": utcNow(), "hostname": os.uname().nodename,
        "extractor_release": provenance, "node_index": args.node_index,
        "node_count": args.node_count, "workers": args.workers,
        "cpu_threads_per_worker": args.threads, "batch_size": args.batch_size,
        "outputs": ["v1", "v2"], "frames_per_video": None,
        "all_participants": [video.participantId for video in videos],
        "assigned_participants": [video.participantId for video in assigned],
        "source_files": [str(video.videoPath) for video in assigned], "resume": args.resume,
    }
    # runPhase owns creation of the metadata directory; save the plan beside
    # it first so it remains available even if a worker fails.
    planPath = metadata.parent / f"node-{args.node_index}-plan.json"
    if planPath.exists():
        raise FileExistsError(f"Run metadata already exists: {planPath}")
    writeJsonAtomic(plan, planPath)
    print(f"Node {args.node_index + 1}/{args.node_count}: {len(assigned)} videos, "
          f"{args.workers} GPU workers, both v1/v2", flush=True)
    if assigned:
        runPhase(assigned, args.output_folder, args.workers, args.batch_size, args.threads,
                 frames=0, metadataFolder=metadata, resume=args.resume,
                 requireRelease=args.require_release,
                 expectedSource=provenance["source_fingerprint"])


def main(arguments=None):
    """Parse production/worker settings and execute the requested operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    controller = modes.add_parser("run", help="Process every participant once")
    controller.add_argument("--data-folder", type=Path, required=True)
    controller.add_argument("--workers", type=int, default=4)
    controller.add_argument("--threads", type=int, default=8)
    controller.add_argument("--node-index", type=int, default=0)
    controller.add_argument("--node-count", type=int, default=1)
    controller.add_argument("--expected-participants", type=int)
    worker = modes.add_parser("worker", help="Internal: process one assigned participant")
    worker.add_argument("--video", type=Path, required=True)
    worker.add_argument("--participant", required=True)
    worker.add_argument("--frames", type=int, default=0)
    worker.add_argument("--expected-source")
    for mode in (controller, worker):
        mode.add_argument("--output-folder", type=Path, required=True)
        mode.add_argument("--batch-size", type=int, default=16)
        mode.add_argument("--resume", action="store_true")
        mode.add_argument("--require-release", action="store_true")
    args = parser.parse_args(arguments)
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.mode == "run":
        if args.workers < 1 or args.threads < 1:
            parser.error("worker and thread counts must be positive")
        production(args)
    else:
        if args.frames < 0:
            parser.error("frames must be nonnegative")
        extractVideo(args)


if __name__ == "__main__":
    main()
