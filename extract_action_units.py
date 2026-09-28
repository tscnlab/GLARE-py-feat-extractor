import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from facsPipeline.batch import extractDataFolder


def buildParser():
    parser = argparse.ArgumentParser(
        description="Extract facial Action Units from one or more participant videos."
    )
    parser.add_argument(
        "--data-folder",
        required=True,
        type=Path,
        help="One participant folder, or the root containing participant folders.",
    )
    parser.add_argument(
        "--output-folder",
        required=True,
        type=Path,
        help="Root folder where participant exports will be written.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search below the data folder and treat each first-level folder as a participant.",
    )
    parser.add_argument(
        "--detectors",
        nargs="+",
        choices=("v1", "v2"),
        default=("v1", "v2"),
        help="Py-Feat detector versions to run (default: v1 v2).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--face-detection-threshold", type=float, default=0.95)
    parser.add_argument(
        "--test-duration-seconds",
        type=float,
        help="Only analyze this many seconds from the start of each video.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main(arguments=None):
    args = buildParser().parse_args(arguments)
    results = extractDataFolder(
        dataFolder=args.data_folder,
        outputFolder=args.output_folder,
        recursive=args.recursive,
        detectors=args.detectors,
        device=args.device,
        frameStep=args.frame_step,
        batchSize=args.batch_size,
        faceDetectionThreshold=args.face_detection_threshold,
        progress=not args.no_progress,
        overwrite=args.overwrite,
        testDurationSeconds=args.test_duration_seconds,
    )
    print(json.dumps({"exports": results}, indent=2))
    return results


if __name__ == "__main__":
    main()
