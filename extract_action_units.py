"""Run versioned Py-Feat Action Unit extraction from Python."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from facsPipeline.batch import extractDataFolder


def _requireFfmpeg():
    """Raise an actionable error when AU extraction cannot find FFmpeg."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg was not found on PATH. Install FFmpeg, open a new shell, "
            "and confirm that `ffmpeg -version` works before extracting video."
        )


def _homebrewFfmpegLibraryFolder():
    """Return an installed Homebrew FFmpeg library directory, if available."""
    candidates = []
    ffmpegExecutable = shutil.which("ffmpeg")
    if ffmpegExecutable:
        candidates.append(Path(ffmpegExecutable).resolve().parent.parent / "lib")
    candidates.extend(
        [
            Path("/opt/homebrew/opt/ffmpeg/lib"),
            Path("/usr/local/opt/ffmpeg/lib"),
        ]
    )
    return next((path for path in candidates if path.is_dir()), None)


def _configureMacosFfmpegLibraries():
    """Re-execute on macOS with Homebrew FFmpeg libraries visible.

    Returns ``True`` only when a replacement process is requested; otherwise
    returns ``False`` without modifying the current process.
    """
    marker = "_PY_FEAT_EXTRACTOR_FFMPEG_CONFIGURED"
    if sys.platform != "darwin" or os.environ.get(marker) == "1":
        return False

    libraryFolder = _homebrewFfmpegLibraryFolder()
    if libraryFolder is None:
        return False

    environment = os.environ.copy()
    fallbackPaths = environment.get("DYLD_FALLBACK_LIBRARY_PATH", "").split(
        os.pathsep
    )
    libraryPath = str(libraryFolder)
    environment["DYLD_FALLBACK_LIBRARY_PATH"] = os.pathsep.join(
        [libraryPath, *(path for path in fallbackPaths if path and path != libraryPath)]
    )
    environment[marker] = "1"
    os.execve(sys.executable, [sys.executable, *sys.argv], environment)
    return True


def buildParser():
    """Build and return the argument parser for the extraction script."""
    parser = argparse.ArgumentParser(
        description=(
            "Extract facial Action Units from "
            "one or more participant videos."
        )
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
        help=(
            "Search below the data folder and treat each first-level folder "
            "as a participant."
        ),
    )
    parser.add_argument(
        "--outputs",
        nargs="+",
        choices=("v1", "v2"),
        default=("v1", "v2"),
        help=(
            "AU outputs to create (default: v1 v2). Select Py-Feat v1, "
            "Py-Feat v2, or both."
        ),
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
        "--test-duration-frames",
        type=int,
        help="Frames to analyze from the test start; default: all remaining frames.",
    )
    parser.add_argument(
        "--test-start-frame",
        type=int,
        default=0,
        help="Zero-based source frame where a short test starts (default: 0).",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--require-release",
        action="store_true",
        help=(
            "Refuse to run unless the checkout is clean and HEAD has the tag "
            "matching the extractor version. Recommended for final exports."
        ),
    )
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main(arguments=None):
    """Parse optional arguments, run extraction, print JSON, and return results."""
    args = buildParser().parse_args(arguments)
    _requireFfmpeg()
    results = extractDataFolder(
        dataFolder=args.data_folder,
        outputFolder=args.output_folder,
        recursive=args.recursive,
        device=args.device,
        frameStep=args.frame_step,
        batchSize=args.batch_size,
        faceDetectionThreshold=args.face_detection_threshold,
        progress=not args.no_progress,
        overwrite=args.overwrite,
        testDurationFrames=args.test_duration_frames,
        testStartFrame=args.test_start_frame,
        requireRelease=args.require_release,
        outputs=args.outputs,
    )
    print(json.dumps({"exports": results}, indent=2))
    return results


if __name__ == "__main__":
    _configureMacosFfmpegLibraries()
    main()
