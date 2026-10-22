"""Measure export normalization against its frozen baseline using seeded inputs."""

import argparse
import csv
import platform
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from benchmarks.reference_normalization import normalizePredictions as reference
from facsPipeline.bundle import normalizePredictions
from facsPipeline.constants import auColumns


def main(arguments=None):
    """Time both algorithms, verify identical CSV bytes, and save raw repeats."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", nargs="+", type=int, default=[2000, 20000, 85000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--output", type=Path, default=Path("docs/benchmark-data/normalization.csv"))
    args = parser.parse_args(arguments)
    if args.repeats < 1 or any(count < 1 for count in args.frames):
        parser.error("frame counts and repeats must be positive")
    records = []
    for count in args.frames:
        rng = np.random.default_rng(args.seed)
        predictions = pd.DataFrame(rng.random((count, len(auColumns))), columns=auColumns)
        predictions["frame"] = np.arange(count)
        predictions["FaceScore"] = rng.choice([0.0, 0.95, 0.99], size=count, p=[.01, .09, .9])
        # Represent extra upstream outputs without making them export inputs.
        unused = pd.DataFrame(np.zeros((count, 128)), columns=[f"unused_{i}" for i in range(128)])
        predictions = pd.concat([predictions, unused], axis=1)
        for repeat in range(args.repeats):
            outputs = {}
            order = [("reference", reference), ("optimized", normalizePredictions)]
            if repeat % 2:
                order.reverse()
            for name, function in order:
                started = time.perf_counter()
                result = function(predictions, count, 1)
                elapsed = time.perf_counter() - started
                outputs[name] = result.to_csv(index=False)
                records.append({"frames": count, "repeat": repeat + 1, "algorithm": name,
                                "seconds": elapsed, "seed": args.seed,
                                "unused_columns": 128, "machine": platform.machine(),
                                "python": platform.python_version(), "pandas": pd.__version__})
                print(f"{count} frames, repeat {repeat + 1}, {name}: {elapsed:.3f}s", flush=True)
            if outputs["reference"] != outputs["optimized"]:
                raise AssertionError("Normalization changed exported CSV bytes")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
