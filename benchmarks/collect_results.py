"""Audit copied cluster results and archive compact tables for the Rmd report."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean


def writeTable(path, rows):
    """Write dictionaries with a shared header to a reproducible CSV table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect(exports, output):
    """Verify known jobs and archive timings, AU comparisons, resources, and hashes."""
    consumed = set()
    timings, failures, differences, resources = [], [], [], []
    bundles = {}

    def readJson(path):
        """Read one report input and register it for the provenance inventory."""
        consumed.add(path)
        return json.loads(path.read_text())

    def readBundle(folder):
        """Validate hashes and return the manifest and AU rows for one bundle."""
        manifest = readJson(folder / "manifest.json")
        for name, key in (("action_units.csv", "action_units_sha256"), ("qc.json", "qc_sha256")):
            path = folder / name
            consumed.add(path)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[key], str(path)
        with (folder / "action_units.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        return manifest, rows

    for job in (1141748, 1141750, 1141752, 1141753, 1141754, 1141755, 1141764, 1141765):
        logPath = exports / f"slurm-{job}.out"
        consumed.add(logPath)
        log = logPath.read_text()
        blocks = log.split("Image: ")[1:] if "Image: " in log else [log]
        for block in blocks:
            duration = re.search(r"real\s+(\d+)m([\d.]+)s", block)
            match = re.search(r"Output: (.+)", block)
            trial = Path(match.group(1)).name if match else f"test-300-{job}"
            folder = exports / trial / "300"
            if not duration or not (folder / "py-feat-v1/manifest.json").exists():
                messages = [line for line in block.splitlines()
                            if re.search(r"Error:|ERROR|FATAL|too old|Unable to find", line)]
                failures.append({"job": job, "trial": trial, "reason": " | ".join(messages[-3:])})
                continue
            first = None
            for detector in ("v1", "v2"):
                manifest, rows = readBundle(folder / f"py-feat-{detector}")
                bundles[trial, detector] = manifest, rows
                first = first or manifest
            config = first["extraction_config"]
            timings.append({
                "job": job, "trial": trial, "device": config["device"],
                "batch_size": config["batch_size"], "frames_per_video": len(rows),
                "participants": 1, "workers": 1, "threads_per_worker": 10,
                "seconds": int(duration.group(1)) * 60 + float(duration.group(2)),
                "torch": first["torch_version"], "pyfeat": first["pyfeat_version"],
                "git_commit": first["extractor_release"]["git_commit"],
                "uv_lock_sha256": first["extractor_release"]["uv_lock_sha256"],
            })

    def compare(label, left, right, detector):
        """Compute paired score differences without imposing a scientific tolerance."""
        a, x = bundles[left, detector]
        b, y = bundles[right, detector]
        assert len(x) == len(y)
        assert [row["frame_index"] for row in x] == [row["frame_index"] for row in y]
        deltas = sorted(abs(float(u[col]) - float(v[col])) for u, v in zip(x, y)
                        for col in a["au_columns"] if u[col] and v[col])
        differences.append({
            "comparison": label, "detector": detector, "left": left, "right": right,
            "scores": len(deltas), "mean_absolute": mean(deltas),
            "p99_absolute": deltas[math.ceil(.99 * len(deltas)) - 1],
            "max_absolute": max(deltas), "changed_scores": sum(value != 0 for value in deltas),
            "above_0_1": sum(value > .1 for value in deltas),
            "zero_one_flips": sum(value == 1 for value in deltas),
        })

    for detector in ("v1", "v2"):
        compare("CPU versus CUDA", "test-300-1141754", "test-300-1141755", detector)
        for size in (16, 32):
            compare(f"Batch 8 versus {size}", "benchmark-300-1141764-b8",
                    f"benchmark-300-1141764-b{size}", detector)
        for size in (8, 16):
            compare(f"Repeat at batch {size}", f"repeat-300-1141765-r1-b{size}",
                    f"repeat-300-1141765-r2-b{size}", detector)
        compare("Repeated batch 8 versus 16", "repeat-300-1141765-r1-b8",
                "repeat-300-1141765-r1-b16", detector)

    root = exports / "scaling-1141805/results"
    consumed.add(exports / "slurm-1141805.out")
    summary = readJson(root / "summary.json")
    plan = readJson(root / "plan.json")
    sourceCounts = []
    for phase in ("sequential", "parallel"):
        consumed.add(root / phase / "timing.json")
        timings.append({
            "job": 1141805, "trial": phase, "device": "cuda", "batch_size": 16,
            "frames_per_video": 2000, "participants": 4,
            "workers": summary[phase]["workers"], "threads_per_worker": 8,
            "seconds": summary[phase]["wall_seconds"], "torch": "2.11.0+cu128",
            "pyfeat": "2.0.3", "git_commit": plan["extractor_release"]["git_commit"],
            "uv_lock_sha256": plan["extractor_release"]["uv_lock_sha256"],
        })
        for participant in plan["participants"]:
            for detector in ("v1", "v2"):
                folder = root / phase / participant / f"py-feat-{detector}"
                bundles[f"{phase}/{participant}", detector] = readBundle(folder)
            if phase == "parallel":
                manifest, _ = bundles[f"{phase}/{participant}", "v1"]
                sourceCounts.append({"participant": participant,
                                     "source_frames": manifest["source_video"]["frame_count"]})
        consumed.add(root / phase / "gpu.csv")
        samples = {}
        with (root / phase / "gpu.csv").open() as handle:
            for row in csv.DictReader(handle):
                row = {key.strip(): value.strip() for key, value in row.items()}
                try:
                    gpu = int(row["index"])
                    util = float(row["utilization.gpu [%]"].split()[0])
                    memory = float(row["memory.used [MiB]"].split()[0])
                except ValueError:
                    continue
                samples.setdefault(gpu, []).append((util, memory))
        for worker in summary[phase]["videos"]:
            gpu = int(worker["cuda_visible_devices"])
            values = samples[gpu]
            resources.append({
                "phase": phase, "participant": worker["participant"], "gpu": gpu,
                "mean_gpu_utilization_percent": mean(value[0] for value in values),
                "peak_gpu_memory_MiB": max(value[1] for value in values),
                "peak_host_memory_GiB": worker["peak_host_memory_bytes"] / 2**30,
                "average_cpu_cores": worker["cpu_seconds"] / worker["wall_seconds"],
                "v1_seconds": worker["detector_seconds"]["v1"],
                "v2_seconds": worker["detector_seconds"]["v2"],
            })
    for participant in plan["participants"]:
        for detector in ("v1", "v2"):
            compare(f"One versus four GPUs: {participant}", f"sequential/{participant}",
                    f"parallel/{participant}", detector)
    for name, rows in (("timings", timings), ("failures", failures),
                       ("score_differences", differences), ("resources", resources),
                       ("source_counts", sourceCounts)):
        writeTable(output / f"{name}.csv", rows)
    writeTable(output / "provenance.csv", [
        {"file": str(path.relative_to(exports)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in sorted(consumed)
    ])
    print(f"Archived {len(timings)} timings, {len(differences)} comparisons, "
          f"and {len(consumed)} source-file hashes in {output}")


def main():
    """Parse explicit input/output roots and collect the historical benchmark set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports-root", type=Path, default=Path("exports"))
    parser.add_argument("--output-folder", type=Path, default=Path("docs/benchmark-data"))
    args = parser.parse_args()
    collect(args.exports_root, args.output_folder)


if __name__ == "__main__":
    main()
