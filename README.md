# GLARE-py-feat-extractor

Extract facial Action Unit scores from participant videos.
[Py-Feat](https://py-feat.org/) v1 and v2 each produce a versioned AU bundle.
Every bundle includes quality control and provenance suitable
for reproducible research workflows.

Burned-in clock extraction is handled separately by
`GLARE-video-timestamp-extractor`; this repository no longer runs timestamp
OCR. AU frame indices remain available for joining the two exports downstream.

## Requirements

- macOS, Linux, or Windows
- [uv](https://docs.astral.sh/uv/) 0.12.20 through 0.12.x
- FFmpeg, including shared libraries, available to the system for AU extraction
- Internet access during installation and model download (or image build)

The project supports Python 3.11 through 3.13. The included `.python-version`
selects Python 3.13 by default; uv can download it when needed.

Install FFmpeg with the normal package manager for your platform, for example:

| Platform | Typical installation |
| --- | --- |
| macOS with Homebrew | `brew install ffmpeg` |
| Ubuntu/Debian | `sudo apt-get install ffmpeg` |
| Windows | Install a shared FFmpeg build and add its `bin` folder to `PATH` |

Open a new terminal and verify both tools:

```bash
uv --version
ffmpeg -version
```

Create the exact environment recorded in `uv.lock`:

```bash
uv sync --locked
```

PyTorch, Py-Feat, and their models make this a large environment. The first
run of each model can download weights. On macOS, the runner automatically
makes Homebrew's FFmpeg libraries visible to TorchCodec when necessary.

### Cluster image

`Apptainer.def` installs the locked dependencies, FFmpeg, and models. It copies
only `pyproject.toml`, `uv.lock`, and the standalone `install_models.py`.
Build on Linux from the repository root:

```bash
apptainer build --fakeroot pyfeat.sif Apptainer.def
```

Linux uses PyTorch 2.11.0, torchvision 0.26.0, and TorchCodec 0.11.1 from the
official CUDA 12.8 wheel index, matching Nyx's 570-series NVIDIA driver.
The build checks the selected CUDA version without needing a GPU. Other
platforms use PyPI wheels for the same pinned package versions.
TorchCodec's CUDA build also requires NVIDIA NPP. The locked CUDA toolkit
`npp` extra supplies it, and the definition registers its library directory
with `ldconfig` so it is available during building and extraction. The build
checks that TorchCodec imports before downloading models.

Rebuild after pulling this dependency change; updating the checkout alone
does not replace packages inside an existing SIF. Keep the old image while
testing the new one:

```bash
apptainer build --fakeroot GLARE-py-feat-extractor-cu128.sif Apptainer.def
```

Repeat the short CPU and GPU tests with this new image before benchmarking.
The earlier CPU test used PyTorch 2.13.0, so its timings and scores are a
separate software baseline. The Py-Feat version, model selection, and extraction
settings are unchanged.

Run the current checkout using the image's Python environment. Bind your input
and output directories as needed:

```bash
apptainer exec --cleanenv --bind "$PWD:/src:ro" pyfeat.sif \
    /app/.venv/bin/python /src/extract_action_units.py \
    --data-folder /data/300 --output-folder /exports
```

Code changes only require updating the checkout. Rebuild for dependency or
model changes. The installer loads both detectors and v1's lazy pose model on
CPU during building; no GPU or input video is needed. Py-Feat stores models
inside the installed `feat/resources` directory. `HF_HUB_OFFLINE=1` uses those
cached files at runtime. Add `--nv` to Apptainer for CUDA jobs.

### First cluster test (Nyx)

From the repository root, submit a short CPU run of v1 and v2 on participant
300. Set the face-video root and image path for your cluster:

```bash
DATA_ROOT=/path/to/face-video-root \
CONTAINER_IMAGE=GLARE-py-feat-extractor.sif sbatch run.sh
```

`run.sh` requests one task, 10 CPUs, and one hour on `compute`. It processes
the first 60 frames with batch size 8, using the current checkout and the
image's dependencies and models. It limits native thread pools to the CPU
request without assuming Nyx enforces CPU binding. Each job writes a fresh
`exports/test-300-<job-id>/300/` folder and logs to `slurm-<job-id>.out`.
`CONTAINER_IMAGE` must name an existing readable SIF on the compute node; use
its full path if it is outside the submission directory. The script checks
this before creating outputs or running GPU diagnostics. The SIF's filename
is whichever name was supplied to `apptainer build`.

A successful test creates `py-feat-v1/` and `py-feat-v2/`, each containing
`action_units.csv`, `qc.json`, and `manifest.json`. Check 60 sampled frames
in each QC file (if the input has at least 60 frames) and inspect face
detection counts. A segment without a visible face can legitimately have
missing detections. Share the Slurm log and both QC files before choosing
benchmark settings; this smoke test is not a throughput benchmark.

After the CPU test, check GPU compatibility using the same image and frame
window. Nyx's reported `gpu` partition has no configured GPU GRES, so request
an exclusive node there for this first test rather than specifying `--gres`:

```bash
DATA_ROOT=/path/to/face-video-root DEVICE=cuda \
CONTAINER_IMAGE=GLARE-py-feat-extractor.sif \
sbatch --partition=gpu --exclusive run.sh
```

CUDA mode adds Apptainer's `--nv`, logs `nvidia-smi`, and tests a CUDA kernel
inside the image before extraction. An unsupported GPU/driver fails the job;
the extractor does not fall back to CPU. This reserves a whole GPU node for
the short compatibility test, not a measured production allocation. Return
the Slurm log and both output bundles for checking before benchmarking.

### Initial GPU batch-size comparison

After both smoke tests pass, compare batch sizes on a longer, identical frame
window. `BATCH_SIZE`, `TEST_START_FRAME`, and `TEST_DURATION_FRAMES` override the
job's defaults of 8, 0, and 60. For an initial screen, submit one allocation
that runs three 600-frame tests sequentially on GPU 0. Keep the 10-CPU request
and both detectors unchanged:

```bash
DATA_ROOT=/path/to/face-video-root \
sbatch <<'JOB'
#!/bin/bash
#SBATCH --job-name=GLARE-pyfeat-benchmark
#SBATCH --partition=gpu
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
export DEVICE=cuda
export CONTAINER_IMAGE="${PWD}/GLARE-py-feat-extractor.sif"
export TEST_START_FRAME=0
export TEST_DURATION_FRAMES=600
export APPTAINERENV_CUDA_VISIBLE_DEVICES=0
for batch_size in 8 16 32; do
    BATCH_SIZE="$batch_size" \
    OUTPUT_FOLDER="${PWD}/exports/benchmark-300-${SLURM_JOB_ID}-b${batch_size}" \
    bash run.sh
done
JOB
```

`OUTPUT_FOLDER` gives each trial a fresh output folder. All trials share one
Slurm log, with a separate extraction time for each batch size. The node remains
exclusively allocated, and only GPU 0 is used. Return the log and all output
bundles to compare timing, detection counts, and AU scores. This is a first
screen; repeat promising settings and check other
video segments before choosing a production configuration. A larger batch may
exceed GPU memory; retain that failure log rather than rebuilding the image.

### Streaming concurrency benchmark

`run_benchmark.sh` compares the **first 2,000 frames of the same four videos**,
first sequentially on one GPU, then concurrently on four GPUs. Both phases export
**v1 and v2**, with batch size 16, every frame, and eight native CPU threads
per worker. The job reserves one exclusive GPU node with 32 CPUs for up to
two hours. Frames are decoded incrementally through Py-Feat's native video
dataset as each batch requests them; the segment is not preloaded into a tensor.
The current image works without rebuilding.

```bash
DATA_ROOT=/path/to/face-video-root sbatch run_benchmark.sh
```

By default, the first four discovered participant IDs are used. To select four
representative participants, append `--participants ID1 ID2 ID3 ID4`. The
original videos are read directly. The launcher starts each participant in a
fresh process and assigns it one GPU; no two concurrent workers share a GPU.
Each participant runs v1 then v2. This measures participant-level parallelism;
keeping models loaded between participants is a possible later optimization.
Append `--frames 4000` for a longer sample. Shorter videos stop at their end.
Manifests record the requested test duration, actual analyzed frame count, and
`test_frame_loading: video`. Source identity uses size/mtime, without hashing
the entire source video, as in other short tests. For a later whole-video check,
use `sbatch --time=24:00:00 run_benchmark.sh --frames 0`; this also enables full
source hashing. A bounded benchmark does not assess whole-video memory growth.

Copy back `slurm-<job-id>.out` and the entire `exports/scaling-<job-id>/` folder.
Inside `results/`, `plan.json` records settings, sources, GPUs, and code identity;
`sequential/` and `parallel/` hold standard participant bundles, worker logs,
per-detector timings, peak worker host memory, and one-second GPU samples.
`summary.json` validates bundle hashes and requested-frame coverage, compares AU
scores and detections, and reports total throughput speedup and speedup divided
by four (GPU scaling efficiency). A worker failure fails the job; its log is
retained. Existing benchmark roots are rejected so outputs cannot be reused
instead of performing timed inference.

Compare **total phase times for the same four videos**, rather than one video's
latency, to judge throughput. Check GPU utilization/memory, worker memory,
complete outputs, and score differences before scaling to 24 videos. The later
phase can benefit from filesystem caches: append `--parallel-first` on a repeat
to reverse the order if the result is close or inconsistent. Eight thread-pool
threads per worker is a limit, not CPU affinity; Nyx does not enforce binding.

## Input layout

Each participant must have exactly one supported video. Extensions are
`.avi`, `.m4v`, `.mkv`, `.mov`, `.mp4`, `.mpeg`, `.mpg`, `.webm`, and `.wmv`
(case-insensitive). Hidden files and hidden directories are ignored, including
macOS `._` metadata sidecars.

One participant:

```text
data/
  300/
    recording.avi
```

```bash
uv run --locked python extract_action_units.py --data-folder "data/300" --output-folder "exports"
```

This default command creates both AU detector bundles.

Every participant below a common root:

```text
data/
  300/
    recording.avi
  301/
    session/
      recording.mp4
```

```bash
uv run --locked python extract_action_units.py --data-folder "data" --output-folder "exports" --recursive
```

In recursive mode, the first directory below the data root is the participant
ID. Videos may be nested further within it. Multiple videos for one participant
are rejected to prevent ambiguous or overwritten exports.

## Output and device selection

Py-Feat v1 and Py-Feat v2 run by default. Use the single
`--outputs` selector to request any subset:

```bash
uv run --locked python extract_action_units.py --data-folder "data/300" --output-folder "exports" --outputs v1
```

```bash
uv run --locked python extract_action_units.py --data-folder "data/300" --output-folder "exports" --outputs v2
```

`--device auto` prefers CUDA, then Apple MPS, then CPU. An explicitly requested
unavailable device fails immediately with an actionable error instead of
silently falling back. For the most portable and deterministic choice, request
CPU explicitly:

```bash
uv run --locked python extract_action_units.py --data-folder "data/300" --output-folder "exports" --device cpu
```

## Output and integrity checks

Each detector creates its original three-file bundle:

```text
exports/
  300/
    py-feat-v1/
      action_units.csv
      qc.json
      manifest.json
    py-feat-v2/
      action_units.csv
      qc.json
      manifest.json
```

`action_units.csv` contains one row per sampled frame, explicit face-detection
status, the number of faces, the selected face score, and normalized AU score
columns. `frame_index` is zero-based in the source video, including when
`--frame-step` samples fewer frames. No elapsed time or video duration is
inferred from container FPS. For wall-clock alignment, join `frame_index` to
the `GLARE-video-timestamp-extractor` export from the same source video. Perform
that join in downstream preparation, not in this extractor.

The former `--outputs timestamps` selection and all `--timer-*` options have
been removed. Existing timestamp exports are left untouched; use the separate
timestamp extractor for new exports.

### Every field in `action_units.csv` (schema 1.4.0)

The table below lists all 25 columns, in export order. No DataFrame index is
written. A missing face remains a row: `face_detected` is false, `face_count`
is zero, and the face/AU scores are blank. If the chosen face lacks an AU
prediction, that score is also blank; missing values are not replaced by zero.
Coordinates, landmarks, emotion predictions and burned-in clock readings are
not exported in this CSV.

| Field | Type / units | Meaning |
| --- | --- | --- |
| `frame_index` | Integer, zero-based | Original source-video frame index, not the sampled-row number. |
| `face_detected` | Boolean (`True` / `False`) | Whether at least one prediction has a positive `FaceScore`. |
| `face_count` | Integer | Number of predictions with a positive `FaceScore` on this frame. |
| `face_selection_status` | String | `no_face`, `single_face`, or `highest_confidence` when several faces are present. Tied scores retain prediction order. |
| `face_score` | Number | Py-Feat `FaceScore` for the selected face; the highest score wins when multiple faces are detected. Not AU confidence. |
| `au01_score` | Model score | AU01 — Inner Brow Raiser. |
| `au02_score` | Model score | AU02 — Outer Brow Raiser. |
| `au04_score` | Model score | AU04 — Brow Lowerer. |
| `au05_score` | Model score | AU05 — Upper Lid Raiser. |
| `au06_score` | Model score | AU06 — Cheek Raiser. |
| `au07_score` | Model score | AU07 — Lid Tightener. |
| `au09_score` | Model score | AU09 — Nose Wrinkler. |
| `au10_score` | Model score | AU10 — Upper Lip Raiser. |
| `au11_score` | Model score | AU11 — Nasolabial Deepener. |
| `au12_score` | Model score | AU12 — Lip Corner Puller. |
| `au14_score` | Model score | AU14 — Dimpler. |
| `au15_score` | Model score | AU15 — Lip Corner Depressor. |
| `au17_score` | Model score | AU17 — Chin Raiser. |
| `au20_score` | Model score | AU20 — Lip Stretcher. |
| `au23_score` | Model score | AU23 — Lip Tightener. |
| `au24_score` | Model score | AU24 — Lip Presser. |
| `au25_score` | Model score | AU25 — Lips Part. |
| `au26_score` | Model score | AU26 — Jaw Drop. |
| `au28_score` | Model score | AU28 — Lip Suck. |
| `au43_score` | Model score | AU43 — Eyes Closed. |

AU values are the detector's unmodified model scores, with the documented
range 0–1. They are not FACS A–E intensity labels or calibrated probabilities.
The extractor does not clip scores, baseline-correct them, or threshold them
into binary activation. The CSV schema is identical for v1 and v2; the detector
and model are identified in each bundle's manifest.

`qc.json` reports sampled, detected, missing-face, and multiple-face counts and
fractions. These metrics make failed tracking or unexpected multi-person frames
visible without loading the full CSV.

`manifest.json` records:

- the source-video and output SHA-256 hashes;
- the extractor version, exact Git commit and tags, clean/dirty source
  fingerprint, and `uv.lock` SHA-256 hash;
- requested and resolved compute devices;
- detector, package, FFmpeg, Python, operating-system, and architecture versions;
- source and analyzed video metadata;
- every extraction setting and the export schema version.

CSV and QC files are written atomically, followed by each manifest. An existing
export is reused only when its schema, extractor version, source identity,
settings, table hashes, and QC hash all match. Incomplete, modified, or
older-format exports raise an error rather than being silently reused.

Replace a conflicting export explicitly:

```bash
uv run --locked python extract_action_units.py --data-folder "data/300" --output-folder "exports" --overwrite
```

Earlier development exports are not migrated. Use a fresh output folder or
explicitly regenerate them with `--overwrite` when the export contract changes.

## Short validation runs

Analyze a short video segment to validate installation, device support,
input discovery, and output layout:

```bash
uv run --locked python extract_action_units.py \
  --data-folder "data/300" --output-folder "test-exports" \
  --test-start-frame 1200 --test-duration-frames 600 --overwrite
```

`--test-start-frame` begins at the selected zero-based source frame instead of
frame zero and defaults to `0`. `--test-duration-frames` is the number of frames
to analyze and defaults to every remaining frame. Exported `frame_index` values
remain relative to the full source video, not the shortened tensor.

The requested frame count and start frame are applied to AU extraction and
recorded in every `manifest.json`, so a test export cannot be mistaken for a
full extraction. To keep this check quick on large or remote videos, short runs
record the source file size and modification time but do not hash the entire
source. Full extractions hash each participant video once and reuse that hash
across all requested bundles.

## Verified final extractions

Every export records an `extractor_release` block. It is sufficient to identify
the exact commit even during development, including a fingerprint of uncommitted
changes. For final research exports, use a clean, version-tagged checkout and
enable the release guard:

```bash
uv run --locked python extract_action_units.py --data-folder "data" --output-folder "exports" --recursive --require-release
```

The guard runs before model loading and refuses an uncommitted, untagged, or
unlocked checkout. All extractors use `0.x.x` development versions until they
are ready for their first stable `1.0.0` releases. Development tags identify
reproducible snapshots, not a backward-compatibility promise.

At stable release preparation, align the package version and lockfile with
`1.0.0`, test and commit the source, then tag that commit `v1.0.0` and publish it. The
release guard requires the tag matching the package version to point at `HEAD`.
A verified manifest records that release ID, `is_release: true`, the full
commit hash and lockfile hash. Keep `manifest.json` with every exported dataset.

## Performance and memory

The default batch size is 8. Reduce it when GPU or system memory is limited:

```bash
uv run --locked python extract_action_units.py --data-folder "data/300" --output-folder "exports" --batch-size 2
```

Use `--frame-step 2` to analyze every second frame when that sampling is
scientifically appropriate. Sampling settings are recorded in the manifest.

Do not run two processes that write the same participant export folder
simultaneously. Separate participant folders or output roots can be processed
independently.

## Troubleshooting

- **FFmpeg not found:** open a new terminal after installation and confirm
  `ffmpeg -version` succeeds.
- **CUDA or MPS unavailable:** use `--device cpu`, or repair the local PyTorch
  and driver installation.
- **Out of memory:** reduce `--batch-size`; for v1, also consider a larger
  `--frame-step` when scientifically acceptable.
- **First run appears slow:** model download and initialization can take several
  minutes.
- **Output conflict:** inspect the existing manifest and QC, then use
  `--overwrite` only when replacement is intended.
- **Paths containing spaces:** quote paths as shown above.

Show all script arguments:

```bash
uv run --locked python extract_action_units.py --help
```

## Python API

```python
from facsPipeline.batch import extractDataFolder

results = extractDataFolder(
    dataFolder="data",
    outputFolder="exports",
    recursive=True,
    device="auto",
    overwrite=False,
    testStartFrame=0,
    testDurationFrames=None,
    requireRelease=True,
    outputs=("v1", "v2"),
)
```

## Tests

```bash
uv run --locked python -m unittest discover -s tests -v
```

## Py-Feat Reference

Cheong JH, Jolly E, Xie T, Byrne S, Kenney M, Chang LJ. Py-Feat: Python Facial
Expression Analysis Toolbox. Affect Sci. 2023 Aug 8;4(4):781-796. doi:
10.1007/s42761-023-00191-4. PMID: 38156250; PMCID: PMC10751270.
