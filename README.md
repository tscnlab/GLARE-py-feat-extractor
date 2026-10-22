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
apptainer build --fakeroot GLARE-py-feat-extractor.sif Apptainer.def
```

Linux uses PyTorch 2.11.0, torchvision 0.26.0, and TorchCodec 0.11.1 from the
official CUDA 12.8 wheel index, matching Nyx's 570-series NVIDIA driver.
The build checks the selected CUDA version without needing a GPU. Other
platforms use PyPI wheels for the same pinned package versions.
TorchCodec's CUDA build also requires NVIDIA NPP. The locked CUDA toolkit
`npp` extra supplies it, and the definition registers its library directory
with `ldconfig` so it is available during building and extraction. The build
checks that TorchCodec imports before downloading models.

Code changes only require updating the checkout. Rebuild the SIF for dependency
or model changes. Models are installed on CPU during building, without input
videos or a GPU, and cached in `feat/resources`. `HF_HUB_OFFLINE=1` keeps
runtime model access offline. Add Apptainer's `--nv` when using CUDA.

### Full production run on Nyx

Run from a clean checkout at the repository root. `run.sh` now processes all
**24 participant videos once**, producing **both v1 and v2 exports**:

```bash
DATA_ROOT=/path/to/face-video-root sbatch run.sh
```

Defaults are one exclusive GPU node, four participant workers (one GPU each),
32 CPUs total, eight native CPU threads per worker, batch size 16, every frame,
and a 24-hour time limit. V2 keeps full precision and the face-detection
threshold remains 0.95. The image defaults to `GLARE-py-feat-extractor.sif`;
set `CONTAINER_IMAGE` if needed. No image rebuild is needed for the launcher
or normalization changes.

The next available worker takes another video, with larger source files
scheduled first. Each worker runs v1 then v2. Full source hashing is shared
between the two exports. Outputs retain the standard layout under
`exports/full-<job-id>/<participant>/py-feat-v1/` and `py-feat-v2/`.
Plans, participant logs, GPU utilization, and timings are under
`exports/full-<job-id>/run_metadata/<job-id>/`. A source-fingerprint check refuses
queued workers if the checkout changes during the run: keep its commit fixed.
The job fails if it discovers a different participant count; use
`--expected-participants N` explicitly for a different dataset.

The benchmark suggests roughly 15 hours for 24 videos of similar lengths;
whole-video memory/runtime remain unmeasured. See the versioned
[benchmark report](docs/benchmarks.md) and its [R Markdown source](docs/benchmarks.Rmd)
for measurements, accepted prediction differences, hardware, and limitations.

Resume an interrupted job using the **same checkout and output root**:

```bash
DATA_ROOT=/path/to/face-video-root OUTPUT_ROOT=/path/to/existing/full-run \
RESUME=1 sbatch run.sh
```

Resume verifies and reuses complete matching bundles. It may regenerate a
partial bundle with no manifest; completed mismatched or corrupted exports
raise an error. Participant file locks prevent concurrent writers. A normal
submission requires a fresh output root. Set `OUTPUT_ROOT` to choose another
location. Add `--require-release` to require the existing version-tagged release
guard as well as a clean checkout.

For a future two-node allocation, `sbatch --nodes=2 run.sh` launches one
controller per node, with deterministic disjoint participant assignments.
Each node requests 32 CPUs and uses four GPUs. The checkout, image, inputs,
and outputs must be shared and each node must provide four compatible GPUs.
Only the one-node GPU configuration has been benchmarked. Node partitioning
and launch arguments are covered by local tests.

### Testing and benchmarking

Development entry points are kept in `benchmarks/`; run these commands from the
repository root:

```bash
# Existing 60-frame CPU test; use DEVICE=cuda and --partition=gpu --exclusive for GPU.
DATA_ROOT=/path/to/face-video-root sbatch benchmarks/run_smoke.sh

# Same four 2,000-frame video segments: sequential versus four-GPU workers.
DATA_ROOT=/path/to/face-video-root sbatch benchmarks/run_benchmark.sh
```

The smoke script accepts `BATCH_SIZE`, `TEST_START_FRAME`, and
`TEST_DURATION_FRAMES`; it retains fresh `exports/test-300-<job-id>/` outputs.
The concurrency benchmark uses the same production worker backend with
incremental decoding, eight threads per worker, batch 16, both detectors,
and output comparisons. Append `--participants ID1 ID2 ID3 ID4`, `--frames N`,
or `--parallel-first` as needed. It writes `exports/scaling-<job-id>/` and
requests two hours. `--frames 0` processes whole videos; increase the Slurm
time limit for that check.

The [benchmark report](docs/benchmarks.md) documents all copied cluster attempts
through job 1141805 and the local normalization microbenchmark. Its versioned
input tables let you render [benchmarks.Rmd](docs/benchmarks.Rmd) without the
raw videos or ignored exports. Collection and remeasurement commands are in
the report. No extra Python runtime dependencies were added.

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

Use the corrected **v0.4.1** cohort-run snapshot. The historical `v0.4.0` tag
still points to source reporting 0.3.0 and cannot pass the matching-tag guard.
The corrected snapshot aligns Python/package/lockfile versions; no extraction
settings or model dependencies changed, and the source-bound image does not
need rebuilding. Keep existing tags unchanged when issuing a correction.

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

The standalone CLI defaults to batch size 8; the benchmarked cluster launcher
uses 16. Reduce it when GPU or system memory is limited:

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
