# GLARE Py-Feat exporter

Extract unmodified facial Action Unit scores with both Py-Feat v1 (`xgb`) and
v2 (`face_multitask_v2`). Burned-in clock extraction is handled by the separate
[GLARE timestamp exporter](https://github.com/tscnlab/GLARE-video-timestamp-extractor).

## Setup

Install FFmpeg and uv (0.12.20–0.12.x), then run from this repository:

```bash
ffmpeg -version
uv sync --locked
```

Python 3.13 is selected by `.python-version` (supported: 3.11–3.13).
Dependencies and models are large; allow internet access for initial setup.
First model use downloads weights. On macOS, the CLI locates Homebrew FFmpeg
libraries for TorchCodec automatically.

## Local extraction

`DATA_ROOT` contains participant folders such as `300/recording.avi`. Nested
video files are supported, with exactly one video per participant. Hidden files
are ignored. Run on CPU with explicit batch size:

```bash
uv run --locked python extract_action_units.py \
  --data-folder /path/to/raw/experimental/face_video/raw --recursive \
  --output-folder /path/to/raw/experimental/face_video/exports/pyfeat_v1.0.0 \
  --device cpu --batch-size 16
```

For one participant, supply its folder and omit `--recursive`. Use `--device
cuda` for a compatible NVIDIA GPU. CPU and GPU predictions need not be identical.
Both models run by default; `--outputs v1` or `--outputs v2` selects one.
A short installation check adds `--test-duration-frames 60` and uses a separate
output folder. `--test-start-frame N` selects a later segment.

## Cluster extraction (Nyx)

Use the existing `GLARE-py-feat-extractor.sif`. Code runs from the bound checkout;
these export/launcher changes do not require a container rebuild. If setting up
a new image on Linux:

```bash
apptainer build --fakeroot GLARE-py-feat-extractor.sif Apptainer.def
```

The image pins CUDA 12.8, including the NPP libraries required by TorchCodec.
From a clean committed checkout, submit once:

```bash
DATA_ROOT=/path/to/raw/experimental/face_video/raw \
OUTPUT_ROOT=/path/to/raw/experimental/face_video/exports/pyfeat_v1.0.0 \
sbatch run.sh
```

The runfile expects 24 participants and requests one exclusive GPU node, four
workers (one GPU each), 32 CPUs, eight threads per worker and 24 hours. It uses
batch 16, every frame, threshold 0.95 and full-precision v2 (`amp=False`). Each
worker runs v1 then v2; larger source files are queued first. Settings are near
the top of `run.sh`. Override the SIF location with `CONTAINER_IMAGE` if needed.
Nyx does not use GPU GRES; other clusters may need different Slurm directives.

The output destination must be new. Existing measurements are refused; there
is no resume or overwrite mode. After a failure, retain needed diagnostic logs,
clean up the failed export yourself and rerun from the beginning.

Internal records are under `logs/pyfeat-JOB/`: the command, runfile copy, image
SHA-256, worker logs/timings and GPU inventory/samples. They are outside the
publishable output directory. Do not change the checkout while a run is active.

## Published output

The exporter writes directly into the requested `exports/pyfeat_v1.0.0` directory:

```text
300/
  py-feat-v1/{action_units.csv,qc.json,manifest.json}
  py-feat-v2/{action_units.csv,qc.json,manifest.json}
```

CSV is UTF-8, comma-delimited, with decimal points and no DataFrame index.
Participant IDs are strings supplied by folder names and recorded in manifests.
GLARE has one recording per participant; ambiguous multiple videos are refused.

`action_units.csv` retains the existing 25-column schema (1.4.0):

- `frame_index`: zero-based source frame, including bounded tests or sampling.
- `face_detected`, `face_count`, `face_selection_status`, `face_score`: detection
  evidence; the highest-confidence face is selected, with stable handling of ties.
- `au##_score`: AU01, 02, 04, 05, 06, 07, 09, 10, 11, 12, 14, 15, 17, 20, 23,
  24, 25, 26, 28 and 43. These are unmodified model scores, generally 0–1,
  rather than FACS intensity labels or calibrated probabilities.

Missing faces/predictions remain rows with empty score cells. Zero is a score,
not a missing value. No clipping, interpolation or smoothing is applied.
Join `frame_index` to the timestamp export only when both manifests identify
the same source-video SHA-256. No time is inferred from video FPS.

`qc.json` contains detection/missingness counts. `manifest.json` contains exact
source/lockfile/Git identity, model/software versions, settings and output
hashes. JSON missing values are `null`. Keep both files with each CSV.
Full runs hash entire sources; short checks explicitly record partial scope.

## Tests, benchmarks and production provenance

```bash
uv run --locked python -m unittest discover -s tests -v
DATA_ROOT=/path/to/face_video/raw sbatch benchmarks/run_benchmark.sh
```

The optional benchmark compares sequential and four-GPU extraction on the same
four 2,000-frame segments. `benchmarks/benchmark_normalization.py` retains the
small seeded normalization comparison against the frozen reference.

See [tests and benchmark evidence](docs/tests-and-benchmarks.md) for measured
results, accepted differences and final settings. Existing experimental exports
are historical evidence and are never migrated automatically.

The cohort exports were produced with release v1.0.0. Release v1.0.1 adds
the licence and citation metadata only; extraction behaviour is unchanged.

For publication, commit the tested source and retain its exact commit. Package,
Python and lockfile versions are prepared as 1.0.1; no release tag is created by
extraction. After tagging the reviewed commit `v1.0.1`, `--require-release`
(optionally appended to `sbatch run.sh`) enforces a matching clean tagged
checkout. Record the local command yourself; cluster command/runfile records
are saved automatically. Use `--help` for the remaining options.

Reference: Cheong et al. (2023), *Py-Feat: Python Facial Expression Analysis
Toolbox*, doi:10.1007/s42761-023-00191-4.

## Licence

The source code in this repository is released under the [MIT Licence](LICENSE).
Third-party packages, container images and model weights are installed
separately and remain under their own licences.
