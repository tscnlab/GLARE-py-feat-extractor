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

### Download models when building a cluster image

After installing the locked environment, run:

```bash
uv run --locked python install_models.py
```

This loads both runtime detector configurations on CPU, including v1's lazily
loaded pose MLP. It needs neither a GPU nor an input video. Download and model
loading failures stop the build with a nonzero exit status; existing cached
models are reused. No additional dependencies are needed.

The included `Apptainer.def` bundles the source, locked environment, FFmpeg,
and models. It uses a digest-pinned uv 0.12.20/Python 3.13 Debian Trixie slim
base. Build from the repository root on a Linux machine matching the cluster's
CPU architecture, with internet access and Apptainer fakeroot support:

```bash
apptainer build --fakeroot pyfeat.sif Apptainer.def
apptainer test --cleanenv pyfeat.sif
```

The build validates model loading on CPU and checks OpenCV, TorchCodec's
FFmpeg libraries, and the command-line entry point. It does not need a GPU.
Only required source files are copied; the host `.venv` and Git history are
excluded. Build-time uv downloads are not retained as a second package cache.

Py-Feat 2.0.3 explicitly stores these downloads in `feat/resources` inside its
installed Python package. Keep that environment and its model files in the
image at the same path for extraction; setting `HF_HOME` does not relocate
this cache. `HF_HUB_OFFLINE=1` prevents runtime Hub requests and uses cached
files only. Set it at runtime, after the online build step. Avoid
`FEAT_MULTITASK_WEIGHTS` and `FEAT_POSE_MLP_PATH` overrides during the build
unless their referenced files will also be bundled at the same paths.

Check that the bundled models load without Hub requests:

```bash
apptainer exec --cleanenv pyfeat.sif /app/.venv/bin/python /app/install_models.py
```

Run a short extraction with explicit input/output mounts (create the host
output directory first):

```bash
apptainer run --cleanenv \
    --bind /path/to/raw:/data:ro --bind /path/to/exports:/exports \
    pyfeat.sif --data-folder /data/300 --output-folder /exports \
    --device cpu --test-duration-frames 60
```

For CUDA jobs, add Apptainer's `--nv` option and request `--device cuda`.
Keep the built SIF with your exports: base-image digests and `uv.lock` pin the
base and Python packages, while OS updates and downloaded model weights may
change between builds.

Bundled source uses archive provenance because the image excludes `.git`.
For exact Git provenance and `--require-release`, mount a clean, appropriately
tagged checkout at `/src:ro` and execute
`/app/.venv/bin/python /src/extract_action_units.py` with `apptainer exec`.
Keep `/app` intact so the bundled environment and models remain available.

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
