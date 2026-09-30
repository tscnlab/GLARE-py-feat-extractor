# GLARE-py-feat-extractor

Extract facial Action Unit scores and burned-in clock timestamps from
participant videos. [Py-Feat](https://py-feat.org/) v1 and v2 each produce a
versioned AU bundle, and PaddleOCR produces one independent timestamp bundle
per participant. Every bundle includes quality control and provenance suitable
for reproducible research workflows.

## Requirements

- macOS, Linux, or Windows
- [uv](https://docs.astral.sh/uv/) 0.12.20 through 0.12.x
- FFmpeg, including shared libraries, available to the system for AU extraction
- Internet access during the first installation and first run of each model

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

PyTorch, PaddleOCR, and their models make this a large environment. The first
run of each model can download weights. On macOS, the runner automatically
makes Homebrew's FFmpeg libraries visible to TorchCodec when necessary.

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

This default command creates both AU detector bundles and the timestamp
bundle. The supplied default timer region is the GLARE recording layout
`238 2 141 36`; verify it against a representative video before a full run.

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

Py-Feat v1, Py-Feat v2, and timestamps run by default. Use the single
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

PaddleOCR uses CPU by default on all supported platforms. Its device is
configured independently with `--timer-device`. The locked environment uses
the portable CPU build of PaddlePaddle.

## Burned-in timestamp extraction

The timer must display a 24-hour `HH:MM:SS` clock. Set its pixel region as
`X Y WIDTH HEIGHT`; coordinates start at the upper-left corner of the video:

```bash
uv run --locked python extract_action_units.py --data-folder "data/300" --output-folder "exports" --timer-roi 238 2 141 36
```

Run only the timestamp stage when AU bundles already exist:

```bash
uv run --locked python extract_action_units.py --data-folder "data" --output-folder "exports" --recursive --outputs timestamps
```

Conversely, `--outputs v1 v2` retains the original AU-only workflow.
OCR defaults reproduce the established extraction: 3x crop scaling, batch
size 32, `PP-OCRv6_medium_rec`, and a 0.9 acceptance threshold. The scale,
batch size, and confidence threshold can be changed with `--timer-scale`,
`--timer-batch-size`, and `--timer-min-confidence`.

## Output and integrity checks

Each detector creates its original three-file bundle. Timestamp extraction
adds a separate four-file bundle and does not alter either AU CSV:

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
    timestamps/
      digital_timer_observations.csv
      digital_timer_frames.csv
      qc.json
      manifest.json
```

`action_units.csv` contains one row per sampled frame, explicit face-detection
status, the number of faces, the selected face score, and normalized AU score
columns.

`qc.json` reports sampled, detected, missing-face, and multiple-face counts and
fractions. These metrics make failed tracking or unexpected multi-person frames
visible without loading the full CSV.

`timestamps/digital_timer_observations.csv` contains one row for every decoded
video frame, including raw and normalized OCR text, confidence, and whether the
reading was accepted. `timestamps/digital_timer_frames.csv` collapses accepted
readings into intervals with `first_frame`, `last_frame`, `timer_value`, and
`clock_second`. An AU row belongs to an interval when its `frame_index` is
between that interval's first and last frame (inclusive). Rejected readings
remain explicit gaps and are never silently interpolated. Joining timestamps
to AU rows is deliberately left to downstream preprocessing; AU exports are
not modified.

The timestamp `qc.json` reports recognized and rejected frames, recognition
coverage, interval counts, confidence, and clock gaps. Its `manifest.json`
records the OCR model and package versions, ROI, threshold, source identity,
runtime, file hashes, and exact extractor release just like the AU manifests.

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

Exports from a previous schema release need one `--overwrite` run before they
can use the strengthened integrity checks.

## Short validation runs

Analyze only the beginning of a video to validate installation, device support,
input discovery, and output layout:

```bash
uv run --locked python extract_action_units.py --data-folder "data/300" --output-folder "test-exports" --test-duration-seconds 5 --overwrite
```

The requested duration is applied to AU and timestamp extraction and recorded
in every `manifest.json`, so a test export cannot be mistaken for a full
extraction. To keep this check quick on large or remote videos, short runs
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
unlocked checkout. To prepare release 0.2.0 after committing and testing it:

```bash
git tag -a v0.2.0 -m "GLARE-py-feat-extractor 0.2.0"
```

The tag must point at the same commit as `HEAD`. Publish that tag with the
repository or create the corresponding GitHub release. A verified manifest
then contains `release_id: "v0.2.0"`, `is_release: true`, the full commit hash,
and the lockfile hash. Keep `manifest.json` with every exported dataset.

## Performance and memory

The default batch size is 8. Reduce it when GPU or system memory is limited:

```bash
uv run --locked python extract_action_units.py --data-folder "data/300" --output-folder "exports" --batch-size 2
```

Use `--frame-step 2` to analyze every second frame when that sampling is
scientifically appropriate. Sampling settings are recorded in the manifest.
Timestamp OCR intentionally still reads every frame so second boundaries and
rejected readings remain auditable. Adjust its independent batch size with
`--timer-batch-size`.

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
- **Poor timer recognition coverage:** confirm `--timer-roi` on a representative
  frame, then inspect `digital_timer_observations.csv`; lower
  `--timer-min-confidence` only with a documented validation rationale.
- **No timer is present:** use `--outputs v1 v2`.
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
    testDurationSeconds=None,
    requireRelease=True,
    outputs=("v1", "v2", "timestamps"),
    timerRoi=(238, 2, 141, 36),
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
