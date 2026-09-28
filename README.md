# py-feat-extractor

Extract facial Action Units from participant videos with both Py-Feat detector
architectures. The repository preserves the versioned CSV/manifest/QC bundle
from `facial-action-unit-extractor` and adds participant-folder batch handling.

There is deliberately no installed command-line executable. Run the Python
script directly.

## Installation with uv

Python 3.11 or newer and [uv](https://docs.astral.sh/uv/) are required. Create
the project environment and install the exact dependency versions recorded in
`uv.lock`:

```bash
uv sync --locked
```

`pyproject.toml` is the dependency source of truth and `uv.lock` is committed
for reproducible installs. Use `uv add <package>` and `uv remove <package>` when
changing dependencies, followed by `uv lock --locked` before committing.

The first detector run can download Py-Feat model weights. PyTorch selects the
supported CPU, CUDA, or MPS runtime for the current platform from the locked
dependencies.

On macOS, TorchCodec needs the Homebrew FFmpeg library folder available when
Python starts. The runner detects Homebrew FFmpeg and restarts itself once with
the required `DYLD_FALLBACK_LIBRARY_PATH`; no shell configuration is normally
needed. If FFmpeg is not installed, install it before extracting video:

```bash
brew install ffmpeg
```

## Input layout

Each participant must have exactly one supported video. Supported extensions
are `.avi`, `.m4v`, `.mkv`, `.mov`, `.mp4`, `.mpeg`, `.mpg`, `.webm`, and
`.wmv` (case-insensitive). Hidden files and files inside hidden directories are
ignored, including macOS `._` metadata sidecars.

For one participant, point `--data-folder` directly at that participant folder:

```text
data/
  300/
    recording.avi
```

```bash
uv run --locked python extract_action_units.py \
  --data-folder data/300 \
  --output-folder exports
```

For all participants, point at their common root and add `--recursive`:

```text
data/
  300/
    recording.avi
  301/
    session/
      recording.mp4
```

```bash
uv run --locked python extract_action_units.py \
  --data-folder data \
  --output-folder exports \
  --recursive
```

In recursive mode the first folder below `--data-folder` is the participant ID,
so videos may be nested further inside a participant folder. More than one
video for the same participant is rejected to prevent ambiguous or overwritten
exports.

## Detector selection

Both detector versions run by default. Restrict a run with `--detectors`:

```bash
# Py-Feat v1 only
uv run --locked python extract_action_units.py \
  --data-folder data/300 \
  --output-folder exports \
  --detectors v1

# Explicitly run both (also the default)
uv run --locked python extract_action_units.py \
  --data-folder data \
  --output-folder exports \
  --recursive \
  --detectors v1 v2
```

Here, v1 and v2 mean `feat.Detectorv1` and `feat.Detectorv2` from the same
installed Py-Feat package.

## Output layout

Each detector writes the same three versioned raw export files as the original
module:

```text
exports/
  300/
    py-feat-v1/
      action_units.csv
      manifest.json
      qc.json
    py-feat-v2/
      action_units.csv
      manifest.json
      qc.json
```

An existing complete export is reused only when its input hash, extractor
version, schema, and extraction settings match. A conflicting export raises an
error. Pass `--overwrite` to replace it:

```bash
uv run --locked python extract_action_units.py \
  --data-folder data/300 \
  --output-folder exports \
  --overwrite
```

## Short test runs

Use `--test-duration-seconds` to analyze only the beginning of each video. This
is useful for checking installation, devices, folder discovery, and output
before committing to a full run:

```bash
uv run --locked python extract_action_units.py \
  --data-folder data/300 \
  --output-folder test-exports \
  --test-duration-seconds 5 \
  --overwrite
```

The prefix is decoded directly to a tensor, so the test does not re-encode the
video. The requested duration is included in `manifest.json` and therefore
participates in export reuse checks.

## Other options

```text
--device {auto,cpu,cuda,mps}       default: auto
--frame-step INTEGER              process every nth frame; default: 1
--batch-size INTEGER              default: 8
--face-detection-threshold FLOAT  default: 0.95
--no-progress                     hide progress output
```

List the script's complete arguments with:

```bash
uv run --locked python extract_action_units.py --help
```

The batch API is also importable for Python workflows:

```python
from facsPipeline.batch import extractDataFolder

results = extractDataFolder(
    dataFolder="data",
    outputFolder="exports",
    recursive=True,
    detectors=("v1", "v2"),
    overwrite=False,
    testDurationSeconds=None,
)
```

## Tests

The discovery and orchestration tests use only the Python standard library:

```bash
uv run --locked python -m unittest discover -s tests -v
```
