GLARE Py-Feat: cluster benchmarks and production settings
================
2026-10-22

## Recommended production configuration

Use **one Nyx GPU node, four participant workers, one GPU per worker,
batch size 16, eight native CPU threads per worker, and both v1 and v2
exports**. Analyze every frame (`frame_step = 1`), retain the 0.95
face-detection threshold, and keep the existing full-precision
configuration (`amp=False` for v2). Request 32 CPUs and 24 hours. The
validated image is `GLARE-py-feat-extractor.sif`; source/launcher
changes do not require rebuilding it.

The worker queue starts larger files first as a cheap approximation of
video length. Each worker takes another participant as soon as its GPU
is free. Videos remain intact; no chunk stitching or frame-index
reconstruction is needed. Each participant runs v1 and then v2. Model
initialization is repeated per participant, a small cost compared with
multi-hour full-video inference.

``` bash
DATA_ROOT=/path/to/face-video-root sbatch run.sh
```

`run.sh` is the production entry point. `benchmarks/run_smoke.sh`
retains the 60-frame CPU/GPU checks. `benchmarks/run_benchmark.sh`
retains the 2,000-frame streaming comparison. Launch them from the
repository root. Production requires a clean checkout, verifies 24
discovered participants, hashes every complete source video once per
participant, and exports standard CSV/QC/manifest bundles.

## Hardware and software baseline

Cluster measurements below were collected on 2026-10-21; this report was
assembled on 2026-10-22.

All successful CUDA benchmarks below ran on `gpu-1`, which has four
Quadro RTX 5000 GPUs with 16 GiB each (compute capability 7.5), with
NVIDIA driver 570.124.06. The successful image uses PyTorch
2.11.0+cu128, torchvision 0.26.0+cu128, TorchCodec 0.11.1+cu128, Py-Feat
2.0.3, Python 3.13.15, and FFmpeg 7.1.5. The source videos are 1920 ×
1080. Job 1141805 recorded image SHA-256
`aed75450ba4e35f04db6f797d616907487b2915a7926ba14d0dbefb23e383df9`.

The `gpu` partition reported no GPU GRES configuration. Jobs therefore
reserve an exclusive node and explicitly assign visible GPU devices to
workers. Native thread limits are not CPU affinity; Nyx did not enforce
core binding.

The historical measurements identify exact source commits and lock
hashes in `benchmark-data/timings.csv`. Raw copied exports are ignored
by Git; their SHA-256 inventory is archived in
`benchmark-data/provenance.csv`.

## Compatibility checks and failed attempts

Job 1141748 was the original successful CPU smoke test using an older
PyTorch 2.13.0 stack. It is a separate software baseline, not a
controlled comparison with CUDA 12.8. Job 1141750 exposed the CUDA
13/host-driver incompatibility. After changing to CUDA 12.8, the build
needed the NPP libraries required by TorchCodec. Jobs 1141752 and
1141753 then failed because the requested SIF filename did not exist.
Those failed attempts are not performance measurements.

|     job | outcome                                     |
|--------:|:--------------------------------------------|
| 1141750 | CUDA 13 image incompatible with host driver |
| 1141752 | Requested SIF filename did not exist        |
| 1141753 | Requested SIF filename did not exist        |

Recorded unsuccessful cluster attempts; exact errors are archived in
failures.csv

Jobs 1141754 (CPU) and 1141755 (CUDA) succeeded with the rebuilt image,
both detectors, batch 8, 10 native threads, and the first 60 frames of
participant 300. Both exported one face on every frame and valid file
hashes. The CPU/GPU scores differed, especially for v1. A valid CUDA
kernel check and device-specific manifests establish that the GPU job
did not silently fall back to CPU.

|     job | device | frames_per_video | seconds | torch        |
|--------:|:-------|-----------------:|--------:|:-------------|
| 1141748 | cpu    |               60 |  95.861 | 2.13.0       |
| 1141754 | cpu    |               60 |  82.921 | 2.11.0+cu128 |
| 1141755 | cuda   |               60 |  33.866 | 2.11.0+cu128 |

|     | detector | scores | mean_absolute | p99_absolute | max_absolute |
|:----|:---------|-------:|--------------:|-------------:|-------------:|
| 1   | v1       |   1200 |    0.00121080 |   0.02183202 |   0.04993665 |
| 7   | v2       |   1200 |    0.00000135 |   0.00001106 |   0.00001851 |

These 60-frame runs include substantial startup overhead. Their
end-to-end speed ratio should not be extrapolated directly to the full
dataset.

## GPU batch-size screening: job 1141764

This job ran batch sizes 8, 16, and 32 sequentially on GPU 0, using the
same first 600 frames of participant 300 and both detectors. Each run
used 10 native CPU threads. All six bundles passed hashes, frame
coverage, and score checks.

|     | batch_size | frames_per_video | seconds |
|:----|-----------:|-----------------:|--------:|
| 4   |          8 |              600 |  85.043 |
| 5   |         16 |              600 |  80.480 |
| 6   |         32 |              600 |  79.577 |

|     | comparison        | detector | mean_absolute | p99_absolute | max_absolute |
|:----|:------------------|:---------|--------------:|-------------:|-------------:|
| 2   | Batch 8 versus 16 | v1       |    0.00268481 |   0.03220236 |   1.00000000 |
| 3   | Batch 8 versus 32 | v1       |    0.00245957 |   0.03155881 |   1.00000000 |
| 8   | Batch 8 versus 16 | v2       |    0.00000145 |   0.00001314 |   0.00052629 |
| 9   | Batch 8 versus 32 | v2       |    0.00000149 |   0.00001347 |   0.00052629 |

Batch 16 was a modest improvement over 8; batch 32 saved only about 0.9
seconds over 16. Changing batch size changes predictions; for v1, some
values flipped between 0 and 1. A fixed batch setting must accompany the
exported dataset. Batch 16 is the working production setting, not a
claim of best accuracy or a globally optimal batch size. GPU memory for
batch 32 was not sampled here.

## Repeatability: job 1141765

The order was 8 → 16 → 8 → 16, still on one GPU, the same 600 source
frames, 10 native CPU threads, and both detectors. Repeats at the same
batch size were exactly identical for both models. Batch 16 consistently
reduced runtime by about 6%. This supports a reproducible batch-size
effect rather than ordinary run-to-run variation for this segment.

|     | trial  | batch_size | seconds |
|:----|:-------|-----------:|--------:|
| 7   | r1-b8  |          8 |  85.494 |
| 8   | r1-b16 |         16 |  80.308 |
| 9   | r2-b8  |          8 |  85.607 |
| 10  | r2-b16 |         16 |  80.484 |

|     | comparison                 | detector | scores | mean_absolute | max_absolute | above_0_1 | zero_one_flips |
|:----|:---------------------------|:---------|-------:|--------------:|-------------:|----------:|---------------:|
| 4   | Repeat at batch 8          | v1       |  12000 |    0.00000000 |   0.00000000 |         0 |              0 |
| 5   | Repeat at batch 16         | v1       |  12000 |    0.00000000 |   0.00000000 |         0 |              0 |
| 6   | Repeated batch 8 versus 16 | v1       |  12000 |    0.00268481 |   1.00000000 |        25 |             15 |
| 10  | Repeat at batch 8          | v2       |  12000 |    0.00000000 |   0.00000000 |         0 |              0 |
| 11  | Repeat at batch 16         | v2       |  12000 |    0.00000000 |   0.00000000 |         0 |              0 |
| 12  | Repeated batch 8 versus 16 | v2       |  12000 |    0.00000145 |   0.00052629 |         0 |              0 |

For batch 8 versus 16, v1 had 25 values differing by more than 0.1,
including 15 complete 0↔1 flips in AU07/AU11. V2 had a mean absolute
difference near 0.00000145 and maximum 0.000526; just one of 12,000
paired scores differed by more than 0.0001, and none by more than 0.001.
These differences were accepted for this project. That is a project
decision, not independent accuracy validation.

## Participant concurrency: job 1141805

The four inputs were participants 300–303. Each phase processed the
first 2,000 frames of each video, incrementally through the native video
dataset, with batch 16, eight native threads per worker, and both
detectors. The first phase ran all four participants sequentially on one
GPU; the second ran them concurrently on four different GPUs. Each
worker used a fresh interpreter. Short tests identified source files by
size/mtime and did not hash the whole source; output CSV and QC hashes
were verified.

|     | trial      | workers | participants | frames_per_video | seconds |
|:----|:-----------|--------:|-------------:|-----------------:|--------:|
| 11  | sequential |       1 |            4 |             2000 | 841.517 |
| 12  | parallel   |       4 |            4 |             2000 | 206.795 |

| phase      | participant | gpu | mean_gpu_utilization_percent | peak_gpu_memory_MiB | peak_host_memory_GiB | average_cpu_cores |
|:-----------|------------:|----:|-----------------------------:|--------------------:|---------------------:|------------------:|
| sequential |         300 |   0 |                        72.33 |                7823 |                 2.98 |              1.89 |
| sequential |         301 |   0 |                        72.33 |                7823 |                 2.98 |              1.92 |
| sequential |         302 |   0 |                        72.33 |                7823 |                 3.00 |              1.89 |
| sequential |         303 |   0 |                        72.33 |                7823 |                 2.97 |              1.90 |
| parallel   |         300 |   0 |                        73.69 |                7823 |                 2.97 |              1.97 |
| parallel   |         301 |   1 |                        72.74 |                7823 |                 2.99 |              1.99 |
| parallel   |         302 |   2 |                        72.73 |                7823 |                 3.00 |              1.98 |
| parallel   |         303 |   3 |                        73.16 |                7823 |                 3.00 |              1.98 |

Measured speedup was **4.07×**, essentially linear scaling. The small
excess above 4× can reflect cache/order effects and timing variation;
the sequential phase ran first. GPU utilization averaged about 73% on
each active GPU. Sampled GPU-memory peaks were 7,823 MiB per GPU; worker
host-memory peaks were about 3 GiB. One-second GPU sampling can miss
brief peaks. The sequential GPU utilization is averaged across all four
videos on GPU 0, not attributed independently to each participant.

All 16 bundles passed the audit. Across eight corresponding
participant/model pairs, **all 320,000 AU values were exactly equal**,
with unchanged face counts and missing-score status. Every frame had one
detected face. The actual GPU UUIDs confirmed separate devices for
concurrent workers. These observations support four participant workers
on this node. They do not validate every possible participant or
full-video memory growth.

## Export preparation optimization

The old normalizer copied the wide Py-Feat output and filtered the
entire prediction table again for each frame. The new code retains
export columns, counts faces by frame once, performs one stable
confidence sort, and selects one face per frame. Missing faces, ties,
missing AUs, extra observed frames, source offsets, column order, and
CSV representation are preserved.

The following is a **local CPU microbenchmark**, not a cluster
extraction benchmark. Inputs are synthetic, seeded (`20261022`), with 20
AU columns, single-frame predictions, some no-face rows, and 128 unused
columns. The frozen reference is the pre-optimization normalizer from
commit 5c29a43. Each repeat checks byte-identical CSV output; alternate
repeats reverse algorithm order.

| frames | algorithm | seconds |
|-------:|:----------|--------:|
|   2000 | optimized |  0.0118 |
|  20000 | optimized |  0.0915 |
|  85000 | optimized |  0.3793 |
|   2000 | reference |  0.4393 |
|  20000 | reference |  4.1572 |
|  85000 | reference | 19.3217 |

Median normalization time in seconds

These results isolate CSV preparation. They must not be described as the
same speedup for end-to-end inference. The CPU architecture,
Python/pandas versions, raw repeats, and seed are stored in
`benchmark-data/normalization.csv`.

## Full-run duration estimate and limitations

| participant | source_frames |
|------------:|--------------:|
|         300 |         77201 |
|         301 |         81407 |
|         302 |         97968 |
|         303 |         84763 |

Using the four available source lengths, the sampled mean is 85,335
frames/video. At 38.7 aggregate source frames/second including both
detectors, 24 similar videos imply approximately **14.7 hours** on one
four-GPU node. Plan for roughly 14–18 hours and request 24 hours. This
is an extrapolation, not a measured full-run duration; the other 20
lengths, whole-video memory, postprocessing, source hashing, and
long-run storage behaviour remain uncertain. The normalization
optimization was made after the cluster benchmark and is not included in
that throughput measurement. Its end-to-end benefit is unmeasured.

## Production operations and future changes

Outputs go to `exports/full-<job-id>/<participant>/py-feat-v1/` and
`py-feat-v2/`. Plans, per-participant logs, GPU samples, and timing
reports are under `run_metadata/<job-id>/`. Freeze the checkout for the
run: queued workers check that their source fingerprint still matches
the controller’s plan. A file lock prevents concurrent writers for the
same participant. Completed matching bundles can be reused on an
explicit resume; incomplete bundles without a manifest can be
regenerated. Completed mismatched or corrupted bundles raise an error.

``` bash
DATA_ROOT=/path/to/face-video-root OUTPUT_ROOT=/path/to/existing/full-run \
RESUME=1 sbatch run.sh
```

The current source commit must match the exports being resumed. An
optional `--require-release` enforces the existing
version-tagged-release guard. Without it, clean development commits
still record exact code/lock provenance.

For a future second node, `sbatch --nodes=2 run.sh` launches one
controller per node and partitions participants deterministically
without overlap. Both nodes must share the same checkout, SIF, data
root, and output filesystem and expose the configured GPU count. Only
one-node GPU execution has been measured; the two-node partition and
launch logic are tested locally. Keep one node as the current default.
Mixed precision, data-loader prefetching, compilation, and multiple
workers on one GPU are unvalidated and are not enabled in production.

## Reproducing and extending this report

From the repository root:

``` bash
# Requires the copied historical exports; validates hashes before collecting.
uv run --locked python benchmarks/collect_results.py
# Local normalization measurements; timings will vary by machine/load.
uv run --locked python benchmarks/benchmark_normalization.py --repeats 2
# R with rmarkdown/knitr and Pandoc is needed only for rendering this report.
Rscript -e 'rmarkdown::render("docs/benchmarks.Rmd", output_format="html_document")'
```

The committed CSV tables make the report renderable from a clean
checkout without access to raw videos, a GPU, or ignored cluster
exports. Recollection requires the copied historical logs/bundles. R
package and session versions for this rendering are recorded below. The
HTML is a convenience rendering; the Rmd, tables, collection script,
reference code, and microbenchmark are the versioned analysis sources.

``` text
R version 4.4.0 (2024-04-24)
Platform: aarch64-apple-darwin20
Running under: macOS 27.0.1

Matrix products: default
BLAS:   /Library/Frameworks/R.framework/Versions/4.4-arm64/Resources/lib/libRblas.0.dylib
LAPACK: /Library/Frameworks/R.framework/Versions/4.4-arm64/Resources/lib/libRlapack.dylib;  LAPACK version 3.12.0

locale:
[1] C.UTF-8/C.UTF-8/C.UTF-8/C/C.UTF-8/C.UTF-8

time zone: Europe/Berlin
tzcode source: internal

attached base packages:
[1] stats     graphics  grDevices utils     datasets  methods   base

loaded via a namespace (and not attached):
 [1] compiler_4.4.0    fastmap_1.2.0     cli_3.6.6         tools_4.4.0
 [5] htmltools_0.5.8.1 yaml_2.3.10       rmarkdown_2.29    knitr_1.50
 [9] xfun_0.52         digest_0.6.37     rlang_1.3.0       evaluate_1.0.4
```
