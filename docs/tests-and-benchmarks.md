# GLARE exporters: historical tests and benchmarks

This is a reference to existing evidence, not a report-generation workflow.
Job IDs identify archived `exports/` and Slurm records in the corresponding
repositories. Historical exports, evidence tables and old Git history are
preserved. Timings below describe processing, never recording playback rates.

## Scientific and automated checks

- **Pyfeat:** tests cover discovery, absolute frame indices, missing/multiple
  faces, tied scores, normalization against the frozen prior implementation,
  streaming bounds, GPU isolation, artifact integrity and release provenance.
  Cluster comparisons tested CPU/GPU differences, batch changes, repeats and
  participant concurrency. AU scores were not validated against manual FACS labels.
- **Timestamps:** tiny encoded videos and deterministic OCR substitutes test
  one row per decoded frame, observed precision, explicit OCR gaps, dates,
  rollover/backward clocks, same-frame retry consensus, persistent RGB light
  edges and exact event/frame joins. Real-clock checks included whole-second
  GLARE footage and millisecond clock/date footage. The original 2026-10-08
  record reported 20 passing automated tests; later suites expanded coverage.
- **Pylids:** tests cover paired-eye discovery, rotation/clipping, model/device
  settings, archive/QC consistency, fitting cutoffs, offline refitting and
  comparison of numeric/nonfinite patterns. Visual reviews used original
  pixels and saved keypoints/geometry. Structurally valid fits are not proof
  of anatomically correct measurements.

## Hardware and software

GPU measurements used Nyx `gpu-1`, four Quadro RTX 5000 GPUs (16 GiB each),
NVIDIA driver 570.124.06. GPU jobs reserve an exclusive node because Nyx
reported no GPU GRES configuration. Native thread caps are not CPU affinity.

| Exporter | Recorded scientific software baseline |
| --- | --- |
| Pyfeat | Py-Feat 2.0.3; Torch 2.11.0+cu128; torchvision 0.26.0+cu128; TorchCodec 0.11.1+cu128; Python 3.13.15; FFmpeg 7.1.5 |
| Timestamps | PaddleOCR 3.7.0; PaddlePaddle 3.3.1; NumPy 2.3.5; OpenCV-contrib 4.10.0.84; PP-OCRv6_medium_rec |
| Pylids | Pylids b16798461ff41499fedf03d15934b4d0d5193e16; DLC 3.0.0rc8; Torch 2.12.0+cu126; torchvision 0.27.0+cu126; Python 3.10; NumPy 1.26.4 |

Exact commits, lock hashes, models and image hashes are in archived manifests
and run summaries. Pylids' validated image SHA-256 is
`51b8084f1dccba32f8a6be8343a51ba478cdb93b353b277ff892981e9c63dd76`.
Renaming that image does not change its bytes. CUDA 13 images failed on the
570-series driver; those failures are not performance measurements.

## Pyfeat

| Test | Conditions | Actual result |
| --- | --- | --- |
| CPU/GPU smoke, 1141754/1141755 | Participant 300, 60 frames, both detectors, batch 8, 10 threads | 82.921 / 33.866 s; complete hashes/frame coverage. Maximum AU difference: v1 0.04993665, v2 0.00001851. |
| Batch screen, 1141764 | Same 600 frames, batches 8/16/32 | 85.043 / 80.480 / 79.577 s. Batch 32 offered little extra benefit. |
| Repeat, 1141765 | Alternating 8/16/8/16 | 85.494 / 80.308 / 85.607 / 80.484 s. Same-batch repeats exactly matched. Changing batch produced 15 v1 0↔1 flips; v2 maximum delta 0.00052629. These differences were accepted for GLARE, not established accuracy improvements. |
| Scaling, 1141805 | Participants 300–303, 2,000 frames each, batch 16, eight threads | Sequential 841.517 s; four GPUs 206.795 s: 4.07×. All 320,000 paired AU values exactly matched; sampled GPU peak 7,823 MiB, host RAM approximately 3 GiB/worker. |
| Full cohort, 1144092 | 24 participants, both models, v0.4.1 | Inspection records 48 bundles, 2,074,610 frames/model, 13.5089 h and maximum worker RAM 4.937 GiB. No logged errors. Missing-face rows and the single multiple-face frame were retained. |

Committed tables in `docs/benchmark-data/` retain detailed timing, resource,
score-difference and provenance evidence. The local seeded normalization
microbenchmark checked byte-identical CSV output against the frozen reference;
85,000 synthetic frames took median 0.3793 s versus 19.3217 s. This is only
normalization time, not an end-to-end inference speedup.

**Production:** both detectors, every frame, threshold 0.95, batch 16,
full-precision v2, four GPU workers and eight native threads each. Retain one
node/32 CPUs/24 h. Fix batch and device when comparing outputs.

## Timestamps

| Test | Conditions | Actual result |
| --- | --- | --- |
| MKL-DNN repeats, 1141284 | 4,096 frames, three off/on repeats | Median 875.28 s disabled versus 118.44 s enabled: 7.39×. |
| Enabled thread/batch screens, 1141408/1141747 | Threads 1/2/4/8; batches 16/32/64/128 | Eight threads and batch 128 were fastest among tested choices. Enabled CSV/QC outputs matched across those screens/repeats. Batch 128 improved over 16 by 5.2% with approximately twice the RAM. |
| Full-video validation, 1141749 | Participant 300, 77,201 frames | 4 h 29 min 37 s → 34 min 3 s (7.92×); peak process RAM 0.96 → 1.97 GiB. Timestamps, status/precision, lamp measurements and all 30 cycles matched. Confidence alone changed (maximum frame delta 0.0000925064); strict comparator returned `confidence_only`, not identical. |
| Initial cohort, 1144090 | 24 videos, 2,074,610 frames, v0.4.1 | 4 h 20 min 42 s; 89 malformed OCR gaps. Participant 315's first split onset was misclassified. Saved RGB replay corrected it without changing other participants' event indices. |
| Same-frame retry diagnostic | All 89 archived failed crops; local CPU, two threads, batch 32, MKL-DNN off | 89/89 recovered, including 18/18 offsets; 19.37 s excluding crop collection/model construction. All crops visually reviewed. This was not a new cohort run. |
| Corrected cohort, 1144249 | v0.4.2, four workers, eight threads, batch 128, MKL-DNN on | Saved summary: 24 fresh exports, zero errors, 2,074,610 frames in 15,783.366 s (4 h 23 min). QC: 89 recovered readings, zero remaining rejects/backward clocks, 30 onsets/30 offsets for every participant. |

The corrected cohort evidence is `exports/full-cohort-v0.4.2/` and its saved
batch summary. These observations are not independent ground truth for every
clock reading. Shared-recognizer retry agreement is not statistical independence.

**Production:** CPU, four workers, eight threads each, batch 128, MKL-DNN on
Nyx, existing clock/lamp ROIs, strict observed precision, current consensus
retries and split-edge startup inference. Retain one node/32 CPUs/32 GiB/24 h.
Portable local defaults keep MKL-DNN off; Linux speedups do not establish Mac
performance. Concurrency was operationally successful, not a measured optimum.

## Pylids

| Test | Conditions | Actual result |
| --- | --- | --- |
| Rebuilt-image smoke, 1146365/1146366 | Participant 300, 60 frames/eye, both models, batch 8, eight threads, seed 20261022 | CPU/GPU extraction 15.305/6.546 s (2.338×). All bundles audited. Maximum coordinate/geometry differences were small on this segment; they do not validate cohort accuracy. |
| Batch screen, 1146611 | 600 frames/eye, batches 8/16/32 | 27.532/30.195/29.586 s. Batch 8 was fastest and used least GPU memory. |
| Confirmation, 1146612 | 2,000 frames/eye, alternating 32/8/32/8 | 88.9194/83.1560/88.9193/82.7174 s; retain batch 8. |
| Scaling, 1147070 | Participants 300–303, 2,000 frames/eye, both models | Sequential 412.189 s; four GPUs 104.510 s: 3.944×. Fit-validity masks unchanged; not all numeric values were exactly identical. |
| Full participant, 1147073 | Participant 300; batch 8, eight threads, seed 20261022; historical pupil cutoff 0.4 | 735,702 eye frames in 13,715.55 s; Python peak 19.109 GiB; NPZ 2.111 GiB. Valid pupil fits: eye0 54.88%, eye1 43.59%. |
| Full concurrency, 1147298 | Participants 300–303, four GPUs, cutoff 0.3 | All 16 bundles audited; 2,863,202 eye frames in 14,634.14 s (4 h 04 min). Sampled aggregate process-tree RSS approximately 38 GiB; not Slurm MaxRSS. |
| Full cohort, 1148208 | 24 participants, same four-GPU/batch-8/thread-8/seed policy | 84,239.33 s (23 h 24 min). Launcher status **failed** for 314/322. Later metadata-only audit inventoried 96 bundles and documented two terminal sample omissions; it did not reverify all NPZ/source bytes. |

The controlled 60-frame eye1 cutoff comparison retained all keypoints and
replayed the same fitter: cutoffs 0.4/0.3/0.2 produced 33/45/52 fits; all seven
fully closed controls remained rejected. Lower thresholds could still create
incorrect fits. The researcher selected **0.3** after review; coverage alone is
not evidence of accuracy. Earlier tables remain historical 0.4 results.

Full participant repeat comparisons also showed that tiny neural differences
can amplify in ill-conditioned eyelid polynomial fits; large curve differences
were recorded despite small mean keypoint changes. Bitwise geometry repeatability
is not established. Do not silently change precision, fitting or rotation codecs.

Original-packet inspection confirmed ten damaged eye1 frames in 301/302.
These samples retained decoded images and sometimes high model confidence;
confidence cannot identify source corruption. Preserve rows and flag the
hash-matched known frames. This targeted inspection is not a complete scan.

For 314/eye1 and 322/eye0, the archived terminal packet investigation found
present, decodable final JPEGs excluded by MP4 edit lists. The approved export
update targets those complete source hashes: ignore the source edit list;
remux unrotated eye1 losslessly and keep eye0's existing rotation/encoding.
A small synthetic MP4 test reproduces the defect and verifies pixel-identical
recovery. Bounded original-file tail remuxes preserved the terminal JPEG payload
hashes for both affected sources. The complete candidate run below recovered both terminal rows; unexpected
row-count mismatches still fail.

**Production:** both eyes/models, existing eye0 180° rotation and CRF-20 H.264
preparation, batch 8, cutoff 0.3 (strict `>` and six points), four separate GPU
caches/workers, eight threads each, seed 20261022. Retain 32 CPUs/128 GiB/48 h.
No new model, fitting algorithm or corruption repair is introduced.

## Pre-release cohort audit: jobs 1148510 / 1148511 / 1148507

All three candidate runs completed for the same 24 participants. A full payload
check of local export copies verified 360 scientific-file SHA-256 values against
manifests, frame indices, shared timing and structural QC. This did not finish
an independent checksum reread of the slower dataset-volume copies.

| Exporter/job | Observed result | Elapsed |
| --- | --- | --- |
| Timestamps / 1148510 | 2,074,610 frame rows; zero OCR rejects, 89 recovered readings; 30 on/off cycles per participant | 4 h 23 min |
| Pyfeat / 1148511 | 48 bundles, 2,074,610 rows per detector; all source/frame grids match timestamps; 5,654 missing-face rows retained per detector | 13 h 39 min |
| Pylids / 1148507 | 96 numeric-only bundles; 16,613,543 eye-frame rows per feature; native timing/counts match; 314/eye1 has 340,109 frames and 322/eye0 has 197,038 | Not independently summarised |

Settings were the production settings above. Pylids structural valid-fit coverage
was 94.59% for eyelids and 79.47% for pupils overall; individual bundles fell to
47.11% and 52.29%, respectively. This is coverage, not anatomical validation.
Poorly conditioned eyelid polynomial-fit warnings remain a known limitation.

Targeted inspection of job 1148507's additional eye1 decoder-warning windows
confirmed 16 more damaged original JPEG packets, independently of inference:

| Participant/eye | Exact zero-based source frames |
| --- | --- |
| 311/eye1 | 9798, 140412 |
| 314/eye1 | 10791, 11774, 18626, 43373, 63877, 118347, 145360, 291973, 337991 |
| 319/eye1 | 6730 |
| 324/eye1 | 9739, 23945, 84246, 138963 |

The existing `benchmarks/inspect_decoder_warnings.py` scanned 2,115 packets in
bounded windows around logged progress counters. Packet PTS was aligned to
native eye timestamps within 50 microseconds; OpenCV 4.11.0's FFmpeg decoder
reproduced errors on all 16 exact packets, with libjpeg also reporting corrupt
JPEG markers on eight. File sizes/frame counts matched export metadata; these
four complete source videos were not rehashed on the network volume. The flags
use full source identities recorded in the candidate manifests, alongside the
previous ten confirmed frames in 301/302. This is not a complete corruption scan.
The damage's origin (recording or a later transfer) is not established. Flags
preserve all predictions and timestamps; no repair or scientific refit is applied.

Post-audit verification passed 85 Pylids tests, six Pyfeat production/launcher
tests and three timestamp submission tests. These include command replay with
no extra arguments and preservation of measurements around every flagged frame.

## Limits and evidence retention

No new full production run or tuning campaign was performed for repository
simplification. Unit/integration tests and bounded decoder/serialization checks
cannot establish anatomical accuracy or bitwise repeatability. Final runs
must verify inventory, source/output hashes, frame/timestamp coverage and QC.

Original benchmark JSON/CSV, exports, Slurm logs, diagnostic images and Git
history remain evidence. Older narrative/rendering files are superseded by this
reference. Missing Slurm MaxRSS and incomplete independent measurement-accuracy
validation remain explicit limitations, not inferred successful results.
