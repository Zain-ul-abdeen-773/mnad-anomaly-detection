# MNAD-SA: Memory-Guided Video Anomaly Detection

> **Status (2026-12-12):** the complete eight-run, two-epoch Level A baseline
> matrix has been trained and evaluated on the local Ped2 and Avenue datasets.
> Extended ablations and ShanghaiTech remain not run.

## Abstract

This project trained memory and no-memory reconstruction and future-frame
prediction models for UCSD Ped2 and CUHK Avenue. Each baseline used two epochs,
seed 2020, and the included MNAD-SA evaluation protocol. The best training-loss
checkpoint reached frame-level AUCs of 93.76% (Ped2 prediction with memory),
90.16% (Ped2 prediction without memory), 85.63%/82.97% (Ped2 reconstruction
with/without memory), 85.47%/84.02% (Avenue prediction with/without memory),
and 81.86%/80.03% (Avenue reconstruction with/without memory). These are
short-budget results from this implementation; they do not establish
convergence or reproduce the paper's full schedule. Spatial, temporal,
robustness, and online-alert extensions remain unrun.

## 1. Introduction

Video anomaly detection is an unsupervised setting: normal behavior is available
for training, while anomalous events are rare and diverse. MNAD learns a compact
memory of normal visual patterns and uses prediction/reconstruction quality and
memory distance to score test frames. This benchmark implementation is also a
prototype for the group's FYP pipeline, where localized alert crops can be
passed to a later super-resolution stage.

## 2. Related work

Summarize convolutional reconstruction, future-frame prediction, memory
augmented autoencoders and MNAD after verifying each cited source. Do not cite
claims that were not checked against the paper.

## 3. Method

The implementation uses a convolutional encoder and decoder with a five-frame
window at 256×256 resolution. Prediction models encode four RGB context frames
and predict the fifth; reconstruction models encode and reconstruct a single
RGB frame. With memory enabled, the feature map is projected to 512-dimensional
queries and compared with ten learned memory items using soft assignments. The
decoder receives the memory readout. Training combines reconstruction error
with the configured compactness and separateness terms (0.1 each). At test
time, the frame score combines per-video min-max normalized inverse PSNR and
memory distance using lambda 0.6. The online path uses fixed normal-training
calibration and only commits memory updates when its regularized prediction
error passes the configured gamma gate. The memory-free counterpart uses
prediction/reconstruction error alone.

The generated architecture overview is `report/figures/architecture.png`.

## 4. Implementation and reproducibility

| Item | Value |
|---|---|
| Framework / version | PyTorch 2.5.1+cu121 |
| Hardware / GPU | NVIDIA GeForce RTX 4050 Laptop GPU; CUDA available |
| Seed | 2020 |
| Level A budget | 2 epochs per run |
| Level B budget | 20 epochs for the matched Ped2 prediction pair |
| Batch size | 4 unless a documented memory constraint requires a deviation |
| Training duration | Ped2: about 3.8-5.8 minutes/run; Avenue: about 22-28 minutes/run (see each `run_info.json`) |
| Code revision | `23420f7` |

List deviations from the paper based on `NOTES.md`; do not present unverified
assumptions as measurements.

## 5. Datasets and protocol

Ped2 contains 2,550 training frames in 16 videos and 2,010 test frames in 12
videos; its official label array has 2,010 entries. Avenue contains 15,328
training frames in 16 videos and 15,324 test frames in 21 videos; its official
MNAD label array has 15,324 entries. The arrays are binary and align by the
project's numeric video/frame ordering. The separate mask-derived Avenue labels
were not used for this baseline table. ShanghaiTech was not run: the supplied
split archive is missing parts `ae` and `ag`, and no extracted tree is present.
Training reads only the training split; evaluation reads only the testing split.
Prediction drops the first four ground-truth labels of each video because the
first four frames are context, not scored targets. PSNR and feature distance are
normalized per video before the frame-level AUC.

## 6. Baseline results

The Level A values below are this project's measured frame-level AUCs from
`results/<run_name>/metrics.json`; paper values are shown only as reference.
All runs used two epochs, seed 2020, and the matching config under `configs/`.
The one-epoch pilot is excluded. Level B was not run.

| Dataset | Variant | Memory | Paper AUC (%) | Ours Level A | Ours Level B | Run |
|---|---|---:|---:|---:|---:|---|
| Ped2 | Prediction | No | 94.3 (paper) | 90.16 | not run | `ped2_pred_nomem_e2_s2020` |
| Ped2 | Prediction | Yes | 97.0 (paper) | 93.76 | not run | `ped2_pred_mem_e2_s2020` |
| Ped2 | Reconstruction | No | 86.4 (paper) | 82.97 | not run | `ped2_recon_nomem_e2_s2020` |
| Ped2 | Reconstruction | Yes | 90.2 (paper) | 85.63 | not run | `ped2_recon_mem_e2_s2020` |
| Avenue | Prediction | No | 84.5 (paper) | 84.02 | not run | `avenue_pred_nomem_e2_s2020` |
| Avenue | Prediction | Yes | 88.5 (paper) | 85.47 | not run | `avenue_pred_mem_e2_s2020` |
| Avenue | Reconstruction | No | 80.6 (paper) | 80.03 | not run | `avenue_recon_nomem_e2_s2020` |
| Avenue | Reconstruction | Yes | 82.8 (paper) | 81.86 | not run | `avenue_recon_mem_e2_s2020` |

For each measured row, identify its `results/<run_name>/metrics.json` source.
Explain any gap against the paper honestly, including training budget,
framework, seed, data preparation and implementation differences.

In these matched two-epoch runs, the memory variants have higher frame AUC than
their no-memory counterparts on both datasets: gains are 3.60 and 2.66
percentage points for Ped2 prediction and reconstruction, and 1.45 and 1.83
points for Avenue. These short runs use training-loss checkpoints, not a
validation-selected epoch. On Avenue prediction, the memory model's frame AUC
is higher while its macro per-video AUC is lower (0.7964 versus 0.8064), so the
aggregate gain does not apply uniformly across videos.

### Required metric interpretation

| Output field | Reported meaning |
|---|---|
| `auc` | Frame-level ROC AUC over concatenated aligned test-video scores |
| `macro_auc` | Mean of defined per-video ROC AUC values; single-class videos are excluded |
| `per_video_auc` | ROC AUC for each video after its own score normalization |
| `auc_psnr_only` | Frame-level ROC AUC using the PSNR-only score |
| `auc_dist_only` | Frame-level ROC AUC using the memory-distance-only score |
| `fps`, `seconds_per_frame` | Evaluation throughput on the recorded device; not a deployment claim |

Preserve `null` values for undefined AUCs. State the number of scored videos
and frames, dataset/DVC revision, score mode, smoothing, memory-update policy,
seed, checkpoint, and run configuration with each result. The benchmark
evaluator does not emit PR-AUC, event recall, false-alarms/hour, or localization
IoU. The `alert_metrics` helper can calculate per-video event recall and
false-alarms/hour from supplied alert intervals and labels, but those values
must be generated and reported explicitly; they cannot be inferred from frame
AUC. Localization IoU requires ground-truth boxes, which these frame labels do
not provide.

| Dataset | Variant | Memory | Scored videos | Scored frames | `auc` | `macro_auc` | Per-video AUC source |
|---|---|---:|---:|---:|---:|---:|---|
| Ped2 | Prediction | No | 12 | 1,962 | 0.9016 | 0.9287 | `results/ped2_pred_nomem_e2_s2020/metrics.json` |
| Ped2 | Prediction | Yes | 12 | 1,962 | 0.9376 | 0.9756 | `results/ped2_pred_mem_e2_s2020/metrics.json` |
| Ped2 | Reconstruction | No | 12 | 2,010 | 0.8297 | 0.8214 | `results/ped2_recon_nomem_e2_s2020/metrics.json` |
| Ped2 | Reconstruction | Yes | 12 | 2,010 | 0.8563 | 0.8701 | `results/ped2_recon_mem_e2_s2020/metrics.json` |
| Avenue | Prediction | No | 21 | 15,240 | 0.8402 | 0.8064 | `results/avenue_pred_nomem_e2_s2020/metrics.json` |
| Avenue | Prediction | Yes | 21 | 15,240 | 0.8547 | 0.7964 | `results/avenue_pred_mem_e2_s2020/metrics.json` |
| Avenue | Reconstruction | No | 21 | 15,324 | 0.8003 | 0.7833 | `results/avenue_recon_nomem_e2_s2020/metrics.json` |
| Avenue | Reconstruction | Yes | 21 | 15,324 | 0.8186 | 0.7948 | `results/avenue_recon_mem_e2_s2020/metrics.json` |

## 7. Ablations

| Ablation | Controlled comparison | Primary measure | Result |
|---|---|---|---|
| A1 | Matched memory on/off baseline configurations, seed 2020 | Frame AUC | Measured in the Level A table; see the row pairs above. |
| A4 | Prespecified PSNR/distance score weights | AUC | not run |
| A5 | Test-time memory update off/on | AUC and per-video drift | not run |
| A8 | Multiple training seeds, same config | Mean/std AUC | not run |
| A9 | PSNR-only, distance-only, fused score | AUC | Measured in each memory model's `metrics.json`; Avenue prediction fusion is 0.8547 vs 0.8355 PSNR-only, while Ped2 prediction fusion is 0.9376 vs 0.9443 PSNR-only. |

Score-weight, update-policy and multi-seed ablations remain not run. A1 reuses
the baseline memory/no-memory config pairs; because the model input/decoder
channels and memory-loss terms change with the memory flag, interpret these as
the project's matched baseline comparison rather than a parameter-identical
intervention.

## 8. MNAD-SA extensions

### E1: spatial scoring

Hypothesis: worst-patch reconstruction quality and top-k feature distance may
retain a localized anomaly signal that whole-frame averages dilute. Defaults
are fixed before results: patch 32, stride 16, top-k fraction 0.10. Report the
pre-specified baseline and every sweep value; label test-set sweeps.

### E2: temporal smoothing

Compare offline Gaussian smoothing with causal EMA. Only the causal result is a
live-system estimate. **Results: not run.**

### E12: reconstruction/prediction ensemble

Align per-video scores after dropping the first four prediction-context frames,
then compare the equal-weight ensemble and 0.7/0.3 weighting with both
individual variants. **Results: not run.**

### E3 and E4

Include memory assignment/attention visualizations and the specified noise,
brightness, blur and JPEG stress tests. Captions describe observed evidence;
unverified explanations are explicitly hypotheses. **Results: not run.**

## 9. Online alerts and FYP components

Calibrate score ranges and threshold percentiles on normal-only training
footage. Report the price of causal calibration relative to per-video min-max,
persistence delay, event recall, false-alarm counts and normal hours, crop
localization metrics, and end-to-end speed. Benchmark-set FA/h is a noisy proxy.
Campus measurements are **pending data** unless consented footage is supplied.
Do not claim Jetson performance without a measured Jetson run.

## 10. Failure cases and limitations

Select at least six examples with a fixed, documented selection rule. Include
missed anomalies, lighting change, camera noise and harmless rare activity.
Every explanation not directly tested is marked as a hypothesis. Discuss
scene-specific training, short schedules, threshold calibration, label quality,
test-set sweeps and missing campus footage.

## 11. Conclusion

Under the two-epoch budget, prediction outperformed reconstruction on both
datasets, and the memory variants improved frame AUC in all four matched pairs.
The Avenue prediction memory variant's lower macro AUC shows that aggregate
frame-level improvements can hide per-video regressions. The results support
continuing with prediction and memory as promising baselines, but the schedule
is too short to claim convergence or full reproduction. Longer schedules,
additional seeds, mask-label sensitivity, causal alert calibration, robustness,
and local-scene footage remain necessary before carrying performance claims
into the FYP prototype.

## References and reproducibility appendix

- Park, H., Noh, J. and Ham, B. "Learning Memory-guided Normality for Anomaly
  Detection." CVPR 2020. arXiv:2003.13228.
- Add other sources only after verifying the cited work.
- Include generated run names, config files, commands and an
  `EXPERIMENT_LOG.md` summary. Never claim a command ran unless the log records
  its actual outcome.
