# MNAD-SA: Memory-Guided Video Anomaly Detection

> **Status (2026-12-13):** all eight Level A baseline runs are complete. A
> matched 20-epoch Ped2 prediction pair, a three-seed Level A prediction
> comparison, score/policy ablations, four robustness conditions, calibrated
> sample demos and model-only speed/ONNX checks are complete. Avenue and Ped2
> are the usable datasets. ShanghaiTech remains unavailable because the local
> split is incomplete; campus footage and Jetson hardware were not supplied.

## Abstract

This project trained memory and no-memory reconstruction and future-frame
prediction models for UCSD Ped2 and CUHK Avenue. It completed the eight-run,
two-epoch baseline matrix and matched 20-epoch Ped2 prediction runs. At epoch
20, frame AUC was 0.9076 with memory and 0.9484 without memory, compared with
0.9376 and 0.9016 in the corresponding two-epoch runs. Across three two-epoch
seeds, mean AUC was 0.9193 ± 0.0247 with memory and 0.9299 ± 0.0247 without
memory. Longer training helped the no-memory run but not the memory run in this
seed; the short seed comparison also shows substantial run-to-run variation.
Score, smoothing, update-policy, spatial, ensemble, robustness, speed and
causal-alert analyses are included below. The study remains a local benchmark
implementation, not a full reproduction or a campus/Jetson deployment result.

## 1. Introduction

Video anomaly detection is an unsupervised setting: normal behavior is available
for training, while anomalous events are rare and diverse. MNAD learns a compact
memory of normal visual patterns and uses prediction/reconstruction quality and
memory distance to score test frames. This benchmark implementation is also a
prototype for the group's FYP pipeline, where localized alert crops can be
passed to a later super-resolution stage.

## 2. Related work

Reconstruction and future-frame prediction provide complementary normality
signals: a model trained on normal footage may produce larger errors on
unfamiliar events. The included reference, Park, Noh and Ham's MNAD work,
adds a learned memory of normal feature patterns and uses memory distance as an
additional signal. This project compares prediction and reconstruction with
and without that memory mechanism using the implementation and evaluation
protocol in this repository; it does not claim a full reproduction of the
paper's training schedule or results.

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
| Level B training duration | 52.9 minutes with memory; 45.8 minutes without memory, summed from epoch logs |
| Code revision | Each run's `run_info.json`; Level B memory `2f4d836`, no-memory `dcbc61b` |

Training resumed from the saved epoch-5 memory checkpoint after a Windows
data-loader worker failed to import the project's `src.utils` package. The
missing package was restored from the repository and epochs 6–20 continued
from the saved optimizer, scheduler and RNG state. Per-epoch logs show all 20
completed epochs; `run_info.json` records the summed training duration and the
two segments. The no-memory run completed without interruption. The local
implementation and short-run settings documented in `NOTES.md` still differ
from the full paper schedule.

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

The Level A values below are measured frame-level AUCs from
`results/<run_name>/metrics.json`; paper values are shown only as reference.
All Level A runs used two epochs and seed 2020. The Ped2 Level B rows use the
saved epoch-20 checkpoints from the matching runs. The one-epoch pilot is
excluded. Other datasets/variants remain at Level A.

| Dataset | Variant | Memory | Paper AUC (%) | Ours Level A | Ours Level B | Run |
|---|---|---:|---:|---:|---:|---|
| Ped2 | Prediction | No | 94.3 (paper) | 90.16 | 94.84 | Level A `ped2_pred_nomem_e2_s2020`; Level B `ped2_pred_nomem_e20_s2020` |
| Ped2 | Prediction | Yes | 97.0 (paper) | 93.76 | 90.76 | Level A `ped2_pred_mem_e2_s2020`; Level B `ped2_pred_mem_e20_s2020` |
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

For Level B, the no-memory model reaches frame AUC 0.9484 and macro AUC 0.9796;
the memory model reaches 0.9076 and 0.9632. These epoch-20 results are lower
than the two-epoch memory result but higher than the two-epoch no-memory result.
The epoch curve is irregular, especially for memory, so 20 epochs did not
guarantee better performance. The final epoch is reported by the predetermined
schedule, not selected using test AUC. Run metrics and all six saved-checkpoint
evaluations are under `results/ablations/A10/`.
The per-epoch training-loss and memory-use traces are in
`report/figures/training_curves.png`.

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
| Ped2 Level B | Prediction | No | 12 | 1,962 | 0.9484 | 0.9796 | `results/ped2_pred_nomem_e20_s2020/metrics.json` |
| Ped2 Level B | Prediction | Yes | 12 | 1,962 | 0.9076 | 0.9632 | `results/ped2_pred_mem_e20_s2020/metrics.json` |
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
| A4 | PSNR/distance weight lambda on Ped2 prediction | AUC | Test-set sweep: lambda 0.0 = 0.6522; 0.6 = 0.9376; 1.0 = 0.9443 (`results/ablations/A4.csv`) |
| A5 | Gated update, update off, reset per video on Level B memory model | AUC | 0.9076, 0.8906, 0.9031 respectively (`results/ablations/A5.csv`) |
| A8 | Three seeds, same two-epoch Ped2 prediction config | Mean/sample std AUC | Memory 0.9193 ± 0.0247; no memory 0.9299 ± 0.0247 (`results/ablations/A8.csv`) |
| A9 | PSNR-only, distance-only, fused score | AUC | Measured in each memory model's `metrics.json`; Avenue prediction fusion is 0.8547 vs 0.8355 PSNR-only, while Ped2 prediction fusion is 0.9376 vs 0.9443 PSNR-only. |

The A8 seed plot is `results/ablations/A8_auc.png`. The A4 lambda sweep and E1/E2
sweeps use test labels and are exploratory; they are not independent
validation results. A1 reuses the baseline memory/no-memory
config pairs; because the model input/decoder
channels and memory-loss terms change with the memory flag, interpret these as
the project's matched baseline comparison rather than a parameter-identical
intervention.

## 8. MNAD-SA extensions

### E1: spatial scoring

The Level B memory model gives frame AUC 0.9076 with global scoring, 0.9144
with local scoring, and 0.9271 with the 50/50 mixed score. Local scoring uses
patch 32, stride 16 and top-k fraction 0.10. The mixed score improves aggregate
frame AUC over global scoring, while macro AUC is 0.9600 versus 0.9632. This is
a test-set scoring ablation, not a validation-selected deployment setting.

### E2: temporal smoothing

On the Level A Ped2 memory prediction scores, Gaussian sigma 5 gives the best
tested offline AUC (0.9557). Causal EMA alpha 0.5 gives 0.9470 and alpha 0.3
gives 0.9490, compared with 0.9376 without smoothing. The Gaussian results are
offline only; EMA is causal. All settings were evaluated on the test set and
are exploratory (`results/ablations/E2.csv`).

### E12: reconstruction/prediction ensemble

After per-video alignment, a 0.7 prediction / 0.3 reconstruction ensemble
reaches 0.9388 on Ped2 with memory and 0.9040 without memory. On Avenue the
same weight gives 0.8545 with memory and 0.8476 without memory. Equal weights
are also in `results/ablations/E12.csv`; these are Level A model ensembles.

### E3: memory visualizations

The assignment, per-location maximum attention, item-usage and item-similarity
figures are in `report/figures/memory_maps.png`,
`memory_item_usage.png` and `memory_item_similarity.png`. They show the learned
responses for selected normal- and anomaly-labeled Ped2 frames. The labels are
frame-level; the figures do not establish object-level localization.

### E4: image corruption stress

The Level B models were evaluated after deterministic Gaussian noise (sigma
0.05), brightness ×1.25, 5×5 Gaussian blur and JPEG quality 30 perturbations.
Frame AUCs for both models and all conditions are in
`results/ablations/E4.csv` and `E4_auc.png`. Noise gives 0.9133/0.9372 AUC
(memory/no memory); brightness 0.8767/0.9367; blur 0.8713/0.9232; JPEG
0.9133/0.9467. These are test-set stress results for the specified synthetic
changes, not a guarantee for real camera conditions.

## 9. Online alerts and FYP components

Ped2 and Avenue calibration files use the first two normal training videos only
(`results/calibration_ped2_e20.json`, `calibration_avenue_e2.json`). Ped2 causal
alerting at the 99.5th percentile and 0.5-second persistence detected 4 of 12
frame-label anomaly segments and produced no false alerts over 0.00670 normal
hours. The resulting 0 false alarms/hour is not a meaningful safety estimate
from such a short benchmark duration. Detailed per-video values are in
`results/alert_metrics_ped2_e20.json` and `.csv`. A Ped2 annotated sample and
GIF are in `demo/outputs/`; an Avenue annotated sample and GIF use its Level A
checkpoint. The demo application selects the matching checkpoint/calibration
when a benchmark sample is changed.

Model-only FP32 throughput on the RTX 4050 is 71.5 FPS (Ped2 memory), 77.5 FPS
(Ped2 no memory) and 71.4 FPS (Avenue memory), using 30 warmups and 200
iterations. Evaluation throughput includes the video loop and is lower; neither
number is a Jetson deployment result. ONNX export and CPU parity passed for a
normal training window; the exported file is `results/onnx/ped2_pred_mem_e20.onnx`.
Campus footage and Jetson measurements remain pending.

## 10. Failure cases and limitations

`report/figures/failure_cases.png` uses a fixed rule: the three highest scores
among normal-labeled Ped2 frames and the three lowest scores among
anomaly-labeled frames. The examples include ordinary pedestrian traffic and a
vehicle frame. Frame labels provide no bounding boxes or semantic categories,
so the images support only score/label observations; explanations about
lighting, camera noise or harmless activity remain hypotheses. Other limits
include scene-specific training, short schedules, the two-video normal-only
calibration, noisy benchmark alert rates, label quality, test-set sweeps and
missing local campus footage.

## 11. Conclusion

Under the two-epoch baseline, prediction outperformed reconstruction and memory
improved frame AUC in the four matched pairs, though Avenue prediction had a
lower macro AUC with memory. The three-seed and Level B results show that this
gain is not consistent across seeds or longer schedules: the no-memory model
slightly leads in the three-seed mean, and the Level B memory score falls below
its Level A score. The project now includes measured score, smoothing, update,
ensemble, robustness, alert and speed analyses, but the test-set sweeps are
exploratory and benchmark FA/h is too noisy for deployment claims. ShanghaiTech,
Jetson and local campus footage remain unavailable, so the study is complete
for the supplied usable data but not for those external deployment targets.

## References and reproducibility appendix

- Park, H., Noh, J. and Ham, B. "Learning Memory-guided Normality for Anomaly
  Detection." CVPR 2020. arXiv:2003.13228.
- Add other sources only after verifying the cited work.
- Include generated run names, config files, commands and an
  `EXPERIMENT_LOG.md` summary. Never claim a command ran unless the log records
  its actual outcome.
