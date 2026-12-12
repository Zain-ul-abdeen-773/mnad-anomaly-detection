# Dataset EDA report

> **Status: run (2026-12-12).** Generated from the local Ped2 and Avenue frame
> trees and `data/frame_labels_*.npy` with seed 2020 and a 120-frame/video
> sample cap. The exact source files remain local and are not DVC-registered.

## Dataset inventory

| Dataset | Split | Videos | Frames | Frames/video (median, IQR) | Resolution(s) | Label source |
|---|---|---:|---:|---:|---|---|
| Ped2 | Train | 16 | 2,550 | 150 (150-180) | 240×360 grayscale (3-channel input) | not applicable |
| Ped2 | Test | 12 | 2,010 | 180 (150-180) | 240×360 grayscale (3-channel input) | MNAD frame labels |
| Avenue | Train | 16 | 15,328 | 1,058 (474-1,415) | 360×640 RGB | not applicable |
| Avenue | Test | 21 | 15,324 | 740 (426-1,007) | 360×640 RGB | MNAD frame labels |

Source: `dataset_summary.json` and `video_summary.csv`. Data is local and
unregistered; no DVC revision is available.

## Label quality and class balance

| Dataset | Normal frames | Abnormal frames | Abnormal prevalence | Videos with both classes | Event segments |
|---|---:|---:|---:|---:|---:|
| Ped2 | 362 | 1,648 | 81.99% | 8 of 12 | 12 |
| Avenue | 11,457 | 3,867 | 25.23% | 21 of 21 | 47 |

Ped2 has four fully abnormal test videos and eight with both labels. Avenue
has both classes in every video, but per-video prevalence varies from 8.99%
(video 15) to 90.14% (video 18). Prediction evaluation excludes the first four
labels per video, which accounts for 48 fewer Ped2 and 84 fewer Avenue scored
frames than the frame totals. These class balances make the per-video AUC
alongside the concatenated frame AUC important.

## Visual and signal distributions

| Evidence | Figure/table | Observation |
|---|---|---|
| Video duration and split imbalance | `01_frames_per_video.png` | Avenue clip lengths vary more (36-1,439 test frames); Ped2 test clips are 120-180 frames. |
| Per-video anomaly prevalence | `02_abnormal_prevalence.png` | Ped2 has four all-abnormal videos; Avenue prevalence is uneven across videos. |
| RGB intensity and luminance spread | `05_rgb_mean_distributions.png`, `06_brightness_trajectories.png`, `09_luminance_by_video.png` | Generated from deterministic samples; see `frame_sample_stats.csv` for measurements. |
| Normal/abnormal luminance contrast | `10_luminance_by_label.png` | Generated; descriptive comparison only. |
| Motion distribution and label association | `07_optical_flow_magnitude.png`, `11_motion_by_label.png` | Generated from 3,332 Ped2 and 4,275 Avenue sampled frame pairs; descriptive only. |
| Image size consistency | `12_source_resolutions.png` | Sampled frames are consistently 240×360 for Ped2 and 360×640 for Avenue. |
| Human visual quality check | `08_sampled_frames.png` | Montages inspected; frames decode and show consistent camera scenes. Ped2 source frames are grayscale; Avenue frames are color. |

All observations should state the sample cap, deterministic seed, image
conversion/resizing applied for summaries, and whether the feature is a
descriptive association rather than a causal result.

## Data-quality findings and decisions

| Check | Finding | Action |
|---|---|---|
| Train/test folder counts and frame totals | 16/12 videos, 2,550/2,010 frames (Ped2); 16/21 videos, 15,328/15,324 frames (Avenue) | Counts match `video_summary.csv`. |
| Numeric frame order and decode failures | EDA sampled ordered frame paths and decoded 7,672 sampled frames | No decode error was reported. |
| Label length, binary values, and video order | 2,010 Ped2 and 15,324 Avenue binary labels | Length matches concatenated numerically ordered test frames. |
| Resolution/color-channel consistency | One resolution per dataset; three channels reported | No sampled resolution/channel mismatch. |
| Abnormal frames visible in montage | Representative samples display the expected scenes | Montage review is a visual spot check, not an exhaustive label audit. |
| Brightness/motion outliers | Long-tailed optical-flow values exist in both datasets | Treat as descriptive outliers; no frames were removed. |
| Data license/access review | pending | verify before sharing artifacts |

## Reproducibility

- EDA command: `python -m scripts.run_eda --dataset all --seed 2020`
- Dataset registry version / DVC revision: not registered
- EDA code revision: `23420f7`
- Generated outputs: `reports/generated/eda/ped2/` and `reports/generated/eda/avenue/`
- Limitations: image statistics and optical flow use deterministic samples and are descriptive; they
  do not replace frame-level model evaluation or a manual review of labels.
