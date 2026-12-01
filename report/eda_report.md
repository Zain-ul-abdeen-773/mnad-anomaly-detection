# Dataset EDA report

> **Status: not run.** The dataset files are not in this workspace. Populate
> this report only from `reports/generated/eda/<dataset>/` after the authorized
> data is staged and `scripts/run_eda.py` is run.

## Dataset inventory

| Dataset | Split | Videos | Frames | Frames/video (median, IQR) | Resolution(s) | Label source |
|---|---|---:|---:|---:|---|---|
| Ped2 | Train | not run | not run | not run | not run | not applicable |
| Ped2 | Test | not run | not run | not run | not run | official labels pending |
| Avenue | Train | not run | not run | not run | not run | not applicable |
| Avenue | Test | not run | not run | not run | not run | official labels pending |

Source: `dataset_summary.json` and `video_summary.csv`. Cite the exact analyzed
dataset version and DVC revision after registering the data.

## Label quality and class balance

| Dataset | Normal frames | Abnormal frames | Abnormal prevalence | Videos with both classes | Event segments |
|---|---:|---:|---:|---:|---:|
| Ped2 | not run | not run | not run | not run | not run |
| Avenue | not run | not run | not run | not run | not run |

Review `03_label_timeline.png` for concatenation/order errors and
`04_event_durations.png` for segment statistics. Check each label count
against the sorted test-video frame total before training/evaluation.

## Visual and signal distributions

| Evidence | Figure/table | Observation |
|---|---|---|
| Video duration and split imbalance | `01_frames_per_video.png` | not run |
| Per-video anomaly prevalence | `02_abnormal_prevalence.png` | not run |
| RGB intensity and luminance spread | `05_rgb_mean_distributions.png`, `06_brightness_trajectories.png`, `09_luminance_by_video.png` | not run |
| Normal/abnormal luminance contrast | `10_luminance_by_label.png` | not run |
| Motion distribution and label association | `07_optical_flow_magnitude.png`, `11_motion_by_label.png` | not run |
| Image size consistency | `12_source_resolutions.png` | not run |
| Human visual quality check | `08_sampled_frames.png` | not run |

All observations should state the sample cap, deterministic seed, image
conversion/resizing applied for summaries, and whether the feature is a
descriptive association rather than a causal result.

## Data-quality findings and decisions

| Check | Finding | Action |
|---|---|---|
| Train/test folder counts and frame totals | not run | not run |
| Numeric frame order and decode failures | not run | not run |
| Label length, binary values, and video order | not run | not run |
| Resolution/color-channel consistency | not run | not run |
| Abnormal frames visible in montage | not run | not run |
| Brightness/motion outliers | not run | not run |
| Data license/access review | pending | verify before sharing artifacts |

## Reproducibility

- EDA command: not run
- Dataset registry version / DVC revision: not registered
- EDA code revision: not recorded
- Generated outputs: pending data
- Limitations: sampled image statistics and optical flow are descriptive; they
  do not replace frame-level model evaluation or a manual review of labels.
