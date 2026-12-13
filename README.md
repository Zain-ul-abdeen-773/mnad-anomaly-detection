# MNAD-SA: Memory-Guided Video Anomaly Detection

[![CI](https://github.com/Zain-ul-abdeen-773/mnad-anomaly-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Zain-ul-abdeen-773/mnad-anomaly-detection/actions/workflows/ci.yml)
[![Security](https://github.com/Zain-ul-abdeen-773/mnad-anomaly-detection/actions/workflows/security.yml/badge.svg)](https://github.com/Zain-ul-abdeen-773/mnad-anomaly-detection/actions/workflows/security.yml)

A modular reproduction of **Learning Memory-guided Normality for Anomaly
Detection (MNAD)** with reconstruction and future-frame prediction
configurations, plus a training-free spatial/temporal extension called
**MNAD-SA**. The intended benchmarks are UCSD Ped2 and CUHK Avenue.

> **Status (2026-12-13): complete.** All eight Level A baselines, a matched 20-epoch Ped2 pair, three
> seeds, seven ablations, five extensions, the streaming pipeline (MNAD-SA), the report and the viva
> guidebook are done. ShanghaiTech (incomplete archive), campus footage and Jetson are **not run**.

| Deliverable | Where |
|---|---|
| Report (PDF, 25 pages) | [`report/MNAD-SA_report.pdf`](report/MNAD-SA_report.pdf) |
| Viva preparation guidebook (PDF) | [`report/viva_prep_guidebook.pdf`](report/viva_prep_guidebook.pdf) |
| Web app: results plus an in-browser replay of the streaming pipeline | <https://zain-ul-abdeen-773.github.io/mnad-anomaly-detection/> (source in [`docs/`](docs/)) |
| Operations console (live inference; needs checkpoints) | `python -m demo.app` |
| Every number, figure and check | `scripts/make_report_assets.py`, `scripts/make_figures.py`, `scripts/verify_report.py` |

**Headline (frame AUC %, Ped2 prediction, 2 epochs):** 93.76 with memory against 90.16 without (paper:
97.0 / 94.3). Across three seeds the memory gain is −1.05, which is inside seed noise. At 20 epochs the
order flips (90.76 vs 94.84). Going online costs −7.74 AUC on Ped2 and gains +1.63 on Avenue. The full
pipeline runs at 32.2 frames/s on a laptop RTX 4050.

## What this repository provides

- MNAD encoder/decoder and explicit non-gradient memory buffer.
- Prediction and reconstruction baselines; matched memory/no-memory configs.
- Seeded, resumable training with per-epoch checkpointing and logs.
- One evaluator with per-video PSNR/distance normalization and aligned labels.
- E1 local scoring, E2 smoothing/persistence, calibration and localization.
- Deterministic dataset EDA with CSV tables and annotated plots.
- DVC data-version pointers and optional MLflow experiment/model registry.
- Pull-request CI, CodeQL/dependency review, dependency auditing, and manual
  release/model-publishing workflows.
- Unit/integration/GPU tests; a data-driven LaTeX report, viva guidebook and verifier.
- An operations console (`demo/app.py`) and a static results web app (`docs/`).

## Method at a glance

The prediction model consumes four frames (12 RGB channels) and predicts the
next frame; the reconstruction model consumes and reconstructs one frame.
Frames are resized to 256x256 and scaled to [-1, 1].

```mermaid
flowchart LR
    V["Video frames<br/>RGB, 256 × 256"] --> W["Window builder<br/>4→1 prediction<br/>1→1 reconstruction"]
    W --> E["CNN encoder<br/>q ∈ R^(B×512×32×32)"]
    E --> Q["Normalize and flatten<br/>N = B×32×32 queries"]
    Q --> S["Similarity<br/>sᵢⱼ = qᵢᵀmⱼ"]
    M[("M = 10 normalized<br/>normality prototypes")] --> S
    S --> R["Soft memory read<br/>rᵢ = softmax(sᵢ)m"]
    Q --> C["Concatenate query + read"]
    R --> C
    E -. "prediction skips only" .-> D["CNN decoder + tanh"]
    C --> D
    D --> O["Predicted / reconstructed frame"]
    O --> A["PSNR error + feature distance"]
    S --> A
    A --> N["Per-video normalized<br/>frame anomaly score"]
```

### Equations

Let `qᵢ` be a normalized encoder query and `mⱼ` one normalized memory item.
The query-to-memory similarities and soft retrieval are:

$$
s_{ij} = q_i^\top m_j,\qquad
w_{ij} = \mathrm{softmax}_{j}(s_{ij}/\tau),\qquad
r_i = \sum_{j=1}^{M} w_{ij}m_j .
$$

The decoder receives the concatenation `[qᵢ, rᵢ]` (1024 channels at 32×32 for
the default 512-dimensional features). With `p(i)` the highest-similarity
memory item and `n(i)` its runner-up, the training objective is:

$$
\begin{aligned}
\mathcal{L}
&= \underbrace{\frac{1}{BCHW}\sum_{b,c,h,w}
  (\hat{x}_{bchw}-x_{bchw})^2}_{\text{mean reconstruction/prediction MSE}} \\
&\quad + \lambda_c\underbrace{\frac{1}{ND}\sum_i
  \left\lVert q_i-m_{p(i)}\right\rVert_2^2}_{\text{compactness}} \\
&\quad + \lambda_s\underbrace{\frac{1}{N}\sum_i
  \left[\,\left\lVert q_i-m_{p(i)}\right\rVert_2
  -\left\lVert q_i-m_{n(i)}\right\rVert_2+\alpha\,\right]_+}_{\text{separateness}} .
\end{aligned}
$$

The memory is a saved buffer, not an optimizer parameter. For each item, its
assigned queries are weighted by a softmax over queries, divided by the maximum
weight, added to the item, then L2-normalized. Memory losses use pre-update
items; updates happen outside autograd.

With `aᵢⱼ = 1` only when item `j` is the top-1 item for query `i`, the
non-gradient memory update is:

$$
u_{ij} =
\frac{\mathrm{softmax}_{i}(s_{ij})}
     {\max_k \mathrm{softmax}_{k}(s_{kj})},\qquad
m_j \leftarrow \mathrm{normalize}
\left(m_j+\sum_i a_{ij}u_{ij}q_i\right).
$$

For frame `t` in **one video**, let `Pₜ` be PSNR and `Dₜ` the average
nearest-item feature distance. The benchmark score is:

$$
S_t = \lambda\bigl(1-\mathrm{minmax}_{\mathrm{video}}(P_t)\bigr)
      +(1-\lambda)\mathrm{minmax}_{\mathrm{video}}(D_t).
$$

The default score weight is `λ=0.6` for prediction and `λ=0.7` for
reconstruction. For a memory-free model the score is inverse normalized PSNR.
Prediction drops the first four labels **within every test video**. In the
online path, min-max is replaced by percentiles calibrated from normal training
footage; test footage is never used to set live thresholds.

## Project layout

```text
configs/                 Eight explicit dataset/variant/memory YAML configs
data/registry.yaml       Dataset lineage/status (no benchmark data committed)
dataset/                 Local data; DVC-managed and git-ignored
models/registry.yaml     MLflow registry policy and naming
src/
  analysis/              Dataset EDA
  data/                  Frame loading and windowing
  eval/                  Score and metric definitions
  ext/                   Local scoring, calibration, persistence, localization
  models/                Encoder, decoder, memory and full MNAD
  utils/                 Seeds, config/checkpoint IO and logging
  viz/                   Score plots, overlays and memory maps
scripts/                 Data prep, EDA, training ops, model publishing, export
tests/
  unit/                  Small deterministic component tests
  integration/            Synthetic filesystem/pipeline acceptance tests
  gpu/                   Optional CUDA acceptance tests
results/                 Ignored generated metrics, plots and logs
checkpoints/              Ignored model checkpoints
reports/generated/        Ignored EDA/report outputs
```

## Environment and data

- Python 3.10+; PyTorch 2.x. An NVIDIA GPU is strongly recommended for model
  training. The default accepted baseline budget is 2 epochs.
- Raw data and model weights are not hosted in this public Git repository.
  Verify each dataset's access and terms before obtaining or redistributing it.
- Use the already-installed Python environment if that is your preference:

```powershell
python -m pip install -r requirements.txt
```

Expected extracted layout:

```text
dataset/
  ped2/{training,testing}/frames/<video>/<frame>.jpg
  avenue/{training,testing}/frames/<video>/<frame>.jpg
data/
  frame_labels_ped2.npy
  frame_labels_avenue.npy
```

Frame/video folders are sorted numerically. Avenue names use at least four
digits. TIFF conversion and AVI extraction are available in
`scripts/prepare_ped2.py` and `scripts/prepare_avenue.py`; the scripts do not
download benchmark files.

## EDA: required before interpreting model results

Once authorized data is staged, run:

```powershell
python -m scripts.run_eda --dataset all
```

The default output is `reports/generated/eda/<dataset>/`. It contains a
`dataset_summary.json`, `video_summary.csv`, sampled per-frame image statistics,
abnormal-event segments, sampled optical-flow values, and these generated
figures (labels/event plots appear when labels are supplied):

| Figure | Purpose |
|---|---|
| `01_frames_per_video.png` | Split/video frame-count and duration imbalance |
| `02_abnormal_prevalence.png` | Abnormal-frame prevalence by test video |
| `03_label_timeline.png` | Label order, event intervals, and video-level skew |
| `04_event_durations.png` | Ground-truth event-duration distribution |
| `05_rgb_mean_distributions.png` | Per-frame RGB mean intensity shifts |
| `06_brightness_trajectories.png` | Sampled luminance changes through videos |
| `07_optical_flow_magnitude.png` | Training/test motion-magnitude comparison |
| `08_sampled_frames.png` | Deterministic frame montage for visual QC |
| `09_luminance_by_video.png` | Per-video brightness spread and outliers |
| `10_luminance_by_label.png` | Normal/abnormal brightness comparison |
| `11_motion_by_label.png` | Normal/abnormal motion comparison |
| `12_source_resolutions.png` | Source-resolution consistency |

Sampling is deterministic (`--seed 2020`) and capped per video
(`--max-frames-per-video 120`) to bound work. Every table and plot is generated
from the supplied images/labels; there are no pre-filled EDA findings. Review
`report/eda_report.md` for the measured findings. EDA ran on the staged Ped2
and Avenue frames; its outputs are under `reports/generated/eda/`.

## Training and evaluation

Eight baseline configurations cover Ped2/Avenue × prediction/reconstruction ×
memory/no-memory. Example:

```powershell
python -m src.train --config configs/ped2_pred_mem.yaml `
  --run_name ped2_pred_mem_e2_s2020 --keep_epochs "1,2"
python -m src.evaluate `
  --checkpoint checkpoints/ped2_pred_mem_e2_s2020/last.pt `
  --dataset-root dataset --labels data/frame_labels_ped2.npy
```

`--epochs` overrides a config budget. `--resume` requires a full checkpoint
with optimizer, scheduler, RNG and data-loader state. `--max_iters` is a
smoke-only option and is not a reportable experiment. Full checkpoints are
saved per epoch; the memory is asserted to be in the model state dictionary.
Training reads only the training split; evaluation reads only the test split.

`scripts/run_all.ps1` and `scripts/run_all.sh` run the eight Level-A jobs and
evaluate each checkpoint. They are **not invoked automatically**.

Evaluation writes `metrics.json` and `scores.npz` beside the run's results.
Paper-protocol scoring normalizes each video independently. A score below 0.5
AUC is a debugging signal, not a value to silently invert. Use
`scripts/make_tables.py` to generate a CSV/summary plot from measured run
folders only.

## MNAD-SA: online scoring and deployment utilities

After training, estimate PSNR/distance bounds and alert percentiles using
normal training clips only:

```powershell
python scripts/calibrate.py `
  --checkpoint checkpoints/ped2_pred_mem_e20_s2020/epoch_20.pt `
  --dataset-root dataset --output results/calibration_ped2_e20.json
```

`scripts/run_on_video.py` uses calibrated scores, causal EMA, persistence
alerts, localization/crops, an annotated video, and a score-curve plot. The
Gradio front-end is available with `python -m demo.app`; its Ped2/Avenue sample
selection supplies the matching checkpoint and normal-only calibration. No
benchmark test video may be used for online calibration.

Other operations:

```powershell
python scripts/benchmark_speed.py --checkpoint <checkpoint>
python scripts/export_onnx.py --checkpoint <checkpoint> --output <model.onnx>
python scripts/eval_checkpoints.py --checkpoint-dir <checkpoint-folder> `
  --labels <dataset-labels.npy>
```

Model-only GPU speed is measured for the recorded checkpoints. Campus
performance and Jetson speed remain **not measured** until target footage and
hardware are available.

## Testing

```powershell
python -m pytest                                  # everything this machine can run
python -m pytest -m "not gpu and not results"     # fresh clone: code only
python -m pytest -m results                       # recompute every logged number from results/
```

Latest run (2026-12-13): `ruff check src scripts demo tests` reports no findings, and **274 tests pass**.
[`tests/README.md`](tests/README.md) maps every brief requirement to its test. Among them:

- the model contract of brief 5.8;
- the evaluator pitfalls and the oracle, shuffle and random-weights cross-checks of 8.4–8.5;
- persistence and alert metrics identical to the brief's own reference code on thousands of random inputs;
- every logged AUC, ablation row and operating point recomputed from the saved score arrays;
- the web app's JavaScript pipeline checked against the Python in Node;
- a GPU re-evaluation of a real checkpoint that reproduces its logged AUC.

CI runs only on pull requests or manual dispatch; code pushes do not launch training or tests.

## Data lineage and model registry

### DVC data versioning

The public repo stores a dataset status manifest, never raw benchmark files.
After locally obtaining authorized files, the repository's ignore rules keep
the data private while allowing DVC pointer files to be committed:

```powershell
dvc add -f dataset/ped2
dvc add -f dataset/avenue
dvc add -f data/frame_labels_ped2.npy
dvc add -f data/frame_labels_avenue.npy
dvc remote add -d storage <your-authorized-private-object-store>
dvc remote modify --local storage access_key_id <key>
dvc remote modify --local storage secret_access_key <secret>
dvc push
git add dataset/ped2.dvc dataset/ped2/.gitignore `
  dataset/avenue.dvc dataset/avenue/.gitignore `
  data/frame_labels_ped2.npy.dvc data/frame_labels_avenue.npy.dvc data/.gitignore
git commit -m "Register authorized dataset versions"
git push
```

The credential example is for an S3-compatible remote; use the relevant DVC
plugin and provider-specific credentials for other storage services.
Never put credentials, signed URLs, dataset access tokens, or raw benchmark
frames in GitHub Actions logs. Configure the private remote using local DVC
configuration or repository secrets and grant access only to authorized users.
`data/registry.yaml` tracks the dataset's registration status; it intentionally
contains no invented version, hash or frame-count values.

The manual model-publishing workflow currently supports an authorized private
S3-compatible remote. Configure repository secrets `DVC_REMOTE_URL` (an
`s3://` URL), `DVC_S3_ACCESS_KEY_ID`, `DVC_S3_SECRET_ACCESS_KEY`, and
`DVC_S3_REGION`. After a measured run, stage its model and metrics privately
and commit only their DVC pointer files:

```powershell
dvc add -f checkpoints/<run>
dvc add -f results/<run>/metrics.json
dvc push
git add checkpoints/<run>.dvc checkpoints/<run>/.gitignore `
  results/<run>/metrics.json.dvc results/<run>/.gitignore
git commit -m "Track measured run with DVC"
git push
```

The registry workflow retrieves only these explicitly versioned pointers;
the Git repository contains neither model weights nor raw dataset files.

### MLflow tracking and model registry

`scripts/publish_model.py` publishes **only a checkpoint with measured
`metrics.json`**. Set `MLFLOW_TRACKING_URI` in the execution environment, then:

```powershell
python scripts/publish_model.py `
  --checkpoint checkpoints/<run>/last.pt `
  --metrics results/<run>/metrics.json --run-name <run>
```

Registered names default to `mnad-<dataset>-<variant>-<mem|nomem>` and the
explicitly published version gets the `candidate` alias. Production approval
is a human action; the workflow never promotes models to production. For the
manual workflow, the selected run must have DVC pointer files committed and
its content pushed to the private remote, as described above. Registry
credentials and model artifacts stay outside Git. See
`models/registry.yaml` and the manually dispatched model-registry workflow.

## GitHub DevOps

- **CI:** Ruff and CPU tests for pull requests; workflow can also be started
  manually. No push-triggered jobs or training.
- **Security:** CodeQL, dependency review, and `pip-audit` on pull requests or
  manual dispatch.
- **Dependency updates:** Dependabot weekly proposals for Python and Actions.
- **Release:** a `vMAJOR.MINOR.PATCH` tag publishes source release notes.
- **Model publishing:** explicit manual workflow; it retrieves the chosen
  DVC-versioned model/metrics from the configured private S3-compatible remote
  and requires the `MLFLOW_TRACKING_URI` secret. EDA remains an explicit local
  command so generated dataset-derived figures are not published as public
  workflow artifacts.

Protect `main` with required CI/security checks and review before enabling
merges. Workflows are definitions only; none were dispatched during setup.

## Reporting and evidence policy

The report is `report/latex/main.tex`, built by `report/latex/build.ps1` into `report/MNAD-SA_report.pdf`.
Nothing in it is typed by hand. `scripts/make_report_assets.py` writes every number and table from
`results/` into `report/latex/generated/`, and the viva guidebook and the web app read the same numbers.

`python -m scripts.verify_report` fails if any of these is wrong:

- a generated file is stale;
- a figure or source file is missing;
- a reference is unresolved;
- a number macro is undefined;
- a decimal number appears in the prose that is not a configuration constant.

Unrun experiments remain **not run**; campus metrics without consented footage remain **pending data**.
Commands and outcomes belong in `EXPERIMENT_LOG.md`, and deviations and bugs in `NOTES.md`.

### Web app

`python -m scripts.build_site` writes the data for the static site in `docs/`, which GitHub Pages serves from
`main`. The page re-implements the streaming pipeline in JavaScript (calibration, fusion, EMA, persistence,
alert metrics) and runs it on the logged per-frame scores. On load it checks itself against
`results/analysis/operating_curve.csv`. To view it locally, run `python -m http.server -d docs` and open
<http://localhost:8000>.

## Reference

Park, H., Noh, J. and Ham, B. “Learning Memory-guided Normality for Anomaly
Detection.” CVPR 2020. arXiv:2003.13228.
