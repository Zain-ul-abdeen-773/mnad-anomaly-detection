# MNAD-SA: Memory-Guided Video Anomaly Detection

[![CI](https://github.com/Zain-ul-abdeen-773/mnad-anomaly-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Zain-ul-abdeen-773/mnad-anomaly-detection/actions/workflows/ci.yml)
[![Security](https://github.com/Zain-ul-abdeen-773/mnad-anomaly-detection/actions/workflows/security.yml/badge.svg)](https://github.com/Zain-ul-abdeen-773/mnad-anomaly-detection/actions/workflows/security.yml)

A modular reproduction of **Learning Memory-guided Normality for Anomaly
Detection (MNAD)** with reconstruction and future-frame prediction
configurations, plus a training-free spatial/temporal extension called
**MNAD-SA**. The intended benchmarks are UCSD Ped2 and CUHK Avenue.

> **Status (2026-12-15): complete.** All 27 training runs (the eight Level A baselines, the 20- and 60-epoch
> Ped2 pairs, three seeds and the retrained ablations), ten ablations, six extensions, the streaming pipeline
> (MNAD-SA), the technical report and the viva book are done. ShanghaiTech (incomplete archive), campus footage and Jetson are **not run**.

| Deliverable | Where |
|---|---|
| Technical report (PDF) | [`report/MNAD-SA_report.pdf`](report/MNAD-SA_report.pdf) |
| Viva book, from the basics (PDF) | [`report/viva_prep_guidebook.pdf`](report/viva_prep_guidebook.pdf) |
| Web app: the trained model running in the browser, a replay of every test video, and the full analysis | <https://zain-ul-abdeen-773.github.io/mnad-anomaly-detection/> (source in [`web/`](web/)) |
| Earlier static site, kept as a backup | `/legacy/` on the same site (source in [`docs/`](docs/)) |
| **Live demo on this PC** (web app, models run in the browser, no internet needed) | double-click `start_demo.bat`, or `.\start_demo.ps1`: opens the demo page, which runs the Ped2 test clip by itself; clips for *Your own video* are in `uploads/` (made by `python -m scripts.make_upload_clips`) |
| Operations console (live inference; needs checkpoints; backup) | `python -m demo.app` |
| Every number, figure and check | `scripts/make_report_assets.py`, `scripts/make_figures.py`, `scripts/verify_report.py` |

**Headline (frame AUC %, Ped2 prediction, 2 epochs):** 93.76 with memory against 90.16 without (paper:
97.0 / 94.3). Across three seeds the memory gain is −1.05, which is inside seed noise. At 20 epochs the
order flips (90.76 vs 94.84). At the paper's 60 epochs the two end level: 94.78 with memory, 94.84 without, so the
no-memory model reaches the paper's 94.3 but the memory model stays short of its 97.0. Going online costs −7.74 AUC on Ped2 and gains +1.63 on Avenue. The full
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
- A React web app (`web/`), with the earlier static site (`docs/`) and the Gradio console (`demo/app.py`) kept as backups.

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

`scripts/run_extra_experiments.sh` runs the retraining ablations and extensions one
after another on one GPU, skipping any step whose output exists: A2 (memory size
M = 5/20/50), A3 (memory-loss weights 0/0.01/1), A6 (read temperature 0.5/0.1),
reconstruction at learning rate 2e-4, E13 (training with brightness and noise
augmentation, `src/ext/augment.py`), the full E4 corruption grid, and A10 (one
60-epoch run per memory setting). The configurations are in `configs/ablations/`;
each differs from its paper configuration only in the setting it names, which a
test checks. `python -m scripts.collect_retraining_ablations` gathers the results
into `results/ablations/A2.csv`, `A3.csv`, `A6.csv`, `recon_lr.csv` and `E13.csv`.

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

Deeper analyses of the logged scores, and the figures drawn from them:

```powershell
python -m scripts.deep_analysis            # video bootstrap, dense operating curve, persistence claim,
                                           # detection latency, Avenue label sensitivity
python -m scripts.localisation_eval --dataset ped2     # boxes against the pixel masks (also: avenue)
python -m scripts.memory_interpretability core   # E3: item assignment, read weights, query space
python -m scripts.memory_interpretability ablations  # item usage of the A2/A3/A6 models
python -m scripts.make_figures             # every report figure, including make_analysis_figures
```

`demo/fallback_ped2.gif` and `demo/fallback_avenue.gif` are pre-recorded runs of the
demo, kept in case no GPU is available on presentation day (brief 13.3).

Model-only GPU speed is measured for the recorded checkpoints. Campus
performance and Jetson speed remain **not measured** until target footage and
hardware are available.

## Testing

```powershell
python -m pytest                                  # everything this machine can run
python -m pytest -m "not gpu and not results"     # fresh clone: code only
python -m pytest -m results                       # recompute every logged number from results/
```

Latest run (2026-12-13): `ruff check src scripts demo tests serve` reports no findings, **432 Python tests pass**
(9 skipped: experiments that were not run), and `npm test` in `web/` passes 15 tests.
[`tests/README.md`](tests/README.md) maps every brief requirement to its test. Among them:

- the model contract of brief 5.8;
- the evaluator pitfalls and the oracle, shuffle and random-weights cross-checks of 8.4–8.5;
- persistence and alert metrics identical to the brief's own reference code on thousands of random inputs;
- every logged AUC, ablation row and operating point recomputed from the saved score arrays;
- the web app's JavaScript pipeline checked against the Python in Node;
- a GPU re-evaluation of a real checkpoint that reproduces its logged AUC.

CI runs the CPU tests on every push to `main` and on pull requests. No workflow trains a model: there is no GPU
runner, so every model was trained on the project laptop and registered from its results (a test enforces this).

## DevOps: data, pipeline, model versions and deployment

Everything from the raw archives to the served model is automated, versioned and checked.

```
data/sources.yaml ──ingest──▶ dataset/<ds> + data/manifests/<ds>.json + data/registry.yaml
pipeline/runs.yaml ──make_pipeline──▶ dvc.yaml ──dvc repro──▶ checkpoints/, results/  (pinned in dvc.lock)
results/ + manifests ──register_models──▶ models/registry.yaml ──--release──▶ GitHub Release (model files)
models/registry.yaml ──serve.models──▶ API container (GHCR), ──fetch_web_models──▶ ONNX in the web app
```

### 1. Automated data ingestion

`data/sources.yaml` pins every archive and label file by URL, size and SHA-256.

```powershell
python -m scripts.ingest --dataset all     # fetch, verify, extract, convert, validate, version (idempotent)
python -m scripts.ingest --check           # verify files and layout only
python -m scripts.ingest --probe           # are the sources still online and unchanged?
```

A file whose SHA-256 differs from the pin is refused; archive members that would escape their
folder are refused; video and frame counts must match the expected values. Each run writes
`data/manifests/<dataset>.json` (per-video frame counts and a content hash over every frame) and
records the version and hash in `data/registry.yaml`. The data itself never enters Git.

### 2. The pipeline (DVC)

`pipeline/runs.yaml` lists every training run of the report (27). `scripts/make_pipeline.py`
generates `dvc.yaml` from it: `ingest_<ds>`, `eda_<ds>`, `train_<run>`, `evaluate_<run>`,
`calibrate_<ds>` and `report`, each with its exact dependencies, so `dvc repro` reruns only what
changed and `dvc.lock` pins the hash of every input and output. CI fails if `dvc.yaml` is out of
date with the run list. The `report` stage runs `scripts/build_all.py`, which rebuilds every
analysis, figure, table and PDF (`--list` shows the steps, `--no-gpu` skips GPU steps).

```powershell
dvc dag                      # the graph
dvc repro report             # bring the report up to date
dvc push                     # outputs to the DVC remote (set with: dvc remote add --local -d <name> <url>)
```

### 3. Model versioning and registry

`models/registry.yaml` (schema `models/registry.schema.json`) holds every trained model:
name `mnad-<dataset>-<variant>-<mem|nomem>[-<ablation>]`, version `<epochs>.<seed-2020>.0`,
stage `production`, `candidate` or `archived`, the data version and content hash it was trained
on, its configuration hash, its metrics, the commit that registered it, and the SHA-256 of its
checkpoint, calibration and ONNX export.

```powershell
python -m scripts.register_models                                   # rebuild from runs, metrics, manifests
python -m scripts.register_models --verify                          # local files still match?
python -m scripts.register_models --release mnad-ped2-pred-mem@20.0.0   # GitHub Release with model card
```

A release (tag `model-<name>-v<version>`) carries `model.pt`, the calibration, the ONNX file,
`metrics.json` and a model card. Promotion to production is a reviewed change to `PRODUCTION`
in `scripts/register_models.py`. MLflow publishing (`scripts/publish_model.py`) remains
available as an option for a team with a tracking server.

### 4. Serving: the scoring API

`serve/` is a FastAPI service around `scripts/run_on_video.process_video`, the same code as the
command line and the console. It resolves the production models from the registry, downloads
them from their releases and refuses any file whose SHA-256 differs.

```powershell
uvicorn serve.app:app --port 7860      # then open http://localhost:7860/docs
python -m serve.smoke                  # every production model loads and scores a clip
```

`POST /api/score` takes a clip and returns a job; `GET /api/jobs/<job>` reports progress, then the
per-frame scores, alerts with boxes, and links to the annotated video, score curve and crops.
Uploads are decoded once to lossless frames (re-encoding shifts the PSNR, and the normal PSNR band
is only about 2 dB wide), cut to 150 frames and scored one at a time. The `Dockerfile` builds a CPU
image; on two CPU cores a 150-frame clip takes about two minutes.

Every push to `main` publishes the image to GitHub Container Registry, so anyone can run the API with

```powershell
docker run -p 7860:7860 ghcr.io/zain-ul-abdeen-773/mnad-api:latest
```

and point the web demo's "Scoring server" option at `http://localhost:7860` (the API allows the site's
origin through CORS). There is no always-on public instance: Hugging Face no longer offers Docker Spaces
on its free tier, and Render's free instance (512 MB) is too small for PyTorch. The workflow can still
deploy to a Space when the repository variable `HF_SPACE` and secret `HF_TOKEN` are set, and `render.yaml`
is a Render Blueprint on the paid `standard` plan. The public demo does not need either: it runs the same
model in the visitor's browser (see *Web app*).

### 5. Workflows (`.github/workflows/`)

| Workflow | Runs on | Does |
|---|---|---|
| `ci.yml` | push to main, PR | Ruff, CPU tests (Python 3.10 and 3.11), `dvc.yaml` in sync |
| `api.yml` | changes to the service or models | build the image, score a clip over HTTP, push to GHCR (and deploy a Space if configured) |
| `models.yml` | registry changes, releases, weekly | schema and manifest checks; download every production release, verify SHA-256, run it |
| `data-sources.yml` | weekly | every pinned source still online and unchanged |
| `security.yml` | push, PR, weekly | CodeQL, dependency review, `pip-audit` |
| `pages.yml` | push to main (site, data, models, docs) | fetch and verify the production ONNX models, test and build `web/`, add `docs/` as `/legacy/` and the PDFs, publish to GitHub Pages |
| `release.yml` | `v*.*.*` tag | source release notes |

Training is deliberately absent: GitHub's hosted runners have no GPU. Retraining is `dvc repro` on a GPU
machine, followed by `python -m scripts.register_models` and a pull request with the new `dvc.lock` and registry.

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

The site is a Vite + React + TypeScript app in `web/` (Bootstrap 5, Framer Motion, Recharts, React Router),
with light and dark themes and layouts for phones, tablets and desktops. The home page explains the project
without numbers; every result is under **Analysis** (summary, data, accuracy, training length, memory,
robustness, streaming, figures). **Method** and **System** describe the model and the DevOps.

The **Demo** runs the trained model, not a recording of it:

- *In this browser* (default): the production model's ONNX export runs in a Web Worker with ONNX Runtime
  Web, on WebGPU when the device has it and on WebAssembly otherwise. It scores a Ped2 or Avenue test clip,
  or a video the visitor chooses, frame by frame through the same calibration, smoothing, threshold and
  persistence rule as the Python code, and draws the alert box. For the test clips the page compares every
  score with the one Python computed on the same pixels (`scripts/build_web_samples.py`); the difference
  is about 1e-6.
- *Scoring server*: sends the clip to the FastAPI service (`docker run` above) and shows its result.
- *Replay test videos*: every logged test score through the alert rule, with its operating point re-derived.

Data and models:

- `python -m scripts.build_web_data` writes everything the site shows into `web/public/data/` from
  `results/`, `data/` and `models/registry.yaml`. No number is typed into the site's source.
- `python -m scripts.build_web_samples` writes the two test clips (frame sprites) and their Python reference scores.
- `python -m scripts.fetch_web_models [--fetch]` copies the production ONNX files into `web/public/models/`
  after checking their SHA-256 against the registry (not committed; the Pages workflow downloads them from
  the model releases).

```powershell
cd web
npm ci
npm run dev        # http://localhost:5173
npm test           # Vitest: alert pipeline, score maths, and ONNX Runtime Web against Python
npm run build      # typecheck, then build into web/dist
```

`pages.yml` publishes `web/dist` with the earlier static site under `/legacy/` and the report PDFs under
`/downloads/`. The earlier site is still built by `python -m scripts.build_site`; to view it locally, run
`python -m http.server -d docs` and open <http://localhost:8000>.

## Reference

Park, H., Noh, J. and Ham, B. “Learning Memory-guided Normality for Anomaly
Detection.” CVPR 2020. arXiv:2003.13228.
