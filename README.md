# MNAD-SA: Video Anomaly Detection

A modular, reproducible implementation of **Learning Memory-guided Normality for
Anomaly Detection (MNAD)**, with reconstruction and future-frame prediction
baselines and the training-free, spatially-aware MNAD-SA scoring extension.
The core model follows Park, Noh and Ham (CVPR 2020); see `NOTES.md` for
implementation choices and known deviations.

> **Status:** code and project scaffolding are prepared. Training, evaluation,
> dataset downloads, benchmarks and tests have **not** been run. No metric in
this repository should be treated as an experimental result until it is written
by the supplied scripts into `results/`.

## Requirements

- Python 3.10+ and PyTorch 2.x; see `requirements.txt`.
- NVIDIA GPU recommended. The 256×256 model is memory-intensive; reduce the
  batch size only when required and record the deviation.
- UCSD Ped2 and CUHK Avenue frames and their frame-level label arrays. Dataset
  files are intentionally not included or committed.

Use the existing system Python environment if desired:

```powershell
python -m pip install -r requirements.txt
```

## Data layout

Put extracted, zero-padded frames under:

```text
dataset/
  ped2/{training,testing}/frames/<video>/<frame>.jpg
  avenue/{training,testing}/frames/<video>/<frame>.jpg
data/
  frame_labels_ped2.npy
  frame_labels_avenue.npy
```

Use numeric video/frame ordering. For Avenue, use at least four filename digits
so video frames above 999 remain in order. `scripts/prepare_ped2.py` converts
the raw TIFF layout; `scripts/prepare_avenue.py` extracts AVI frames. These
scripts do not download data. Place the official labels in `data/` yourself.
Then run `python scripts/check_data.py --dataset-root dataset`.

## Experiments

Each configuration is explicit and each run is independently named. Baseline
configuration files cover both datasets, both variants and memory on/off.

```powershell
python -m src.train --config configs/ped2_pred_mem.yaml --run_name ped2_pred_mem_e2_s2020
python -m src.evaluate --checkpoint checkpoints/ped2_pred_mem_e2_s2020/last.pt `
  --dataset-root dataset --labels data/frame_labels_ped2.npy
```

`--epochs` overrides the YAML budget. `--resume <checkpoint>` resumes a full
checkpoint; `--max_iters` is only for a smoke run and is not a reportable
experiment. Checkpoints include the model (including memory buffers), optimizer,
scheduler, epoch and configuration. Training only reads
`<dataset>/<name>/training/frames`; evaluation only reads `testing/frames`.

`scripts/run_all.ps1` runs the eight baseline configurations in sequence on
Windows. `scripts/run_all.sh` provides the equivalent for Bash. Neither script
is run automatically.

After training, build normal-only online score bounds from training videos (the
default is the first two training videos) and launch the demo:

```powershell
python scripts/calibrate.py --checkpoint checkpoints/ped2_pred_mem_e2_s2020/last.pt `
  --dataset-root dataset --output results/calibration.json
python -m demo.app
```

Never use benchmark test footage to fit online calibration bounds or alert
thresholds.

## Evaluation and extensions

The evaluator computes frame-level ROC AUC, per-video AUC, PSNR-only and
memory-distance-only AUC. PSNR and feature distance are normalized separately
within each video; prediction labels are aligned by dropping the first four
labels **of each video**. Test-time memory updates are guarded by the regular
score and can be disabled or reset per video.

Available, independently selectable analysis helpers include:

- E1 local/worst-patch PSNR and top-k feature-distance scores (`src/ext/local_score.py`)
- E2 Gaussian and causal EMA smoothing (`src/ext/persistence.py`)
- threshold calibration, persistence alerts and localization/crop helpers
- robustness perturbations, visualization utilities, ONNX export and speed
  measurement scripts

Experimental sweeps are not silently enabled. Record every test-set sweep and
label it as such in the report.

## Tests and generated deliverables

Run `pytest` after implementation when ready, then follow the data/model
acceptance checklist in `NOTES.md`. No tests have been executed as part of this
setup. Once experiments are run, `scripts/make_tables.py` rebuilds summary
tables and figures from `results/`; it does not invent missing values.

`report/report.md` is an honest report template and `report/viva_notes.md`
contains concise method answers. Numbers remain `not run` until generated from
real results. `demo/app.py` uses the shared streaming inference path and requires
a checkpoint and calibration file for a meaningful live score.

## Reference

Park, H., Noh, J. and Ham, B. “Learning Memory-guided Normality for Anomaly
Detection.” CVPR 2020. arXiv:2003.13228.
