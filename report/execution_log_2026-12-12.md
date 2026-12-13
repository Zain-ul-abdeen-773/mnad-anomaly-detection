# Staged execution record — 2026-12-12 and 2026-12-13

## Summary

The original local verification and eight-run Level A baseline history is
recorded below. On 2026-12-13, the matched 20-epoch Ped2 prediction pair,
additional seeds, score/update/spatial/smoothing/ensemble analyses, corruption
stress tests, alert calibration, demo samples, speed benchmarks and ONNX parity
check were completed. Current outcomes are summarized in `report.md` and
`EXPERIMENT_LOG.md`. The supplied ShanghaiTech archive remains incomplete and
campus/Jetson data and hardware remain unavailable.

The 62 CPU-accessible tests and CUDA acceptance test noted below are from the
earlier staged setup; the test suite was not rerun during the extended runs.

## Extended execution — 2026-12-13

- Trained `ped2_pred_mem_e20_s2020` and `ped2_pred_nomem_e20_s2020` for 20
  epochs, seed 2020, batch size 4, using only Ped2 training frames. Selected
  checkpoints are at epochs 1, 2, 3, 5, 10 and 20. The memory run resumed from
  its completed epoch-5 checkpoint after a Windows worker import error; the
  source package was restored and epochs 6–20 completed. Total training time
  summed from epoch logs: 52.9 minutes (memory), 45.8 minutes (no memory).
- Evaluated epoch 20 on the fixed Ped2 test split: memory AUC 0.907566 / macro
  AUC 0.963158; no-memory AUC 0.948438 / macro AUC 0.979621.
- Trained and evaluated two additional two-epoch seeds (2021, 2022) for both
  Ped2 prediction variants. Three-seed means/sample standard deviations:
  memory 0.919324 ± 0.024672; no memory 0.929859 ± 0.024742.
- Evaluated epochs 1, 2, 3, 5, 10 and 20 for each Level B model. CSV curves and
  plots are under `results/ablations/A10/`.
- Level B update policies: gated 0.907566, updates disabled 0.890645, memory
  reset per video 0.903128. Spatial scoring (global/local/mixed):
  0.907566/0.914373/0.927056 using patch 32, stride 16, top-k 10%.
- Ran Ped2 corruption conditions on both Level B epoch-20 models: Gaussian
  noise sigma 0.05, brightness ×1.25, 5×5 blur and JPEG quality 30. Results
  are in `results/ablations/E4.csv`; perturbed trees were temporary and removed.
- Rendered the Level B architecture, memory-response, training, failure-case,
  and AUC figures under `report/figures/`.
- Calibrated Ped2 Level B and Avenue Level A sample paths on their first two
  normal training videos. The Ped2 99.5th-percentile / 0.5-second alert setting
  detected 4/12 labeled test segments with zero false alerts over 0.00670
  normal hours; this duration is too small for a reliable FA/h claim.
- Model-only FP32 benchmarks (RTX 4050, 30 warmups / 200 iterations): Ped2
  memory 71.49 FPS, Ped2 no-memory 77.48 FPS, Avenue memory 71.42 FPS.
- ONNX export and CPU parity passed for one normal Ped2 training window. Demo
  GIF/annotated outputs exist for Ped2 Level B and Avenue Level A.
- Registry publishing and GitHub Actions workflows were not dispatched. No
  external package installs or data downloads were used during this stage.

## Environment observed

- Global Python 3.11.9; no virtual environment was created.
- PyTorch 2.5.1+cu121, CUDA build 12.1; CUDA available.
- NVIDIA GeForce RTX 4050 Laptop GPU, compute capability 8.9. Approximately
  5.33 GiB of 6.44 GiB was free at the environment check; availability can vary.
- OpenCV imports as `cv2` 4.13.0 via the installed `opencv-python` distribution.
  The separately declared `opencv-python-headless` distribution was not
  installed; this did not prevent the tested imports or suite from passing.
- At the initial environment check, no `dataset/ped2`, `dataset/avenue`, label
  arrays, or `.pt` checkpoints were found. The downloaded labels and raw source
  archives are local-only; the extracted frame trees are not ready yet.

The full local environment capture is in the ignored
`reports/run_logs/2026-12-12/environment.txt`. Console logs are kept locally in
that same directory and excluded from Git because they contain workstation
paths. Important captures include:

- `ruff.log`, `ruff-after-fixes.log`
- `pytest-cpu.log`, `pytest-cpu-after-fixes.log`, `pytest-cpu-final.log`
- `pytest-slow-cpu.log`, `pytest-gpu.log`, `gpu-model-smoke.log`

## Original data acquisition

The raw benchmark files are being fetched from their academic source pages,
not third-party dataset mirrors:

- UCSD source page and its linked `UCSD_Anomaly_Dataset.tar.gz`:
  <http://www.svcl.ucsd.edu/projects/anomaly/dataset.html>. The source page
  advertises a 707 MB archive and MD5 `5006421b89885f45a6f93b041145f2eb`.
- CUHK Avenue source page and `Avenue_Dataset.zip`:
  <https://www.cse.cuhk.edu.hk/~leojia/projects/detectabnormal/dataset.html>.
  The archive is 813,227,845 bytes according to its HTTP headers.
- CUHK's linked `ground_truth_demo.zip` is also being fetched for the original
  frame masks. Its MATLAB demo says the code/algorithm is for non-commercial
  use; this is being used locally for the academic project and will not be
  redistributed.
- Raw files are under the ignored `dataset/raw/`; extracted frames will remain
  under the ignored `dataset/`. Nothing is being added to Git or DVC.

The official MNAD repository provides the frame-label arrays that its own
`Evaluate.py` loads. They were fetched at source commit
`4e108a898605d1fef2dec42a1bbd407cd5062e25` and validated as binary arrays:

| Labels | Shape | Positive frames | SHA-256 |
|---|---:|---:|---|
| Ped2 | 1×2,010 | 1,648 | `229b1561a7b45f6dd694bae837820e92171c97e18243ec8d9693518bc0f33c22` |
| Avenue | 1×15,324 | 3,867 | `72df559ad321e9a06892cd41f4e6731031d9a8a51c06685f0497bc6b9d3ef5c6` |

Ped2's downloaded MNAD labels exactly match the project's documented fallback
ranges. The CUHK masks contain 15,324 frames and yield 3,712 nonempty-mask
labels, which differ from the MNAD array in 441 frame positions (143 CUHK-only
positive labels and 298 MNAD-only positive labels). A separate
ignored `data/frame_labels_avenue_cuhk_mask.npy` (SHA-256
`3eacd0a2ad842f8a3c82983c370bccc789c8cb2e101fde509d9f4e559731d815`) was
preserved for a possible sensitivity evaluation. Main MNAD comparisons will use
the exact labels loaded by the original MNAD evaluator; the mask-derived
difference will be called out rather than silently substituted.

## Resource profile and epoch budget

One full-configuration synthetic GPU training step (prediction MNAD, batch 4,
256×256, feature dimension 512, full precision) completed in 1.369 seconds with
1,533.9 MiB peak allocated VRAM. It is only a hardware/step profile, not a
benchmark training result.

The original MNAD `Train.py` defaults to 60 epochs. At the observed step time,
one Avenue prediction epoch is approximately 87 minutes before real-image
loading overhead; 60 epochs across all eight project configurations would take
many days. The final per-configuration budget will be chosen after extraction,
data validation, EDA, and a complete real-data epoch timing—not from model
complexity alone.

## Verification stages

| Stage | Command/check | Outcome |
|---|---|---|
| Initial lint | `ruff check src scripts demo tests` | Failed on an unused `MemoryModule` import. Removed it; rerun passed. |
| Initial CPU unit/integration suite | `pytest -m "not gpu and not slow"` | 9 failed, 49 passed, 5 deselected. Failures exposed outdated Matplotlib boxplot API usage, zero-sigma Gaussian smoothing, GPU-dependent test behavior, stale assertions, and a workflow-trigger expectation. |
| Fixed CPU unit/integration suite | `pytest -m "not gpu and not slow"` | 58 passed, 5 deselected, 81% coverage. |
| Slow model checks | `pytest -m "slow and not gpu"` | 4 passed, 59 deselected in 31.97s. |
| Final CPU-accessible suite | `python -m pytest -m "not gpu" --cov=src --cov-report=term-missing` | 62 passed, 1 GPU test deselected, 82% source coverage in 52.92s. |
| Dedicated CUDA acceptance | `python -m pytest tests/gpu -m gpu` | 1 passed in 4.35s. |
| Small GPU model check | Prediction MNAD, batch 2, 32×32 synthetic input, 8 feature channels; forward, loss, backward, and memory update | Passed on RTX 4050. Output shape 2×3×32×32; finite loss; memory remained unit-normalized and gradient-free; peak allocation 77.43 MiB. This does not measure benchmark throughput or training duration. |

The final CPU suite emitted one PyTorch `GradScaler` deprecation warning. Pytest
also notes that the duplicate `[tool.pytest.ini_options]` section in
`pyproject.toml` is ignored in favor of `pytest.ini`. Neither warning caused a
test failure.

## Corrective changes made during verification

- `src/analysis/eda.py`: set boxplot tick labels separately for compatibility
  with the installed Matplotlib API.
- `src/ext/persistence.py`: return an unchanged copy when Gaussian smoothing
  uses sigma zero, avoiding SciPy's division-by-zero error.
- `tests/integration/test_devops_manifests.py`: accept the release workflow's
  tag-only trigger while retaining the branch-push guard.
- `tests/integration/test_training_evaluation_pipeline.py`: force CPU for the
  synthetic pipeline test and correct its run-name assertion.
- `tests/unit/test_data_preparation.py`: correct the Ped2 one-indexed inclusive
  fallback-label boundary.
- `tests/unit/test_extensions.py`, `tests/unit/test_model.py`, and
  `tests/unit/test_scores.py`: align assertions with the score formula, actual
  decoder layer, and selected score weight.

## Real-data EDA and baseline runs

The available local frame trees were validated by EDA: Ped2 has 16 training
videos/2,550 frames and 12 test videos/2,010 frames; Avenue has 16 training
videos/15,328 frames and 21 test videos/15,324 frames. The binary label arrays
match each numerically ordered test-frame total. EDA outputs are in
`reports/generated/eda/<dataset>/`, and the deterministic command was
`python -m scripts.run_eda --dataset all --seed 2020`.

All eight Level A configs completed for two epochs with seed 2020 and batch size
4. Each run saved `run_info.json`, `train_log.csv`, and best/last/epoch
checkpoints. Each best checkpoint was evaluated on the matching official MNAD
label array with global scoring, no smoothing, and default memory-update
behavior. The per-run logs are `reports/run_logs/2026-12-12/train-<run>.log`
and `eval-<run>.log`. The initial one-epoch Ped2 pilot is separate and was not
used in the baseline table. Consolidated outputs are `results/summary.csv` and
`results/summary_auc.png`; metric and frame-score details are saved per run.

ShanghaiTech could not be included: the supplied split archive is missing parts
`ae` and `ag`, and `dataset/shanghaitech` is absent. No other dataset source was
used.

## Next work

Run longer budgets and additional seeds, Avenue mask-label sensitivity, the
prespecified score/update and robustness ablations, and causal online-alert
calibration after choosing which extensions are required for the submission.
Review data licensing/registration before publishing data-derived artifacts.

See [`../EXPERIMENT_LOG.md`](../EXPERIMENT_LOG.md) for the chronological
summary and [`../README.md`](../README.md) for data layout and project commands.
