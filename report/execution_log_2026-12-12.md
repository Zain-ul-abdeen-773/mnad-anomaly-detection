# Staged execution record — 2026-12-12

## Summary

Local verification was completed in stages without creating a virtual
environment or downloading benchmark data. Ruff passed, all 62 CPU-accessible
tests passed, the CUDA acceptance test passed, and a small synthetic MNAD model
step ran on the GPU. The test integration exercises synthetic training,
checkpointing, and evaluation contracts; it does not produce benchmark
results.

**Not run:** real-data EDA, benchmark training, benchmark evaluation, registry
publishing, and GitHub Actions workflows. The Ped2/Avenue frames, official label
arrays, and trained checkpoints are not present. No benchmark metric, training
time, or epoch-budget recommendation is claimed.

## Environment observed

- Global Python 3.11.9; no virtual environment was created.
- PyTorch 2.5.1+cu121, CUDA build 12.1; CUDA available.
- NVIDIA GeForce RTX 4050 Laptop GPU, compute capability 8.9. Approximately
  5.33 GiB of 6.44 GiB was free at the environment check; availability can vary.
- OpenCV imports as `cv2` 4.13.0 via the installed `opencv-python` distribution.
  The separately declared `opencv-python-headless` distribution was not
  installed; this did not prevent the tested imports or suite from passing.
- No `dataset/ped2`, `dataset/avenue`, official label `.npy` files, or `.pt`
  checkpoints were found.

The full local environment capture is in the ignored
`reports/run_logs/2026-12-12/environment.txt`. Console logs are kept locally in
that same directory and excluded from Git because they contain workstation
paths. Important captures include:

- `ruff.log`, `ruff-after-fixes.log`
- `pytest-cpu.log`, `pytest-cpu-after-fixes.log`, `pytest-cpu-final.log`
- `pytest-slow-cpu.log`, `pytest-gpu.log`, `gpu-model-smoke.log`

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

## What can run next

1. Stage authorized Ped2/Avenue files in the documented directory layout and
   provide the official label arrays. Do not publish those private files.
2. Validate frame counts, ordering, and label alignment before interpreting
   anything; then run the documented EDA command and inspect its tables and
   plots.
3. Only after data validation, run the intended baseline configs and evaluation.
   The documented two-epoch budget remains a starting baseline, not a measured
   recommendation; no benchmark timing has been collected.

See [`../EXPERIMENT_LOG.md`](../EXPERIMENT_LOG.md) for the chronological
summary and [`../README.md`](../README.md) for data layout and project commands.
