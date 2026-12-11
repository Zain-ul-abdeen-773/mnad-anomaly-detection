# Test strategy and coverage map

Tests are grouped by purpose; synthetic fixtures use tiny generated images and
do not download data. On 2026-12-12, all 62 CPU-accessible tests passed with 82%
source coverage, and the dedicated CUDA acceptance test passed. See
[`../report/execution_log_2026-12-12.md`](../report/execution_log_2026-12-12.md)
for the staged results. These checks do not substitute for benchmark validation.

## Test levels

- `tests/unit/`: deterministic logic and component-level behavior.
- `tests/integration/`: filesystem, data preparation, training/checkpoint/eval
  pipeline contracts using temporary synthetic fixtures.
- `tests/gpu/`: optional CUDA-only acceptance checks.

Run all CPU-accessible tests:

```powershell
pytest -m "not gpu"
```

Slow model acceptance checks are marked `slow`. To run those explicitly:

```powershell
pytest -m "slow and not gpu"
```

## Coverage matrix

| Area | Required cases |
|---|---|
| Video dataset | numeric sort including frame 1000, invalid names, empty/missing paths, correct window length, no cross-video windows, RGB/grayscale decoding, image range |
| Labels/metrics | binary labels, flattened labels, exact count validation, per-video prediction offset, constant scores, perfect/random AUC, missing-class AUC |
| Memory | normalized buffer, checkpoint round trip, top-1 assignment, unassigned-item invariance, no-gradient buffer, compactness/separateness and memory read shapes |
| Model | prediction/reconstruction shapes, output range, skip/no-skip and memory/no-memory paths, encoder/decoder gradients |
| Training | seed reproducibility, epoch checkpoint, best/last state, resume epoch and optimizer state, max-iteration smoke contract, memory present in saved state |
| Evaluation | oracle, random score, per-video normalization, label alignment, memory-update gate, carry-over/reset behavior, metrics and NPZ schema |
| Scoring extensions | worst-patch/top-k fractions, local baseline parity, Gaussian/EMA smoothing, causal prefix invariance, persistence hysteresis and cooldown |
| Localization | zero-error full-frame fallback, padded box IoU, stronger-component selection, small-speck rejection, source-resolution mapping and crop bounds |
| Data preparation | TIFF ordering/labels; AVI extraction/numeric names; Avenue mask labels and official-label mismatch handling |
| EDA | frame counts, channel statistics, optional labels, abnormal event segmentation, graph/table inventory, empty/misaligned data failures |
| Deployment | causal first-four-frame warmup, online calibration bounds, alert output schema, score strip, crop and annotated-video dimensions |
| Registries/DevOps | DVC manifest and params consistency, MLflow required-credential behavior, YAML parsing, workflow permission and manual-trigger policy |

Real-dataset acceptance checks require the authorized Ped2/Avenue data and have
not yet run. GPU acceptance checks require a CUDA machine; the CUDA acceptance
test has passed in the current environment. Synthetic tests are not substitutes
for benchmark results.
