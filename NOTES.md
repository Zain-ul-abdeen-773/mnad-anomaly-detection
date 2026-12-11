# Implementation notes and deviations

## Current status

- Synthetic CPU training/checkpoint/evaluation integration, all 62
  CPU-accessible tests, Ruff, CUDA acceptance, and a small GPU model
  forward/backward check have run successfully. No benchmark experiment has run.
- Dataset frames and official label arrays are not present. Results, checkpoints,
  demo media and report measurements are therefore pending.
- The repository is public by user request. Assignment source documents,
  datasets, credentials, checkpoints and generated result files remain excluded.
- The NVIDIA GeForce RTX 4050 Laptop GPU (compute capability 8.9) and CUDA
  environment were inspected. No benchmark training-time measurement was made;
  epochs remain at the documented two-epoch baseline.
- EDA unit tests used synthetic fixtures, but dataset analysis, CI jobs, model
  registry publishing, benchmark training, and benchmark evaluation have not
  been run.
- Detailed staged execution and local console-log locations are recorded in
  [`report/execution_log_2026-12-12.md`](report/execution_log_2026-12-12.md).

## Paper/code choices encoded here

- Queries and items are L2-normalized; the memory is a registered, non-gradient
  buffer updated with the official top-1 assignment rule.
- Compactness uses mean MSE; separateness uses triplet margin loss with margin
  1.0. Memory losses are computed with pre-update items, then the update is
  applied without gradients, then the new memory is read.
- Test scoring uses PSNR and memory distance normalized per video. Test-time
  memory updates use the regular score and gamma threshold; evaluation supports
  both carry-over and reset-per-video modes.
- Reconstruction uses no U-Net skips; prediction uses skips. Prediction uses
  four input frames and predicts frame five.
- The initial reconstruction learning rate is set to the paper's `2e-5`. The
  prompt asks for a separate short-budget `2e-4` comparison; it is not folded
  into the baseline configuration.
- Explicit PyTorch modules replace whole-model pickles. The state dictionary
  includes `memory.items`.

## Items to verify during bring-up

1. Compare frame counts, ordering, label alignment, and Ped2 fallback labels
   against the official arrays; trust official labels if they disagree.
2. Before benchmark training, validate real-data frame/label alignment and
   repeat the model/evaluator checks against the staged benchmark inputs.
3. Measure iteration/epoch timing and available GPU memory before choosing
   extended budgets.
4. Check official-code details against the paper and record any change here.
5. Confirm the exact required submission format with the course instructor.

## Data and results policy

Never commit raw datasets, checkpoints, or generated results. Every reported
number must be produced by this project's scripts and traceable to a run under
`results/`. Anything not measured must be reported as `not run` or `pending data`.
