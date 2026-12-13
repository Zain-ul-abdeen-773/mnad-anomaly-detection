# Implementation notes and deviations

## Current status

- The eight two-epoch Level A baselines (Ped2/Avenue × prediction/reconstruction
  × memory/no-memory) and a matched 20-epoch Ped2 prediction pair have trained
  and evaluated. The Level B frame AUCs are 0.9076 with memory and 0.9484
  without memory; the Level A results remain separately reported.
- Two extra seeds were trained and evaluated for both memory settings. The
  three-seed means are 0.9193 ± 0.0247 (memory) and 0.9299 ± 0.0247 (no memory).
  Score, update-policy, smoothing, ensemble, spatial and four-condition
  robustness outputs are under `results/ablations/`.
- Real-data EDA ran for Ped2 and Avenue and verified counts/label lengths.
  ShanghaiTech remains unavailable because the supplied archive is missing
  parts `ae` and `ag`; no extracted tree exists.
- The one-epoch Ped2 prediction pilot remains separate. The 20-epoch memory
  run resumed from its epoch-5 checkpoint after a Windows worker import error;
  its combined 20 epoch log and checkpoint history are intact.
- Calibrated Ped2/Avenue demo samples, causal alert metrics, FP32 speed results
  and a passing ONNX check are recorded. Campus footage and Jetson results are
  still pending data/hardware. ShanghaiTech remains unavailable because parts
  `ae` and `ag` are missing from the supplied archive.
- The repository is public by user request. Assignment source documents,
  datasets, credentials, checkpoints and generated result files remain excluded.
- The NVIDIA GeForce RTX 4050 Laptop GPU (compute capability 8.9) ran the
  baseline trainings and evaluations. Per-run timing is recorded in
  `results/<run_name>/run_info.json` and `metrics.json`.
- The separate Avenue mask-derived labels disagree with the MNAD evaluator
  labels; the baseline uses the bundled MNAD label array consistently. A
  mask-label sensitivity evaluation has not been run.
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
