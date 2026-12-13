# Test suite and brief-requirement map

On 2026-12-13 the full suite passed: **280 tests** (`pytest`, about 2 min on the
RTX 4050 laptop), plus `ruff check src scripts demo tests`. Synthetic tests use tiny
generated frames. The `results` tests read the real artefacts in `results/`, `data/`,
`checkpoints/` and `docs/data/`, and skip in a fresh clone that lacks them.

## How to run

```powershell
pytest                              # everything available on this machine
pytest -m "not gpu and not results" # fresh clone: code only, no data or GPU needed
pytest -m results                   # recompute every logged number from saved artefacts
pytest -m gpu                       # CUDA checks, incl. re-evaluating a real checkpoint
pytest -m "not slow"                # skip overfit, ONNX and random-weights checks
```

Markers (see `pytest.ini`): `slow`, `integration`, `gpu`, `results`.

## Brief requirement -> test

| Brief section | What is checked | File |
|---|---|---|
| 5.8 items 1-10 (model contract) | shapes at 256 px and batch 2, output range, unit-norm items, only the assigned item moves, losses >= 0 and exact zero, every parameter gets a gradient and the items none, optimizer never touches items, update only in train mode, checkpoint round trip, overfit one batch, same seed = same loss | `unit/test_brief_5_8_model_contract.py` |
| 8.4 pitfalls 1, 2, 3, 4, 5, 6, 7, 10 | per-video (not global) min-max and affine invariance, label offset per video, `(1, N)` label arrays, high score = abnormal, PSNR on [0, 1] images, eval mode with batch-norm statistics untouched, gamma-gated update, a frame is scored before the update it triggers, constant video finite | `unit/test_brief_8_evaluator.py` |
| 8.5 cross-checks | oracle model through `evaluate_checkpoint` gives AUC 1.0, shuffled labels give about 0.5, random-weights MNAD gives 0.25-0.75, macro AUC skips single-class videos | `unit/test_brief_8_evaluator.py` |
| 10 E1, E2, E4, E9 | worst-patch PSNR equals global PSNR at full-frame size, top-k with frac 1 is the mean, EMA recurrence and causality, Gaussian is non-causal, perturbation strength grows with level and leaves the input untouched, ONNX export matches PyTorch within 1e-3 | `unit/test_brief_10_11_extensions.py` |
| 11.2 persistence | identical to the brief's printed reference code on 3,000 random sequences (k, release, cooldown), latency k-1 frames, short spikes suppressed | `unit/test_brief_10_11_extensions.py` |
| 11.3 calibration | causal score clipped to [0, 1], equals min-max when bounds equal the video extremes, normal-only thresholds | `unit/test_brief_10_11_extensions.py` |
| 11.4 alert metrics | identical to the brief's reference `alert_metrics` and `runs` on 2,000 random cases, "1 FA in 6 min = 10 FA/h" | `unit/test_brief_10_11_extensions.py` |
| 11.5 localisation | planted regions recovered with IoU > 0.6, boxes scaled to source resolution | `unit/test_brief_10_11_extensions.py` |
| 7 runs and artefacts | all 8 MUST runs present, each with metrics/scores/run_info/train_log and a checkpoint, run name equals its config, configs follow the brief's 5.1 table (lambda_c/s, lr, gamma, score lambda), memory/no-memory pairs differ only in the memory switch | `results/test_results_integrity.py` |
| 8 numbers | for every run: stored labels equal offset-aligned ground truth, stored scores equal a per-video recomputation, AUC / PSNR-only / distance-only / per-video / macro AUC recomputed with sklearn, paper numbers equal the brief table, Ped2 sanity floor > 0.80 | `results/test_results_integrity.py` |
| 9 ablations | A1 gain, A4 end points and lambda 0.2 recomputed, A5 (all six settings incl. gamma 0.005 / 0.02 / no threshold, each matching its own evaluation), A7, A8 mean and sd, A9, E1 self-test, E2 rows recomputed, E12 ensembles recomputed | `results/test_results_integrity.py` |
| 9 retraining ablations | every A2/A3/A6/E13/recon-lr run name parses, each ablation config differs from its paper config only in the setting its name announces, the collected A2/A3/A6/recon-lr rows are the logged runs, the E4 grid has all 13 levels for every model and its clean rows are the logged runs | `results/test_results_integrity.py` |
| 9 statistics and labels | bootstrap point estimates are the logged AUCs and lie in their intervals, persistence-claim cells are the minimum over the dense sweep, Avenue label-sensitivity AUCs recomputed under both label sets | `results/test_results_integrity.py` |
| 10.7 E13 augmentation | shape, dtype and range kept, identity setting is a no-op, one brightness factor per window, reproducible from its generator, invalid ranges rejected, device preserved | `unit/test_new_analyses.py` |
| 11.3 localisation judge | centre hit and IoU on planted masks, best of several objects, dataset switch rebinds every setting; rank AUC equals sklearn with ties; a figure with missing inputs is skipped | `unit/test_new_analyses.py` |
| 11.3 localisation (Ped2 masks) | alert counts per operating point equal the operating curve, reference row covers every abnormal frame, default alert frames lie in the alerting videos, IoU flag consistent | `results/test_results_integrity.py` |
| 8 / A5 `--gamma` | the evaluator's gamma override reaches the update gate and is recorded in `metrics.json` | `unit/test_brief_8_evaluator.py` |
| 11 operating curve | calibration from training videos 01/02 only, all 36 operating points recomputed with the brief's reference code, online price, per-video alert file sums to its operating point | `results/test_results_integrity.py` |
| 12 report and site | report macros equal results, `verify_report` passes, site stream data equal the run, site data reproduce all 36 operating points, public PDFs contain no student IDs | `results/test_results_integrity.py` |
| 12 tooling | the hand-typed-number check flags prose numbers (also at the end of a sentence) and ignores macros, refs, section ranges, comments, verbatim and TikZ; site number parsing; significant-digit rounding | `unit/test_reporting_tools.py` |
| Web app | `docs/assets/pipeline.js`, run in Node, equals the Python score, EMA, persistence, alert metrics and Python rounding on 300 random streams | `unit/test_web_app_parity.py` |
| Browser engine | ONNX Runtime Web (the in-browser model) gives the same PSNR, distance and fused score as Python's ONNX Runtime on the Ped2 test clip; tensor layout, PSNR, error box | `web/src/engine/score.test.ts` (`npm test`) |
| 13 reproducibility | re-evaluating `ped2_pred_mem_e2_s2020/best.pt` on the GPU reproduces the logged AUC | `gpu/test_reproduce_logged_auc.py` |

The earlier component tests stay in place: `test_dataset.py`, `test_memory.py`,
`test_model.py`, `test_model_factory.py`, `test_scores.py`, `test_extensions.py`,
`test_data_preparation.py`, `test_eda.py`, `test_console_data.py`, `test_registry.py`,
`integration/` (synthetic train -> checkpoint -> evaluate, DevOps manifests) and
`gpu/test_cuda_acceptance.py`.

## What the tests found

- A video whose PSNR is constant scores 1.0 on every frame: the min-max of the PSNR term
  is 0, so the score is 1 - 0. This matches the official formula. It cannot happen on
  real footage, and it is pinned in `test_pitfall_10_constant_video_gives_finite_scores`.
- With every query on item 0, the other items move by about 6e-8 when the memory is
  renormalised. That is float32 rounding (ulp level), and the test allows 1e-6.
- The web app stores the offline score to 4 decimals for display only. The values that
  drive the pipeline (PSNR and distance) keep 7 significant digits and reproduce every
  logged operating point.

- `verify_report` missed a hand-typed number at the end of a sentence ("... 91.25.") and
  flagged section ranges ("Sections 8.4--8.5"). Both are fixed and have tests.
- The report's appendix understated how the reconstruction and no-memory configs differ.
  The hyperparameter test found it, and the text now lists every difference.

## Not covered by tests

- Training-only ablations that were never run (A2, A3, A6, A10 at 40/60 epochs, E13).
- Parity with the official MNAD repository code.
- Fresh-clone install on another machine.
