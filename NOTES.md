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

## Deviations of this project (beyond paper vs code)

- Training budget: Level A is 2 epochs, Level B is 20 epochs (Ped2 prediction only); the paper uses 60.
- Checkpoint: the final epoch of the fixed schedule, never selected by test AUC.
- With a 2-epoch cosine schedule the learning rate is halved in epoch 2; A10 shows this flatters the
  2-epoch memory model (epoch 2 of the 20-epoch run scores 79.13 against 93.76).
- Online scoring (MNAD-SA) replaces per-video min-max with fixed bounds from normal training videos 01
  and 02, clipping and a causal EMA (alpha 0.3). Ped2 timing assumes 15 fps because it ships as frames.
- The reconstruction learning-rate comparison at 2e-4, A2, A3 and A6 are not run (they need training).

## Bugs found and fixed during the final review (none changed a reported number)

- Silent configuration drift: speed benchmark, calibration, ONNX export and memory visualisation rebuilt
  the model by hand and dropped the `distance` option. All construction now goes through
  `MNAD.from_config`; `load_model` refuses a memory checkpoint without `memory.items`.
- Memory maths could run in fp16 under autocast, where distances of order 1e-6 lose precision; the
  memory module now computes in fp32.
- `run_on_video.py` wrote MPEG-4 Part 2, which browsers do not play; it now writes H.264 with a fallback.
- Console: chained Gradio `.change` events froze the browser; replaced with `.input`/`.then`.
- Regression caught during the console's live run: inserting a helper moved `@torch.no_grad()` off
  `process_video`; restored.
- Deprecated `torch.cuda.amp.GradScaler`, a duplicated min-max helper, unused variables and a
  dataset-specific axis label.
- Verified afterwards: re-evaluating `ped2_pred_mem_e20_s2020` reproduces its logged AUC exactly.

## Findings that change how results should be read

- The memory gain at seed 2020 (+1.45 to +3.60) is inside seed noise: three seeds give 91.93 ± 2.47
  (memory) against 92.99 ± 2.47; at 20 epochs no memory wins (94.84 vs 90.76).
- Only 3 of 10 memory items are used, identically for normal and abnormal frames (E3): the memory
  encodes scene layout. The distance term adds nothing to Ped2 prediction (PSNR alone 94.43).
- Per-video min-max costs 0.8-3.3 AUC points on Ped2 because videos 08-11 contain no normal frame; the
  three "missed anomalies" in the failure figure are this artefact.
- A5: the test-time update helps (no update 89.06 against 90.76), and the gate matters only at the tight
  end: gamma 0.005 behaves like no update (89.19), 0.02 equals the paper (90.78), and updating every frame
  costs 0.40 points. That is one checkpoint, inside A8's seed spread.
- Localisation works where it matters: at the default Ped2 operating point the box centre is on the anomaly
  in 96.0 % of the 405 alert frames (IoU >= 0.3 in 78.0 %), better than the 73.0 % average over all
  abnormal frames, because alerts fire on strong errors. Misses occur when the anomaly is at the frame
  edge and the error peaks on a pedestrian. On Avenue the centre is still on the anomaly (90.3 %), but IoU
  >= 0.3 falls to 3.4 %: the box covers only the fastest-moving part of a close person, while the masks
  cover whole people. The box says where to look, not the object's extent.
- A video bootstrap shows the evaluation set alone is as uncertain as the memory effect: of 7 matched pairs
  only 3 gains exclude zero, and they point both ways (only Ped2 seed 2020 favours memory).
- E3 at the anomaly itself: queries inside the ground-truth mask sit 9.6x further from their item than
  position-matched normal queries (AUC 0.77, linear probe 0.86). The signal exists but is local and is
  diluted by the frame-wide mean distance.
- Persistence does cut false alarms at equal recall (Avenue, 80 % event recall: 23 / 9 / 5 false alarms at
  0 / 0.5 / 1 s). Measured from event onset, alerts arrive a median 2.4 s (Ped2) and 1.2 s (Avenue) late.
- Retraining the memory (A2, A3, A6) moves the fused AUC by up to 4 points while PSNR alone stays within
  93.4-94.7: the settings act mainly through the distance term (fused ranks follow distance-only ranks
  in A2 and A6, not in A3). M=5 is too small (distance at chance); M=20 and lambda=0.01 score best
  (95.13, 95.34), each by less than the A8 seed spread. lambda=1 nearly collapses the memory (91 % of
  queries on one item).
- E4 full grid (13 corruptions x 5 models): the 20-epoch memory model loses more than its no-memory twin
  in 11 of 13 cells; brightening x1.5 is the only corruption that hurts every model badly (-4 to -19).
- E13 augmentation (brightness x0.7-1.3, noise <= 0.05) costs 3.1 points clean and makes brightening worse:
  72.4 at x1.2 (inside its training range) and 24.9 at x1.5, where PSNR-only AUC (24.3) is below chance.
  Checked: clean and corrupted runs use the same checkpoint (best.pt == last.pt for the 2-epoch runs).
- At the brief's alternative reconstruction learning rate (2e-4) the no-memory model gains 3.5 points and the
  memory model loses 1.9, so the reconstruction memory gain flips sign.
- Avenue's two label sets (official vs mask-derived) differ on 441 frames and move AUC by 0.4-1.4 points,
  the size of the memory gain. All reported Avenue numbers use the official labels.
- All numbers in the report come from `report/latex/generated/` (written by
  `scripts/make_report_assets.py`) and are checked by `scripts/verify_report.py`.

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
