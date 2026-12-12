# Experiment log

Chronological record of commands, outcomes, run names and commits. The initial
setup was limited to implementation; synthetic/environment verification began
on 2026-12-12. Local benchmark files became available in the workspace and were
used for EDA and the baseline experiments recorded below; this continuation did
not fetch additional data.

| Date | Command | Commit | Outcome |
|---|---|---|---|
| 2026-12-02 | Read-only PDF/DOCX text extraction | no-git at setup | Reviewed all 65 prompt pages and the available proposal text. No project code executed. |
| 2026-12-02 | `gh auth status`; checked presence (not values) of GitHub token environment variables | no-git at setup | GitHub CLI is authenticated through its keyring; no token environment variable overrides are set. No environment change was needed. |
| 2026-12-02 | VS Code static diagnostics for `src/`, `scripts/`, `demo/` and `tests/` | no-git at setup | No editor diagnostics reported. This was not a build, test run or execution of project files. |
| 2026-12-02 | Read-only Python syntax and workspace diagnostics | history rewritten | Found and fixed an uninitialized EDA sampling RNG. Initial syntax checks passed for EDA and its test; later Pylance requests failed to connect, so final static diagnostics are incomplete. No tests or project code were run. |
| 2026-12-02 | GitHub repository visibility and DevOps/EDA/test/report implementation updates | history rewritten | Repository visibility is public. Workflow, DVC, MLflow, EDA, test and report changes are committed; no workflow was dispatched and no project code or tests were run. |
| 2026-12-02 | `git push origin main` | history rewritten | Pushed the implementation and registry-safety updates to the public `main` branch. The original commit IDs were later replaced when removing Copilot attribution. |
| 2026-12-02 | Recreate public GitHub repository after approved contributor cleanup | 1db53be | Replaced the repository to remove stale contributor attribution retained by closed pull-request refs. Pushed the clean main history; restored repository features and Actions policy. The old issues, pull requests, stars, watchers and history were deleted; no repository secrets or variables were configured to restore. Dependabot auto-opened five update PRs and triggered CI/security workflows; the PRs were closed and their branches deleted. Unit/integration test steps were skipped after lint failed; CodeQL completed and dependency-audit steps failed. No EDA, training, or evaluation ran. The live repository now shows one contributor. |
| 2026-12-02 | Project execution | no-git at setup | Not run by request at that time. Dataset files were absent; benchmark training and evaluation remained pending. |
| 2026-12-12 | Environment and data availability inspection | working tree | Global Python 3.11.9, PyTorch 2.5.1+cu121, CUDA 12.1, and RTX 4050 Laptop GPU (compute capability 8.9) confirmed. No virtual environment created. Ped2/Avenue frames, official labels, and checkpoints were absent. |
| 2026-12-12 | `ruff check src scripts demo tests` | working tree | First run found one unused import; fixed. Rerun passed. Logs: `reports/run_logs/2026-12-12/ruff.log`, `ruff-after-fixes.log`. |
| 2026-12-12 | Initial `pytest -m "not gpu and not slow"` | working tree | 9 failed, 49 passed, 5 deselected. Failures identified an outdated Matplotlib call, zero-sigma smoothing edge case, device-dependent integration test, stale assertions, and a release-workflow trigger expectation. Fixed the causes and reran successfully: 58 passed, 5 deselected, 81% coverage. |
| 2026-12-12 | `pytest -m "slow and not gpu"` | working tree | 4 passed, 59 deselected in 31.97s. |
| 2026-12-12 | `pytest -m "not gpu" --cov=src --cov-report=term-missing` | working tree | Final CPU-accessible suite: 62 passed, 1 GPU test deselected, 82% source coverage, in 52.92s. One PyTorch `GradScaler` deprecation warning remains. |
| 2026-12-12 | `pytest tests/gpu -m gpu` | working tree | CUDA acceptance test passed in 4.35s. |
| 2026-12-12 | Small synthetic MNAD GPU forward/backward smoke check | working tree | Passed on the RTX 4050; output shape 2×3×32×32, finite loss, normalized memory items, no memory-buffer gradient, peak allocation 77.43 MiB. This is not a benchmark or epoch timing. |
| 2026-12-12 | Fetch original UCSD Ped2 and CUHK Avenue sources | working tree | Official UCSD and CUHK URLs are verified. Raw archives are downloading to ignored `dataset/raw/`; the CUHK ground-truth archive is complete. At the latest check the 707 MB UCSD archive was 20% downloaded and the 776 MiB Avenue archive was 21% downloaded. No raw files are staged for Git/DVC. |
| 2026-12-12 | Fetch and validate original MNAD frame-label arrays | working tree | Ped2 (1×2,010) and Avenue (1×15,324) arrays from official MNAD commit `4e108a898605d1fef2dec42a1bbd407cd5062e25`; both are binary and length-valid. Ped2 exactly matches the documented fallback. |
| 2026-12-12 | Compare Avenue mask labels with MNAD evaluator labels | working tree | CUHK mask archive has 15,324 frames and 3,712 nonempty-mask frames; MNAD's bundled array has 3,867 positive frames and differs in 355 positions. Preserved a separate ignored mask-derived array for sensitivity analysis; do not silently substitute labels. |
| 2026-12-12 | Full-size synthetic GPU training-step profile | working tree | Prediction MNAD, batch 4, 256×256, feature dimension 512: 1.369 s/step, 1,533.9 MiB peak allocated. Not a real-data training run. |
| 2026-12-12 | Real-data EDA | working tree | Ran `python -m scripts.run_eda --dataset all --seed 2020`. Completed for Ped2 and Avenue with official labels, 12 plots per dataset, CSV tables and dataset summaries under `reports/generated/eda/`. ShanghaiTech was excluded because the split archive is incomplete (`ae` and `ag` missing). |
| 2026-12-12 | Eight Level A benchmark trainings | `23420f7` | Trained all Ped2/Avenue × prediction/reconstruction × memory/no-memory configurations for two epochs, seed 2020, batch size 4. Logs are `reports/run_logs/2026-12-12/train-<run_name>.log`; each `results/<run_name>/run_info.json`, `train_log.csv`, and `checkpoints/<run_name>/` records the run. The earlier one-epoch Ped2 prediction pilot is retained separately and excluded from the baseline table. |
| 2026-12-12 | Eight benchmark evaluations | `23420f7` | Evaluated each baseline's `best.pt` checkpoint on its matching official label array with the default global score, no smoothing, test-time memory update enabled for memory models, and carry-over across videos. Outputs are `results/<run_name>/metrics.json` and `scores.npz`; evaluation logs are `reports/run_logs/2026-12-12/eval-<run_name>.log`. |
| 2026-12-12 | Consolidated baseline results | `23420f7` | Ran `python -m scripts.make_tables`; generated `results/summary.csv` and `results/summary_auc.png` from the eight measured metrics files. Report and dataset-status notes updated. Level B, extended score/update/seed ablations, and online alert experiments remain not run. |

See [`report/execution_log_2026-12-12.md`](report/execution_log_2026-12-12.md)
for the full stage-by-stage report and log filenames. Add one row per
command/experiment as work continues. Record failures as well as successes. Do
not copy paper metrics into the “ours” results.
