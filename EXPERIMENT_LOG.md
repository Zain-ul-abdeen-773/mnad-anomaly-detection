# Experiment log

Chronological record of commands, outcomes, run names and commits. This setup was intentionally limited to writing implementation files; no
project script, test, experiment, data download or training run has been
executed.

| Date | Command | Commit | Outcome |
|---|---|---|---|
| 2026-12-02 | Read-only PDF/DOCX text extraction | no-git at setup | Reviewed all 65 prompt pages and the available proposal text. No project code executed. |
| 2026-12-02 | `gh auth status`; checked presence (not values) of GitHub token environment variables | no-git at setup | GitHub CLI is authenticated through its keyring; no token environment variable overrides are set. No environment change was needed. |
| 2026-12-02 | VS Code static diagnostics for `src/`, `scripts/`, `demo/` and `tests/` | no-git at setup | No editor diagnostics reported. This was not a build, test run or execution of project files. |
| 2026-12-02 | Read-only Python syntax and workspace diagnostics | pending commit | Found and fixed an uninitialized EDA sampling RNG. Initial syntax checks passed for EDA and its test; later Pylance requests failed to connect, so final static diagnostics are incomplete. No tests or project code were run. |
| 2026-12-02 | GitHub repository visibility and DevOps/EDA/test/report implementation updates | pending commit | Repository visibility is public. Workflow, DVC, MLflow, EDA, test and report changes are prepared; no workflow was dispatched and no project code or tests were run. |
| 2026-12-02 | Project execution | no-git at setup | Not run by request. No datasets are present; training, evaluation and tests remain pending. |

Add one row per command/experiment when work begins. Record failures as well as
successes. Do not copy paper metrics into the “ours” results.
