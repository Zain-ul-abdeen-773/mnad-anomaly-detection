# MNAD-SA: Memory-Guided Video Anomaly Detection: report

The report is a LaTeX document. Read it as a PDF:

- **[`MNAD-SA_report.pdf`](MNAD-SA_report.pdf)**: the full report (25 pages). It covers the method with
  diagrams, implementation and deviations, the headline results, seven ablations, five extensions, the
  streaming pipeline, failure cases and limitations.
- **[`viva_prep_guidebook.pdf`](viva_prep_guidebook.pdf)**: viva preparation.
- **Web app**: <https://zain-ul-abdeen-773.github.io/mnad-anomaly-detection/>. It shows the results
  and replays the streaming pipeline in the browser.

## Source and build

| Path | Role |
|---|---|
| `latex/main.tex` | report source |
| `latex/viva_guidebook.tex` | guidebook source |
| `latex/generated/` | every number (`numbers.tex`) and table (`tab_*.tex`), written by `scripts/make_report_assets.py` from `results/` |
| `figures/` | every figure, written by `scripts/make_figures.py` and `scripts/qualitative_figures.py` |
| `latex/build.ps1` | regenerates the numbers, then builds the submission PDF, the public PDF and the guidebook |

Check both documents against the results with `python -m scripts.verify_report`. The checks are:

- the generated files are current;
- every figure and source file exists;
- every reference resolves;
- every number macro is defined;
- no decimal number is typed by hand in the prose.

The submission copy (`latex/main.pdf`) carries the group's names from a local, untracked
`latex/authors.tex`. The public copy has no student identifiers.

This file replaces the earlier markdown draft of the report. The PDF supersedes it, and every number in
the PDF is generated from `results/`.
