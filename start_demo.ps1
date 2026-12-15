# Live demo on this PC: the MNAD-SA web app with the trained models running in the browser.
# Usage (from the project folder):   .\start_demo.ps1
# Then the browser opens at http://localhost:5173 . Press Ctrl+C in this window to stop.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path web/node_modules)) { npm --prefix web ci }
if (-not (Test-Path web/public/models/ped2_pred_mem_e20.onnx)) { python -m scripts.fetch_web_models --fetch }

# The site's "Report" and "Viva guide" links: serve the local copies.
New-Item -ItemType Directory -Force web/public/downloads | Out-Null
$report = if (Test-Path report/latex/main.pdf) { "report/latex/main.pdf" } else { "report/MNAD-SA_report.pdf" }
Copy-Item -Force $report web/public/downloads/MNAD-SA_report.pdf
Copy-Item -Force report/viva_prep_guidebook.pdf web/public/downloads/viva_prep_guidebook.pdf

npm --prefix web run dev -- --port 5173 --open
