# Live demo on this PC: the MNAD-SA web app with the trained models running in the browser, plus the
# scoring API for the "Scoring server" option. Nothing needs the internet once the models are on disk.
# Usage: double-click start_demo.bat, or run  .\start_demo.ps1  from the project folder.
# The browser opens on the demo page and the Ped2 test clip starts by itself. Ready-made clips for
# "Your own video" are in uploads/. Ctrl+C in this window stops the site and the scoring API.
# If port 5173 is taken (an older dev server), the site moves to 5174 and the browser opens there.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Test-Up([string]$url) {
  try { (Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 $url).StatusCode -eq 200 } catch { $false }
}

# 1. Web dependencies, the two production models (ONNX) and the clips for "Your own video".
if (-not (Test-Path web/node_modules)) { npm --prefix web ci }
if (-not (Test-Path web/public/models/ped2_pred_mem_e20.onnx)) { python -m scripts.fetch_web_models --fetch }
if (-not (Test-Path uploads/01_ped2_cart_on_walkway.mp4)) { python -m scripts.make_upload_clips }

# 2. What the site links to: the report, the viva book and the previous site (served under legacy/).
New-Item -ItemType Directory -Force web/public/downloads | Out-Null
$report = if (Test-Path report/submission/MNAD-SA_Technical_Report.pdf) { "report/submission/MNAD-SA_Technical_Report.pdf" } else { "report/MNAD-SA_report.pdf" }
$viva = if (Test-Path report/submission/MNAD-SA_Viva_Book.pdf) { "report/submission/MNAD-SA_Viva_Book.pdf" } else { "report/viva_prep_guidebook.pdf" }
Copy-Item -Force $report web/public/downloads/MNAD-SA_report.pdf
Copy-Item -Force $viva web/public/downloads/viva_prep_guidebook.pdf
if (Test-Path web/public/legacy) { Remove-Item -Recurse -Force web/public/legacy }
Copy-Item -Recurse docs web/public/legacy
New-Item -ItemType Directory -Force web/public/legacy/downloads | Out-Null
Copy-Item -Force $report web/public/legacy/downloads/MNAD-SA_report.pdf
Copy-Item -Force $viva web/public/legacy/downloads/viva_prep_guidebook.pdf

# 3. The scoring API (PyTorch, local checkpoints, no downloads), in the background of this window. Its
#    output goes to a log file, not to a console: a click in a console window starts a text selection,
#    Windows then holds every write to that console, and a server that logs each request would freeze.
$api = $null
if (Test-Up "http://127.0.0.1:7860/health") {
  Write-Host "Scoring API already running on port 7860."
} else {
  $env:MNAD_OFFLINE = "1"
  $env:MNAD_CORS = (5173, 5174, 5175, 4173 | ForEach-Object { "http://localhost:$_,http://127.0.0.1:$_" }) -join ","
  $log = Join-Path $env:TEMP "mnad_api.log"
  $api = Start-Process python -ArgumentList "-m", "uvicorn", "serve.app:app", "--host", "127.0.0.1", "--port", "7860" `
    -WorkingDirectory $PSScriptRoot -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
  Write-Host "Scoring API starting on http://127.0.0.1:7860 (log: $log.err)."
}

# 4. Build the site (about 15 s) and serve exactly what GitHub Pages serves.
npm --prefix web run build
if ($LASTEXITCODE -ne 0) { throw "web build failed" }
try {
  npm --prefix web run preview -- --port 5173 --open "/#/demo"
} finally {
  if ($api -and -not $api.HasExited) { Stop-Process -Id $api.Id -Force }
}
