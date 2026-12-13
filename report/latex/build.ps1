# Build the report from report/latex/.
#   1. Regenerates every number and table from results/.
#   2. Builds main.pdf (with authors.tex if present: the submission copy, kept local).
#   3. Builds ../MNAD-SA_report.pdf without student identifiers (the public copy in git).
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    Push-Location ../..
    python -m scripts.make_report_assets
    Pop-Location

    foreach ($pass in 1..3) {
        pdflatex -interaction=nonstopmode -halt-on-error main.tex | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "pdflatex failed on main.tex; see main.log" }
    }
    foreach ($pass in 1..3) {
        pdflatex -interaction=nonstopmode -halt-on-error -jobname=MNAD-SA_report "\def\publicbuild{1}\input{main.tex}" | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "pdflatex failed on the public build; see MNAD-SA_report.log" }
    }
    Move-Item -Force MNAD-SA_report.pdf ../MNAD-SA_report.pdf
    Remove-Item -ErrorAction SilentlyContinue MNAD-SA_report.aux, MNAD-SA_report.log, MNAD-SA_report.out, MNAD-SA_report.toc
    Write-Host "Built report/latex/main.pdf (submission) and report/MNAD-SA_report.pdf (public)."
}
finally {
    Pop-Location
}
