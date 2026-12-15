# Build the report from report/latex/.
#   1. Regenerates every number and table from results/.
#   2. Builds main.pdf (with authors.tex if present: the submission copy, kept local).
#   3. Builds ../MNAD-SA_report.pdf without student identifiers (the public copy in git).
#   4. Builds ../viva_prep_guidebook.pdf (no identifiers in it).
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    Push-Location ../..
    python -m scripts.make_report_assets
    if ($LASTEXITCODE -ne 0) { throw "make_report_assets failed" }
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
    foreach ($pass in 1..3) {
        pdflatex -interaction=nonstopmode -halt-on-error viva_guidebook.tex | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "pdflatex failed on viva_guidebook.tex; see viva_guidebook.log" }
    }
    Copy-Item -Force viva_guidebook.pdf ../viva_prep_guidebook.pdf
    # The copy to submit: with names and IDs when authors.tex exists (gitignored folder).
    New-Item -ItemType Directory -Force ../submission | Out-Null
    Copy-Item -Force main.pdf ../submission/MNAD-SA_Technical_Report.pdf
    Copy-Item -Force viva_guidebook.pdf ../submission/MNAD-SA_Viva_Book.pdf
    Write-Host "Built report/submission/ (to submit), report/MNAD-SA_report.pdf and report/viva_prep_guidebook.pdf (public)."
}
finally {
    Pop-Location
}
