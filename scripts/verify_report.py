"""Validate the LaTeX report and the viva guidebook against the project's files.

Checks, in order:

1. ``report/latex/generated`` is up to date: regenerating it from ``results/``
   changes nothing.
2. Every ``\\includegraphics`` target and every ``Source:`` path exists.
3. Every macro the documents use is defined (generated macros that neither document
   uses are listed for information).
4. No number is typed by hand in the prose, except configuration constants and
   facts listed in ``ALLOWED`` below (each one with its reason).
5. The last LaTeX log of each document has no undefined references or citations.

Exit status is non-zero if any check fails, so the script can gate a release.

Usage::

    python -m scripts.verify_report
"""

from __future__ import annotations

import glob
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

LATEX = Path("report/latex")
DOCUMENTS = (LATEX / "main.tex", LATEX / "viva_guidebook.tex")
GENERATED = LATEX / "generated"
FIGURES = Path("report/figures")

# Numbers that may appear literally in the prose, with the reason.
ALLOWED: dict[str, str] = {
    "0.1": "loss weights lambda_c = lambda_s, top-k fraction (configuration)",
    "0.6": "score lambda for prediction (configuration)",
    "0.7": "score lambda for reconstruction; ensemble weight (configuration)",
    "0.3": "EMA alpha; ensemble weight; persistence option (configuration)",
    "0.5": "persistence option; localisation threshold (configuration)",
    "0.9": "collapse-warning level for the busiest-item share (monitoring constant)",
    "0.01": "gamma, the test-time update gate (configuration)",
    "0.005": "A5 sweep setting for gamma (configuration)",
    "0.02": "A5 sweep setting for gamma (configuration)",
    "1.0": "configuration values in the appendix listing",
    "2.5.1": "PyTorch version",
    "12.1": "CUDA version",
    "2.0": "configuration values in the appendix listing",
    "0.999": "Adam beta (configuration)",
    "99.5": "deployed threshold percentile (configuration)",
}


def strip_tex(text: str) -> str:
    """Remove comments, verbatim blocks, file paths, labels and references."""
    text = re.sub(r"(?<!\\)%.*", "", text)
    text = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", text, flags=re.S)
    text = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", "", text, flags=re.S)
    for command in ("file", "tabsrc", "src", "label", "ref", "cref", "Cref", "cite", "url", "texttt",
                    "input", "includegraphics", "bibitem", "usepackage", "definecolor", "graphicspath"):
        text = re.sub(rf"\\{command}(\[[^\]]*\])?\{{[^{{}}]*\}}", "", text)
    text = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", "", text, flags=re.S)
    # cross-references, not data: "Section 5.3", "Sections 8.4--8.5", "Appendix A.2 and A.3"
    reference = r"[A-Z]?\d+(?:\.\d+)*"
    text = re.sub(rf"\b(?:Sections?|Appendix)\s+{reference}(?:\s*(?:--|,|and)\s*{reference})*", "", text)
    text = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", text, flags=re.S)
    return text


def check_generated_current() -> list[str]:
    with tempfile.TemporaryDirectory() as backup:
        shutil.copytree(GENERATED, Path(backup) / "generated")
        subprocess.run([sys.executable, "-m", "scripts.make_report_assets"], check=True, capture_output=True)
        problems = []
        for fresh in sorted(GENERATED.glob("*.tex")):
            old = Path(backup) / "generated" / fresh.name
            if not old.is_file() or old.read_text(encoding="utf-8") != fresh.read_text(encoding="utf-8"):
                problems.append(f"generated/{fresh.name} was stale (now regenerated; rebuild the PDF)")
        return problems


def check_paths(text: str) -> list[str]:
    problems = []
    names = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text)
    names += re.findall(r"\\Visual\{([^}]+)\}", text)  # the viva book's figure walk-through macro
    for name in names:
        if name.startswith("#"):  # a macro parameter inside a definition, not a file
            continue
        if not (FIGURES / name).is_file():
            problems.append(f"missing figure {name}")
    for raw in re.findall(r"\\tabsrc\{([^}]+)\}", text):
        for part in raw.split(";"):
            path = part.strip().replace("\\_", "_").split(" ")[0]
            if not path or "{" in path or not path.startswith("results"):
                continue
            if not glob.glob(path):
                problems.append(f"missing source {path}")
    return problems


def check_macros(text: str) -> tuple[list[str], list[str]]:
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (GENERATED / "numbers.tex").read_text("utf-8")))
    used = set(re.findall(r"\\([A-Za-z]+)", text))
    unused = sorted(defined - used)
    # A macro that looks generated (camelCase with a known prefix) but is not defined.
    prefixes = ("auc", "distauc", "psnrauc", "paper", "seed", "lambda", "policy", "dist", "epoch", "eOne",
                "smooth", "online", "op", "fps", "ms", "minmax", "mem", "cal", "frames", "abnormal", "train",
                "robust", "half", "fpSixteen")
    undefined = sorted(m for m in used - defined if m.startswith(prefixes) and m[0].islower()
                       and any(c.isupper() for c in m) and m not in {"memory"} and not m.endswith("Txt"))
    return unused, undefined


def check_literals(text: str) -> list[str]:
    prose = strip_tex(text)
    body = prose[prose.find("\\begin{document}"):]
    findings = []
    for match in re.finditer(r"(?<![\w.\\{])(\d+\.\d+(?:\.\d+)?)(?!\w|\.\d)", body):
        value = match.group(1)
        if value in ALLOWED:
            continue
        context = body[max(0, match.start() - 50):match.end() + 30].replace("\n", " ")
        findings.append(f"{value}: ...{context}...")
    return findings


def check_log(document: Path) -> list[str]:
    log = document.with_suffix(".log")
    if not log.is_file():
        return [f"no LaTeX log for {document.name}; build it first"]
    text = log.read_text(encoding="utf-8", errors="replace")
    issues = re.findall(r"(Reference `[^']+' on page \d+ undefined|Citation `[^']+' on page \d+ undefined)", text)
    return sorted(set(issues))


def main() -> int:
    failed = False
    sections = [("generated assets current", check_generated_current())]
    all_used_unused: list[set[str]] = []
    for document in DOCUMENTS:
        text = document.read_text(encoding="utf-8")
        unused, undefined = check_macros(text)
        all_used_unused.append(set(unused))
        sections += [
            (f"{document.name}: figures and sources exist", check_paths(text)),
            (f"{document.name}: LaTeX references resolved", check_log(document)),
            (f"{document.name}: generated macros defined", [f"undefined macro \\{m}" for m in undefined]),
            (f"{document.name}: no hand-typed numbers", check_literals(text)),
        ]
    for title, problems in sections:
        status = "PASS" if not problems else "FAIL"
        failed |= bool(problems)
        print(f"[{status}] {title}")
        for problem in problems:
            print(f"        {problem}")
    unused_everywhere = sorted(set.intersection(*all_used_unused))
    if unused_everywhere:
        print(f"[INFO] {len(unused_everywhere)} generated macros are used in neither document: "
              f"{', '.join(unused_everywhere)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
