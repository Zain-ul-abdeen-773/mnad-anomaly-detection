"""Brief Section 12: the report-verification and site-building helpers do what they claim."""

from __future__ import annotations

import numpy as np

from scripts.build_site import _sig, report_numbers
from scripts.verify_report import ALLOWED, check_literals, strip_tex


def doc(body: str) -> str:
    return "\\documentclass{article}\n\\begin{document}\n" + body + "\n\\end{document}\n"


def test_a_hand_typed_number_in_prose_is_flagged():
    findings = check_literals(doc("Our model reaches 93.76 percent AUC."))
    assert len(findings) == 1 and findings[0].startswith("93.76")


def test_macros_configuration_constants_and_cross_references_are_not_flagged():
    text = doc("AUC \\aucPedPredMemTwo{} with $\\lambda=0.6$, see Section 5.3 and Appendix A.2, "
               "\\ref{tab:x}, \\cite{park2020}, \\texttt{lr=2e-4}, \\file{results/a_1.5.csv}. % 12.34 in a comment\n"
               "\\begin{verbatim}python run.py --sigma 7.25\\end{verbatim}")
    assert check_literals(text) == []


def test_tikz_coordinates_are_ignored():
    assert check_literals(doc("\\begin{tikzpicture}\\draw (0.24,1.75) -- (3.5,2.25);\\end{tikzpicture}")) == []


def test_every_allowed_literal_has_a_reason():
    assert all(reason.strip() for reason in ALLOWED.values())


def test_strip_tex_keeps_escaped_percent_signs():
    assert "50\\%" in strip_tex("a rate of 50\\% here % but not 7.5 here")
    assert "7.5" not in strip_tex("a rate of 50\\% here % but not 7.5 here")


def test_site_numbers_are_parsed_from_the_generated_macros(tmp_path):
    path = tmp_path / "numbers.tex"
    path.write_text("\\newcommand{\\aucX}{93.76}\n\\newcommand{\\gainY}{\\ensuremath{-1.25}}\n"
                    "\\newcommand{\\gainYTxt}{\\textminus1.25}\n\\newcommand{\\framesZ}{15{,}324}\n",
                    encoding="utf-8")
    assert report_numbers(path) == {"aucX": "93.76", "gainY": "\u22121.25", "framesZ": "15,324"}


def test_significant_digit_rounding_keeps_tiny_memory_distances():
    values = np.array([1.0239934101718965e-06, 37.82541822926844, 0.0])
    assert _sig(values) == [1.023993e-06, 37.82542, 0.0]
    assert np.allclose(_sig(values), values, rtol=1e-6)
