"""Published reference numbers from Park et al., CVPR 2020 (Table 1).

These are the only hand-typed numbers in the project. They are always
labelled "paper" wherever they are shown, and are never mixed into our own
results. Keys are ``(dataset, variant, use_memory)``; values are frame-level
ROC AUC in percent.
"""

from __future__ import annotations

PAPER_AUC: dict[tuple[str, str, bool], float] = {
    ("ped2", "recon", False): 86.4,
    ("ped2", "recon", True): 90.2,
    ("ped2", "pred", False): 94.3,
    ("ped2", "pred", True): 97.0,
    ("avenue", "recon", False): 80.6,
    ("avenue", "recon", True): 82.8,
    ("avenue", "pred", False): 84.5,
    ("avenue", "pred", True): 88.5,
}

PAPER_CITATION = "Park, Noh and Ham, Learning Memory-guided Normality for Anomaly Detection, CVPR 2020"
