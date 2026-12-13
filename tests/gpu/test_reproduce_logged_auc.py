"""Brief Section 13 (reproducibility): re-running the evaluator on a saved checkpoint
reproduces the AUC that was logged for it. Needs CUDA, the checkpoint and the Ped2 frames."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.evaluate import evaluate_checkpoint

ROOT = Path(__file__).resolve().parents[2]
RUN = "ped2_pred_mem_e2_s2020"
CHECKPOINT = ROOT / "checkpoints" / RUN / "best.pt"
LOGGED = ROOT / "results" / RUN / "metrics.json"


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.results
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.skipif(not (CHECKPOINT.is_file() and LOGGED.is_file() and (ROOT / "dataset" / "ped2" / "testing").is_dir()),
                    reason="checkpoint, logged metrics or Ped2 frames absent")
def test_re_evaluating_the_checkpoint_reproduces_the_logged_auc(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    logged = json.loads(LOGGED.read_text(encoding="utf-8"))
    fresh = evaluate_checkpoint(CHECKPOINT, ROOT / "dataset", ROOT / "data" / "frame_labels_ped2.npy",
                                output_dir=tmp_path)
    assert fresh["scored_frames"] == logged["scored_frames"]
    assert fresh["auc"] == pytest.approx(logged["auc"], abs=2e-4)
    assert fresh["macro_auc"] == pytest.approx(logged["macro_auc"], abs=5e-4)
    stored = np.load(ROOT / "results" / RUN / "scores.npz")
    np.testing.assert_array_equal(np.load(tmp_path / "scores.npz")["labels"], stored["labels"])
