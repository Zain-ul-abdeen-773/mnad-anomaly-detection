"""The hosted web app replays the streaming pipeline in JavaScript (docs/assets/pipeline.js).

These tests run that file in Node on random inputs and require the same answers
as the Python that produced the logged results. Skipped when Node is missing.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.ext.adaptive_threshold import alert_metrics
from src.ext.online_score import ScoreCalibration
from src.ext.persistence import persistence_alerts, smooth_ema

PIPELINE = Path(__file__).resolve().parents[2] / "docs" / "assets" / "pipeline.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None or not PIPELINE.is_file(), reason="needs Node and docs/assets/pipeline.js")

RUNNER = """
const p = require(process.argv[1]);
const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const out = cases.map((c) => {
  const fused = c.psnr.map((v, i) => p.fusedScore(v, c.dist[i], c.cal));
  const smooth = p.ema(fused, c.alpha);
  const alerts = p.persistenceAlerts(smooth, c.threshold, c.k);
  return { fused, smooth, alerts, metrics: p.alertMetrics(alerts, c.labels, c.fps),
           frames: c.seconds.map((s) => p.framesFor(s, c.fps)),
           rounded: c.halves.map(p.roundHalfEven) };
});
process.stdout.write(JSON.stringify(out));
"""


def run_node(cases: list[dict]) -> list[dict]:
    result = subprocess.run([NODE, "-e", RUNNER, str(PIPELINE)], input=json.dumps(cases),
                            capture_output=True, text=True, check=True, timeout=120)
    return json.loads(result.stdout)


def make_cases(count: int = 300) -> list[dict]:
    rng = np.random.default_rng(31)
    cases = []
    for _ in range(count):
        length = int(rng.integers(10, 200))
        drift = np.cumsum(rng.normal(0, 0.6, length))
        labels = (np.convolve(rng.random(length), np.ones(9) / 9, "same") > 0.55).astype(int)
        cases.append({
            "psnr": (30 + drift - 4 * labels).tolist(),
            "dist": (rng.random(length) * 0.3 + 0.2 * labels).tolist(),
            "labels": labels.tolist(),
            "cal": {"psnr_low": 24.0, "psnr_high": 38.0, "distance_low": 0.05,
                    "distance_high": 0.45, "lambda": 0.6},
            "alpha": 0.3,
            "threshold": float(rng.uniform(0.2, 0.8)),
            "k": int(rng.integers(1, 26)),
            "fps": float(rng.choice([15.0, 25.0])),
            "seconds": [0.3, 0.5, 1.0, 0.1, 0.7],
            "halves": [0.5, 1.5, 2.5, 3.5, 4.5, 7.5, -0.5, -1.5, 2.4, 2.6],
        })
    return cases


@pytest.fixture(scope="module")
def node_results():
    cases = make_cases()
    return cases, run_node(cases)


def test_fused_score_and_ema_match_python(node_results):
    for case, js in zip(*node_results):
        c = case["cal"]
        calibration = ScoreCalibration(c["psnr_low"], c["psnr_high"], c["distance_low"], c["distance_high"], c["lambda"])
        fused = np.array([calibration.score(p, d) for p, d in zip(case["psnr"], case["dist"])])
        np.testing.assert_allclose(js["fused"], fused, rtol=0, atol=1e-12)
        np.testing.assert_allclose(js["smooth"], smooth_ema(fused, case["alpha"]), rtol=0, atol=1e-12)


def test_persistence_alerts_match_python_exactly(node_results):
    for case, js in zip(*node_results):
        python = persistence_alerts(np.array(js["smooth"]), case["threshold"], case["k"])
        assert [tuple(a) for a in js["alerts"]] == python


def test_alert_metrics_match_python(node_results):
    for case, js in zip(*node_results):
        python = alert_metrics([tuple(a) for a in js["alerts"]], np.array(case["labels"]), case["fps"])
        for key in ("false_alarms", "events", "events_detected"):
            assert js["metrics"][key] == python[key]
        assert js["metrics"]["normal_seconds"] == pytest.approx(python["normal_hours"] * 3600)


def test_persistence_frames_use_python_round_half_to_even(node_results):
    for case, js in zip(*node_results):
        assert js["frames"] == [max(1, round(s * case["fps"])) for s in case["seconds"]]
        assert js["rounded"] == [round(x) for x in case["halves"]]
