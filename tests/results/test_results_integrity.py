"""Brief Sections 7, 9 and 12: every logged number must follow from the saved artefacts.

These tests read ``results/``, ``data/frame_labels_*.npy``, ``checkpoints/``, the
generated report macros and the web-app data. They recompute each logged AUC,
table row and operating point from the raw per-frame PSNR and distance arrays
with independent code (sklearn and the brief's reference functions), so a
stale CSV, a mis-aligned label or a hand-edited number fails a test. They
skip when the result files are absent, for example in a fresh clone.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.eval.paper import PAPER_AUC
from src.eval.scores import align_labels, minmax, video_anomaly_score
from src.ext.online_score import ScoreCalibration
from src.ext.persistence import smooth_ema, smooth_gaussian
from src.utils.io import load_config

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
ABLATIONS = RESULTS / "ablations"
pytestmark = [
    pytest.mark.results,
    pytest.mark.skipif(not (RESULTS / "summary.csv").is_file(), reason="results/ not present"),
]
RUN_NAME = re.compile(r"^(ped2|avenue)_(pred|recon)_(mem|nomem)(?:_(m\d+|lam\d+|tau\d+|aug|lr2e4))?(?:_e(\d+))?_s(\d{4})$")
# Retraining ablations (configs/ablations/): the tag in the run name and the only settings it changes.
ABLATION_TAGS: dict[str, dict] = {
    "m5": {"num_items": 5}, "m20": {"num_items": 20}, "m50": {"num_items": 50},
    "lam0": {"lam_c": 0.0, "lam_s": 0.0}, "lam001": {"lam_c": 0.01, "lam_s": 0.01},
    "lam1": {"lam_c": 1.0, "lam_s": 1.0}, "tau05": {"tau": 0.5}, "tau01": {"tau": 0.1},
    "aug": {"augment": {"brightness": [0.7, 1.3], "max_noise_sigma": 0.05}}, "lr2e4": {"lr": 2e-4},
}


def ablation_tag(name: str) -> str | None:
    match = RUN_NAME.match(name)
    return match.group(4) if match else None


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


SUMMARY = read_csv(RESULTS / "summary.csv") if (RESULTS / "summary.csv").is_file() else []
RUNS = [row["run_name"] for row in SUMMARY]
BY_RUN = {row["run_name"]: row for row in SUMMARY}


def videos(archive) -> list[str]:
    return sorted({key.split("__", 1)[0] for key in archive.files if key.endswith("__psnr")})


class Run:
    """One evaluated run with its labels split per video (independently of the evaluator)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.metrics = json.loads((RESULTS / name / "metrics.json").read_text(encoding="utf-8"))
        self.info = json.loads((RESULTS / name / "run_info.json").read_text(encoding="utf-8"))
        self.config = self.info["config"]
        self.archive = np.load(RESULTS / name / "scores.npz")
        self.videos = videos(self.archive)
        labels = np.load(ROOT / "data" / f"frame_labels_{self.config['dataset']}.npy").reshape(-1)
        scored = sum(len(self.archive[f"{v}__psnr"]) for v in self.videos)
        self.offset = (len(labels) - scored) // len(self.videos)
        assert self.offset == (4 if self.config["variant"] == "pred" else 0)
        self.lengths = [len(self.archive[f"{v}__psnr"]) + self.offset for v in self.videos]
        assert sum(self.lengths) == len(labels)
        self.full_labels = labels
        self.labels, start = {}, 0
        for video, length in zip(self.videos, self.lengths):
            self.labels[video] = labels[start + self.offset : start + length]
            start += length

    def psnr(self, video: str) -> np.ndarray:
        return self.archive[f"{video}__psnr"]

    def dist(self, video: str) -> np.ndarray | None:
        return self.archive[f"{video}__dist"] if self.config["use_memory"] else None

    def score(self, video: str, lam: float | None = None) -> np.ndarray:
        lam = self.config["score_lambda"] if lam is None else lam
        return video_anomaly_score(self.psnr(video), self.dist(video), lam)

    def auc(self, scores: dict[str, np.ndarray]) -> float:
        return float(roc_auc_score(np.concatenate([self.labels[v] for v in self.videos]),
                                   np.concatenate([scores[v] for v in self.videos])))


_CACHE: dict[str, Run] = {}


def run(name: str) -> Run:
    if name not in _CACHE:
        _CACHE[name] = Run(name)
    return _CACHE[name]


def close(a, b, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


# Section 7: artefacts and naming ------------------------------------------------------------
def test_summary_lists_every_required_must_run():
    required = {f"{d}_{v}_{m}_e2_s2020" for d in ("ped2", "avenue") for v in ("pred", "recon") for m in ("mem", "nomem")}
    assert required <= set(RUNS)


@pytest.mark.parametrize("name", RUNS)
def test_each_run_has_its_artefacts_and_a_checkpoint(name):
    for file in ("metrics.json", "scores.npz", "run_info.json", "train_log.csv"):
        assert (RESULTS / name / file).is_file(), file
    assert list((ROOT / "checkpoints" / name).glob("*.pt")), "no checkpoint"


@pytest.mark.parametrize("name", RUNS)
def test_run_name_matches_its_configuration(name):
    match = RUN_NAME.match(name)
    assert match, name
    dataset, variant, memory, tag, epochs, seed = match.groups()
    assert tag is None or tag in ABLATION_TAGS, tag
    config = run(name).config
    assert (config["dataset"], config["variant"], config["use_memory"], config["seed"]) == \
        (dataset, variant, memory == "mem", int(seed))
    assert config["epochs"] == int(epochs or 2)
    assert run(name).info["epochs_done"] == config["epochs"]


@pytest.mark.parametrize("name", [n for n in RUNS if "_mem_" in n])
def test_memory_and_no_memory_configs_differ_only_in_the_memory_switch(name):
    """A1 is a controlled comparison: the no-memory run also has no memory losses (weights 0)."""
    partner = name.replace("_mem_", "_nomem_")
    if partner not in BY_RUN:
        pytest.skip(f"{partner} not run")
    first, second = dict(run(name).config), dict(run(partner).config)
    assert first.pop("use_memory") is True and second.pop("use_memory") is False
    assert (second.pop("lam_c"), second.pop("lam_s")) == (0.0, 0.0)
    first.pop("lam_c"), first.pop("lam_s")
    assert first == second


@pytest.mark.parametrize("name", RUNS)
def test_paper_hyperparameters_follow_the_brief_table(name):
    """Brief Section 5.1 table: reconstruction vs prediction settings."""
    config = run(name).config
    pred = config["variant"] == "pred"
    assert (config["fdim"], config["img_size"], config["batch_size"]) == (512, 256, 4)   # num_items: below
    assert config["t_length"] == (5 if pred else 1)
    assert config["betas"] == [0.9, 0.999] and config["margin"] == 1.0
    weight = (0.1 if pred else 0.01) if config["use_memory"] else 0.0
    expected = {"lam_c": weight, "lam_s": weight, "lr": 2e-4 if pred else 2e-5,
                "gamma": 0.01 if pred else 0.015, "score_lambda": 0.6 if pred else 0.7,
                "num_items": 10, "tau": 1.0}
    expected.update(ABLATION_TAGS.get(ablation_tag(name) or "", {}))
    assert {key: config.get(key) for key in expected} == expected


@pytest.mark.parametrize("name", [n for n in RUNS if ablation_tag(n)])
def test_ablation_config_differs_from_the_paper_config_only_in_its_tag(name):
    """A retraining ablation changes exactly the settings its name announces, nothing else."""
    tag = ablation_tag(name)
    dataset, variant, memory = name.split("_")[:3]
    base = load_config(ROOT / "configs" / f"{dataset}_{variant}_{memory}.yaml")
    config = dict(run(name).config)
    changed = {key for key in set(base) | set(config) if base.get(key) != config.get(key)}
    expected = set(ABLATION_TAGS[tag])
    if memory == "nomem":  # the no-memory partner of a tag keeps zero memory-loss weights
        expected -= {"lam_c", "lam_s"}
    assert changed == expected, changed


# Section 8: recompute every AUC from the raw arrays -----------------------------------------
@pytest.mark.parametrize("name", RUNS)
def test_stored_labels_equal_the_offset_aligned_ground_truth(name):
    r = run(name)
    expected = align_labels(r.full_labels, r.lengths, r.offset)
    np.testing.assert_array_equal(r.archive["labels"], expected)
    assert r.metrics["scored_frames"] == len(expected) == int(BY_RUN[name]["scored_frames"])


@pytest.mark.parametrize("name", RUNS)
def test_stored_scores_equal_a_per_video_recomputation(name):
    r = run(name)
    for video in r.videos:
        np.testing.assert_allclose(r.archive[f"{video}__score"], r.score(video), atol=1e-6)
    np.testing.assert_allclose(r.archive["scores"], np.concatenate([r.score(v) for v in r.videos]), atol=1e-6)


@pytest.mark.parametrize("name", RUNS)
def test_metrics_and_summary_aucs_are_recomputed_exactly(name):
    r = run(name)
    auc = r.auc({v: r.score(v) for v in r.videos})
    psnr_only = r.auc({v: 1 - minmax(r.psnr(v)) for v in r.videos})
    assert close(auc, r.metrics["auc"], 1e-6) and close(auc, BY_RUN[name]["auc"], 1e-6)
    assert close(psnr_only, r.metrics["auc_psnr_only"], 1e-6)
    if r.config["use_memory"]:
        dist_only = r.auc({v: minmax(r.dist(v)) for v in r.videos})
        assert close(dist_only, r.metrics["auc_dist_only"], 1e-6)
    else:
        assert r.metrics["auc_dist_only"] is None and BY_RUN[name]["auc_dist_only"] == ""
    per_video = {}
    for video in r.videos:
        y = r.labels[video]
        per_video[video] = float(roc_auc_score(y, r.score(video))) if np.unique(y).size == 2 else None
        if per_video[video] is None:
            assert r.metrics["per_video_auc"][video] is None
        else:
            assert close(per_video[video], r.metrics["per_video_auc"][video], 1e-6)
    valid = [v for v in per_video.values() if v is not None]
    assert close(np.mean(valid), r.metrics["macro_auc"], 1e-6)


def test_ped2_prediction_with_memory_clears_the_brief_sanity_floor():
    assert float(BY_RUN["ped2_pred_mem_e2_s2020"]["auc"]) > 0.80


def test_paper_reference_numbers_equal_the_brief_table():
    brief = {("ped2", "recon", False): 86.4, ("ped2", "recon", True): 90.2,
             ("ped2", "pred", False): 94.3, ("ped2", "pred", True): 97.0,
             ("avenue", "recon", False): 80.6, ("avenue", "recon", True): 82.8,
             ("avenue", "pred", False): 84.5, ("avenue", "pred", True): 88.5}
    assert PAPER_AUC == brief


# Section 9: ablation tables ------------------------------------------------------------------
def test_a1_rows_and_gain():
    rows = read_csv(ABLATIONS / "A1.csv")
    for row in rows:
        assert close(row["auc"], BY_RUN[row["run_name"]]["auc"])
    pairs = {}
    for row in rows:
        pairs.setdefault((row["dataset"], row["variant"], row["epochs"], row["seed"]), {})[row["setting"]] = row
    for pair in pairs.values():
        gain = float(pair["memory_on"]["auc"]) - float(pair["memory_off"]["auc"])
        assert close(pair["memory_on"]["memory_auc_gain"], gain)


def test_a4_lambda_sweep_end_points_and_default():
    rows = {float(r["lambda"]): r for r in read_csv(ABLATIONS / "A4.csv")}
    name = rows[0.6]["run_name"]
    r = run(name)
    assert close(rows[0.6]["auc"], BY_RUN[name]["auc"])
    assert close(rows[1.0]["auc"], BY_RUN[name]["auc_psnr_only"])
    assert close(rows[0.0]["auc"], BY_RUN[name]["auc_dist_only"])
    assert close(rows[0.2]["auc"], r.auc({v: r.score(v, 0.2) for v in r.videos}))


def test_a8_seed_rows_and_mean_sd():
    rows = read_csv(ABLATIONS / "A8.csv")
    for memory in ("True", "False"):
        seeds = [r for r in rows if r["memory"] == memory and r["seed"].isdigit()]
        assert sorted(r["seed"] for r in seeds) == ["2020", "2021", "2022"]
        values = [float(r["frame_auc"]) for r in seeds]
        for r in seeds:
            assert close(r["frame_auc"], BY_RUN[r["run"]]["auc"])
        summary = next(r for r in rows if r["memory"] == memory and not r["seed"].isdigit())
        mean, sd = (float(x) for x in summary["frame_auc"].split("±"))
        assert mean == pytest.approx(np.mean(values), abs=1e-6)
        assert sd == pytest.approx(np.std(values, ddof=1), abs=1e-6)


def test_a9_decomposition_matches_summary():
    for row in read_csv(ABLATIONS / "A9.csv"):
        summary = BY_RUN[row["run_name"]]
        assert close(row["auc_fused"], summary["auc"])
        assert close(row["auc_psnr_only"], summary["auc_psnr_only"])
        assert row["auc_dist_only"] == summary["auc_dist_only"] or close(row["auc_dist_only"], summary["auc_dist_only"])


def test_a7_mse_row_matches_the_run():
    rows = read_csv(ABLATIONS / "A7.csv")
    mse = next(r for r in rows if r["distance"].startswith("mse"))
    assert close(mse["auc"], BY_RUN[mse["run_name"]]["auc"])
    assert close(mse["auc_dist_only"], BY_RUN[mse["run_name"]]["auc_dist_only"])


def test_a5_covers_the_brief_settings_and_reuses_the_logged_run():
    rows = {r["setting"]: r for r in read_csv(ABLATIONS / "A5.csv")}
    assert set(rows) == {"gated_update", "gamma_0.005", "gamma_0.02", "gamma_inf", "no_update", "reset_per_video"}
    gated = rows["gated_update"]
    assert close(gated["auc"], BY_RUN[gated["run_name"]]["auc"]) and gated["gamma"] == "0.01"
    for name, row in rows.items():
        if name == "gated_update":
            continue
        logged = json.loads((ABLATIONS / "A5_runs" / name / "metrics.json").read_text(encoding="utf-8"))
        assert close(row["auc"], logged["auc"]) and logged["scored_frames"] == int(row["scored_frames"])
        assert logged["memory_update"] is (name != "no_update")
        assert logged["reset_per_video"] is (name == "reset_per_video")
        if "gamma" in logged:
            assert str(logged["gamma"]) == row["gamma"]


def test_e1_self_test_reproduces_the_paper_score():
    for row in read_csv(ABLATIONS / "E1_self_test.csv"):
        assert row["passed"] == "True"
        assert float(row["abs_auc_difference"]) < 1e-4
        assert close(row["paper_score_auc"], BY_RUN[row["run_name"]]["auc"])


@pytest.mark.parametrize("method,value", [("gaussian", "0"), ("gaussian", "2"), ("ema", "0.3"), ("ema", "1.0")])
def test_e2_smoothing_rows_recompute(method, value):
    row = next(r for r in read_csv(ABLATIONS / "E2.csv") if r["method"] == method and r["value"] == value)
    r = run(row["run_name"])
    smoother = smooth_gaussian if method == "gaussian" else smooth_ema
    assert close(row["auc"], r.auc({v: smoother(r.score(v), float(value)) for v in r.videos}), 1e-6)
    assert row["causal"] == str(method == "ema")


def test_e12_ensemble_rows_recompute():
    for row in read_csv(ABLATIONS / "E12.csv"):
        pred, recon = (run(n) for n in row["run_name"].split("+"))
        weight = float(row["prediction_weight"])
        fused = {v: weight * pred.score(v) + (1 - weight) * recon.score(v)[pred.offset:] for v in pred.videos}
        assert close(row["auc"], pred.auc(fused), 1e-6)


# Section 11: calibration and operating curve -------------------------------------------------
CALIBRATIONS = {"ped2": ("calibration_ped2_e20.json", "ped2_pred_mem_e20_s2020", 15.0),
                "avenue": ("calibration_avenue_e2.json", "avenue_pred_mem_e2_s2020", 25.0)}


def calibration(dataset: str) -> tuple[dict, ScoreCalibration]:
    payload = json.loads((RESULTS / CALIBRATIONS[dataset][0]).read_text(encoding="utf-8"))
    return payload, ScoreCalibration(payload["psnr_low"], payload["psnr_high"], payload["distance_low"],
                                     payload["distance_high"], payload["score_lambda"])


@pytest.mark.parametrize("dataset", CALIBRATIONS)
def test_calibration_uses_normal_training_footage_only(dataset):
    payload, _ = calibration(dataset)
    assert payload["source_split"] == "training"
    assert payload["source_videos"] == ["01", "02"]
    values = [payload["score_percentiles"][k] for k in sorted(payload["score_percentiles"], key=float)]
    assert values == sorted(values)
    assert payload["threshold"] == payload["score_percentiles"]["99.5"]
    assert payload["psnr_low"] < payload["psnr_high"] and payload["distance_low"] < payload["distance_high"]


def reference_alerts(scores, thr, k):
    """The brief's Section 11.2 reference code (no cooldown)."""
    release, alerts, count, active, start, raised = 0.8 * thr, [], 0, False, 0, 0
    for t, s in enumerate(scores):
        if not active:
            count = count + 1 if s >= thr else 0
            if count >= k:
                active, start, raised = True, t - k + 1, t
        elif s < release:
            alerts.append((start, raised, t - 1))
            active, count = False, 0
    if active:
        alerts.append((start, raised, len(scores) - 1))
    return alerts


def reference_counts(alerts, labels):
    events, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            if labels[start] == 1:
                events.append((start, i - 1))
            start = i
    hit = [any(a <= e and s <= c for s, e in events) for a, _, c in alerts]
    detected = sum(any(a <= e and s <= c for a, _, c in alerts) for s, e in events)
    return len(alerts) - sum(hit), len(events), detected


def test_operating_curve_is_recomputed_independently():
    rows = read_csv(RESULTS / "analysis" / "operating_curve.csv")
    assert len(rows) == 36
    streams = {}
    for dataset, (_, name, _fps) in CALIBRATIONS.items():
        _, cal = calibration(dataset)
        r = run(name)
        streams[dataset] = (r, {v: smooth_ema(np.array([cal.score(p, d) for p, d in zip(r.psnr(v), r.dist(v))]), 0.3)
                                for v in r.videos})
    for row in rows:
        r, smooth = streams[row["dataset"]]
        fps = CALIBRATIONS[row["dataset"]][2]
        k = int(row["persistence_frames"])
        assert k == max(1, round(float(row["persistence_seconds"]) * fps))
        totals = np.zeros(4, dtype=int)
        normal_frames = 0
        for start_index, video in enumerate(r.videos):
            full = r.full_labels[sum(r.lengths[:start_index]): sum(r.lengths[:start_index + 1])]
            alerts = [(a + 4, b + 4, c + 4) for a, b, c in reference_alerts(smooth[video], float(row["threshold"]), k)]
            false_alarms, events, detected = reference_counts(alerts, full)
            totals += (len(alerts), false_alarms, events, detected)
            normal_frames += int((full == 0).sum())
        assert list(totals) == [int(row[k]) for k in ("alerts", "false_alarms", "events", "events_detected")], row
        assert float(row["normal_hours"]) == pytest.approx(normal_frames / fps / 3600)


def test_online_price_offline_auc_is_the_logged_run_auc():
    for row in read_csv(RESULTS / "analysis" / "online_price.csv"):
        assert close(row["auc_offline_minmax"], BY_RUN[row["run_name"]]["auc"], 1e-6)
        price = 100 * (float(row["auc_offline_minmax"]) - float(row["auc_online_calibrated_ema"]))
        assert float(row["online_price_points"]) == pytest.approx(price)


def test_per_video_alert_file_sums_to_the_operating_point():
    payload = json.loads((RESULTS / "alert_metrics_ped2_e20.json").read_text(encoding="utf-8"))
    curve = next(r for r in read_csv(RESULTS / "analysis" / "operating_curve.csv")
                 if r["dataset"] == "ped2" and float(r["threshold_percentile"]) == payload["threshold_percentile"]
                 and float(r["persistence_seconds"]) == payload["persistence_seconds"])
    for key in ("false_alarms", "events", "events_detected"):
        assert sum(v[key] for v in payload["videos"]) == int(curve[key])
    assert sum(v["alert_count"] for v in payload["videos"]) == int(curve["alerts"])


# Section 12: report and web app read the same numbers ----------------------------------------
NUMBERS = ROOT / "report" / "latex" / "generated" / "numbers.tex"


def macros() -> dict[str, str]:
    text = NUMBERS.read_text(encoding="utf-8")
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", text))


@pytest.mark.skipif(not NUMBERS.is_file(), reason="report assets not generated")
@pytest.mark.parametrize("macro,run_name", [("aucPedPredMemTwo", "ped2_pred_mem_e2_s2020"),
                                            ("aucPedPredNomemTwenty", "ped2_pred_nomem_e20_s2020"),
                                            ("aucAvenuePredMemTwo", "avenue_pred_mem_e2_s2020"),
                                            ("aucPedReconMemTwo", "ped2_recon_mem_e2_s2020")])
def test_report_macros_equal_the_results(macro, run_name):
    assert macros()[macro] == f"{100 * float(BY_RUN[run_name]['auc']):.2f}"


@pytest.mark.skipif(not NUMBERS.is_file(), reason="report assets not generated")
def test_report_verification_passes():
    import scripts.verify_report as verify

    assert verify.main() == 0


STREAMS = ROOT / "docs" / "data"


def site_stream(dataset: str) -> dict:
    path = STREAMS / f"stream_{dataset}.json"
    if not path.is_file():
        pytest.skip("site data not built")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("dataset", ["ped2", "avenue"])
def test_web_app_stream_data_matches_the_run(dataset):
    payload = site_stream(dataset)
    r = run(CALIBRATIONS[dataset][1])
    assert payload["run"] == r.name and payload["offset"] == r.offset == 4
    assert payload["fps"] == CALIBRATIONS[dataset][2] and payload["ema_alpha"] == 0.3
    assert list(payload["videos"]) == r.videos
    cal, _ = calibration(dataset)
    assert payload["calibration"]["percentiles"] == cal["score_percentiles"]
    start = 0
    for video, length in zip(r.videos, r.lengths):
        entry = payload["videos"][video]
        np.testing.assert_allclose(entry["psnr"], r.psnr(video), rtol=1e-6)
        np.testing.assert_allclose(entry["dist"], r.dist(video), rtol=1e-6)
        np.testing.assert_allclose(entry["offline"], r.score(video), atol=5e-5 + 1e-9)  # stored to 4 d.p. for display
        np.testing.assert_array_equal(entry["labels"], r.full_labels[start:start + length])
        start += length


def test_web_app_data_reproduces_every_operating_point():
    """What the web app's self-check claims, checked here from its own (rounded) data."""
    rows = read_csv(RESULTS / "analysis" / "operating_curve.csv")
    for dataset in ("ped2", "avenue"):
        payload = site_stream(dataset)
        c = payload["calibration"]
        cal = ScoreCalibration(c["psnr_low"], c["psnr_high"], c["distance_low"], c["distance_high"], c["lambda"])
        smooth = {v: smooth_ema(np.array([cal.score(p, d) for p, d in zip(e["psnr"], e["dist"])]), 0.3)
                  for v, e in payload["videos"].items()}
        for row in (r for r in rows if r["dataset"] == dataset):
            k = int(row["persistence_frames"])
            totals = np.zeros(3, dtype=int)
            for video, entry in payload["videos"].items():
                alerts = [(a + 4, b + 4, c + 4) for a, b, c in reference_alerts(smooth[video], float(row["threshold"]), k)]
                totals += reference_counts(alerts, entry["labels"])
            assert list(totals) == [int(row[key]) for key in ("false_alarms", "events", "events_detected")], row


AUTHORS = ROOT / "report" / "latex" / "authors.tex"


@pytest.mark.skipif(not AUTHORS.is_file(), reason="local authors file absent")
def test_public_pdfs_contain_no_student_ids():
    fitz = pytest.importorskip("fitz")
    ids = re.findall(r"\d{5,}", AUTHORS.read_text(encoding="utf-8"))
    assert ids
    pdfs = list((ROOT / "report").glob("*.pdf")) + list((ROOT / "docs" / "downloads").glob("*.pdf"))
    assert pdfs
    for pdf in pdfs:
        with fitz.open(pdf) as document:
            text = "".join(page.get_text() for page in document)
        for student_id in ids:
            assert student_id not in text, pdf.name


# Section 11.3: localisation against the Ped2 pixel masks -------------------------------------
LOCALISATION = RESULTS / "analysis" / "localisation_ped2.csv"


@pytest.mark.skipif(not LOCALISATION.is_file(), reason="localisation not evaluated")
def test_localisation_alert_counts_match_the_operating_curve():
    curve = {(float(r["threshold_percentile"]), float(r["persistence_seconds"])): r
             for r in read_csv(RESULTS / "analysis" / "operating_curve.csv") if r["dataset"] == "ped2"}
    rows = [r for r in read_csv(LOCALISATION) if r["threshold_percentile"]]
    assert len(rows) == 2 * len(curve)
    for row in rows:
        point = curve[(float(row["threshold_percentile"]), float(row["persistence_seconds"]))]
        assert int(row["alerts"]) == int(point["alerts"])
        if row["frame_set"].startswith("peak"):
            assert int(row["frames"]) == int(point["alerts"])
        if int(row["frames"]):
            for key in ("confident_rate", "hit_rate", "iou03_rate", "mean_iou"):
                assert 0.0 <= float(row[key]) <= 1.0
            assert float(row["iou03_rate"]) <= 1.0 and int(row["frames_with_gt"]) <= int(row["frames"])


@pytest.mark.skipif(not LOCALISATION.is_file(), reason="localisation not evaluated")
def test_localisation_reference_covers_every_abnormal_ped2_frame():
    reference = read_csv(LOCALISATION)[0]
    r = run("ped2_pred_mem_e20_s2020")
    assert int(reference["frames"]) == int(sum(r.labels[v].sum() for v in r.videos))


@pytest.mark.skipif(not (RESULTS / "analysis" / "localisation_ped2_default_frames.csv").is_file(),
                    reason="localisation not evaluated")
def test_localisation_default_frames_lie_inside_the_default_alerts():
    frames = read_csv(RESULTS / "analysis" / "localisation_ped2_default_frames.csv")
    payload = json.loads((RESULTS / "alert_metrics_ped2_e20.json").read_text(encoding="utf-8"))
    alerting_videos = {v["video"] for v in payload["videos"] if v["alert_count"]}
    assert {f["video"] for f in frames} == alerting_videos
    for f in frames:
        hit, iou = f["hit"] == "True", float(f["iou"])
        assert (f["iou_hit"] == "True") == (iou >= 0.3)
        assert f["has_gt"] == "True" or not hit


# Deeper analyses (scripts/deep_analysis.py) and retraining ablations -----------------------
ANALYSIS = RESULTS / "analysis"


@pytest.mark.skipif(not (ANALYSIS / "bootstrap_auc.csv").is_file(), reason="bootstrap not run")
def test_bootstrap_point_estimates_are_the_logged_aucs_inside_their_intervals():
    for row in read_csv(ANALYSIS / "bootstrap_auc.csv"):
        assert close(row["auc"], BY_RUN[row["run_name"]]["auc"], 1e-12)
        assert float(row["ci_low"]) <= float(row["auc"]) <= float(row["ci_high"])
    for row in read_csv(ANALYSIS / "bootstrap_gain.csv"):
        gain = float(BY_RUN[row["memory_run"]]["auc"]) - float(BY_RUN[row["no_memory_run"]]["auc"])
        assert close(row["gain"], gain, 1e-12)
        assert float(row["ci_low"]) <= gain <= float(row["ci_high"])


@pytest.mark.skipif(not (ANALYSIS / "persistence_claim.csv").is_file(), reason="dense sweep not run")
def test_persistence_claim_is_the_minimum_over_the_dense_sweep():
    dense = read_csv(ANALYSIS / "operating_dense.csv")
    for row in read_csv(ANALYSIS / "persistence_claim.csv"):
        for seconds, column in ((0.0, "min_false_alarms_0s"), (0.5, "min_false_alarms_0.5s"),
                                (1.0, "min_false_alarms_1s")):
            reach = [int(d["false_alarms"]) for d in dense if d["dataset"] == row["dataset"]
                     and float(d["persistence_seconds"]) == seconds
                     and float(d["event_recall"]) >= float(row["recall_at_least"]) - 1e-12]
            assert row[column] == (str(min(reach)) if reach else "")


@pytest.mark.skipif(not (ANALYSIS / "label_sensitivity_avenue.csv").is_file(), reason="not run")
def test_label_sensitivity_official_column_is_the_logged_auc():
    for row in read_csv(ANALYSIS / "label_sensitivity_avenue.csv"):
        assert float(row["auc_official"]) == pytest.approx(100 * float(BY_RUN[row["run"]]["auc"]), abs=0.005)
        r = run(row["run"])
        mask = np.load(ROOT / "data" / "frame_labels_avenue_cuhk_mask.npy").reshape(-1)
        relabelled = align_labels(mask, r.lengths, r.offset)
        flat = np.concatenate([r.archive[f"{v}__score"] for v in r.videos])
        assert float(row["auc_mask_labels"]) == pytest.approx(100 * roc_auc_score(relabelled, flat), abs=0.005)


@pytest.mark.parametrize("ablation", ["A2", "A3", "A6", "recon_lr"])
def test_retraining_ablation_rows_are_the_logged_runs(ablation):
    path = ABLATIONS / f"{ablation}.csv"
    if not path.is_file():
        pytest.skip("not collected")
    rows = read_csv(path)
    assert rows
    for row in rows:
        assert close(row["auc"], BY_RUN[row["run_name"]]["auc"], 1e-12)
        assert close(row["auc_psnr_only"], BY_RUN[row["run_name"]]["auc_psnr_only"], 1e-12)
        assert int(row["epochs"]) == 2 and int(row["seed"]) == 2020


@pytest.mark.skipif(not (ABLATIONS / "E4.csv").is_file(), reason="E4 not run")
def test_e4_grid_is_complete_and_its_clean_rows_are_the_logged_runs():
    rows = read_csv(ABLATIONS / "E4.csv")
    grid = {(r["condition"], r["level"]) for r in rows if r["condition"] != "clean"}
    assert grid == {("noise", "0.02"), ("noise", "0.05"), ("noise", "0.1"), ("brightness", "0.6"),
                    ("brightness", "0.8"), ("brightness", "1.2"), ("brightness", "1.5"), ("blur", "3"),
                    ("blur", "5"), ("blur", "9"), ("jpeg", "70"), ("jpeg", "40"), ("jpeg", "20")}
    models = {r["run"] for r in rows}
    for model in models:
        assert sum(r["run"] == model for r in rows) == len(grid) + 1
    for row in (r for r in rows if r["condition"] == "clean"):
        assert close(row["auc"], BY_RUN[row["run"]]["auc"], 1e-12)
