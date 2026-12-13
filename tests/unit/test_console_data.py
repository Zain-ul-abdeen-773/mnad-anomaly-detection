"""Console data layer and report-asset helpers: pure functions, no GPU, no UI."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from demo import console_data as data
from scripts import make_report_assets as assets


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


OPERATING_ROW = {
    "dataset": "avenue", "threshold_percentile": "99.5", "threshold": "0.7", "persistence_seconds": "0.5",
    "persistence_frames": "12", "fps_assumption": "25.0", "alerts": "4", "false_alarms": "1",
    "normal_hours": "0.1", "false_alarms_per_hour": "10.0", "events": "47", "events_detected": "4",
    "event_recall": "0.0851", "mean_alert_latency_s": "0.48",
}


def test_operating_point_lookup_matches_numerically_equal_strings() -> None:
    point = data.operating_point([OPERATING_ROW], "avenue", "99.50", "0.5")
    assert point is not None
    assert point["events_detected"] == 4 and point["events"] == 47
    assert point["normal_seconds"] == pytest.approx(360.0)
    assert data.operating_point([OPERATING_ROW], "ped2", "99.5", "0.5") is None


def test_operating_options_are_sorted_numerically() -> None:
    rows = [dict(OPERATING_ROW, threshold_percentile=p) for p in ("99.9", "90.0", "99.5")]
    percentiles, persistence = data.operating_options(rows, "avenue")
    assert percentiles == ["90.0", "99.5", "99.9"]
    assert persistence == ["0.5"]


def test_alert_table_reports_inclusive_duration() -> None:
    alert = {"alert_id": 1, "start_frame": 10, "raised_at_frame": 17, "end_frame": 88,
             "peak_frame": 34, "score": 0.8281, "confident": True}
    assert data.alert_table([alert]) == [["#001", 10, 17, 88, 79, 34, 0.828, "yes"]]


def test_headline_rows_pair_ours_with_paper(tmp_path: Path) -> None:
    _write_csv(tmp_path / "summary.csv", [
        {"run_name": "ped2_pred_mem_e2_s2020", "dataset": "ped2", "variant": "pred", "use_memory": "True",
         "seed": "2020", "configured_epochs": "2", "auc": "0.9"},
        {"run_name": "ped2_pred_mem_s2021", "dataset": "ped2", "variant": "pred", "use_memory": "True",
         "seed": "2021", "configured_epochs": "2", "auc": "0.8"},
    ])
    rows = data.headline_rows(tmp_path)
    assert rows == [["UCSD Ped2", "prediction", "memory", 2, 90.0, 97.0, -7.0]]


def test_missing_results_degrade_to_empty_tables(tmp_path: Path) -> None:
    assert data.headline_rows(tmp_path) == []
    assert data.speed_rows(tmp_path) == []
    assert data.operating_rows(tmp_path) == []
    assert "make_tables" in data.missing_note(tmp_path / "summary.csv", "python -m scripts.make_tables")


def test_sample_sources_and_dataset_routing(tmp_path: Path) -> None:
    for dataset, video in (("ped2", "01"), ("avenue", "05")):
        (tmp_path / dataset / "testing" / "frames" / video).mkdir(parents=True)
    sources = data.sample_sources(tmp_path)
    assert [label.split()[0] for label, _ in sources] == ["UCSD", "CUHK"]
    assert data.dataset_of(sources[1][1]) == "avenue"
    assert data.dataset_of(None) == "ped2"


def test_run_macro_names_are_letters_only() -> None:
    assert assets.run_macro("ped2_pred_mem_e20_s2020") == "PedPredMemTwenty"
    assert assets.run_macro("ped2_pred_nomem_s2022") == "PedPredNomemSeedC"


def test_signed_cells_get_true_minus_and_plain_cells_pass_through() -> None:
    assert assets._signed("-4.09") == "$-4.09$"
    assert assets._signed("+0.6") == "$+0.6$"
    assert assets._signed("4/47") == "4/47"
    assert assets._signed("P99.5") == "P99.5"


def test_macro_rejects_digits_and_duplicates() -> None:
    with pytest.raises(ValueError):
        assets.macro("auc2", 1)
    assets.macro("testOnlyMacro", "-1.5")
    try:
        assert assets._macros["testOnlyMacro"] == r"\ensuremath{-1.5}"
        with pytest.raises(ValueError):
            assets.macro("testOnlyMacro", 2)
    finally:
        del assets._macros["testOnlyMacro"]
