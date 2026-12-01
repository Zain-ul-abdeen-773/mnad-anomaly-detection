import json

from src.analysis.eda import run_eda


def test_eda_writes_summary_tables_and_figures(mini_dataset, tmp_path):
    dataset_root, labels = mini_dataset
    result = run_eda(
        dataset_root,
        "ped2",
        labels,
        output_root=tmp_path / "eda",
        max_frames_per_video=4,
    )
    output = tmp_path / "eda" / "ped2"
    assert result["train_videos"] == 2
    assert result["test_videos"] == 2
    assert result["label_counts"]["abnormal_frames"] == 3
    assert (output / "video_summary.csv").is_file()
    assert (output / "frame_sample_stats.csv").is_file()
    assert (output / "dataset_summary.json").is_file()
    summary = json.loads((output / "dataset_summary.json").read_text())
    assert summary["decoded_sampled_frames"] > 0
    assert len(summary["available_graphs"]) >= 8


def test_eda_rejects_misaligned_labels(mini_dataset, tmp_path):
    from pathlib import Path

    import numpy as np
    import pytest

    dataset_root, _ = mini_dataset
    bad_labels = tmp_path / "bad_labels.npy"
    np.save(bad_labels, np.zeros(3, dtype=np.uint8))
    with pytest.raises(ValueError, match="Label/frame count mismatch"):
        run_eda(
            dataset_root,
            "ped2",
            bad_labels,
            output_root=tmp_path / "eda",
        )
