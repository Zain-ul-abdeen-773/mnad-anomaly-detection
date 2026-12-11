import json

import numpy as np
import torch
import yaml

from src.evaluate import evaluate_checkpoint
from src.train import train


def test_synthetic_train_checkpoint_and_evaluation(
    mini_dataset, tmp_path, monkeypatch
):
    dataset_root, labels_path = mini_dataset
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = {
        "dataset": "ped2",
        "variant": "pred",
        "use_memory": True,
        "num_items": 3,
        "fdim": 8,
        "tau": 1.0,
        "t_length": 5,
        "img_size": 32,
        "batch_size": 2,
        "epochs": 1,
        "lr": 1e-3,
        "betas": [0.9, 0.999],
        "lam_c": 0.1,
        "lam_s": 0.1,
        "margin": 1.0,
        "seed": 2020,
        "score_lambda": 0.6,
        "gamma": 0.01,
        "amp": False,
        "num_workers": 0,
    }
    config_path = tmp_path / "mini.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    train(
        config_path,
        run_name="synthetic_pred_mem_e1_s2020",
        dataset_root=dataset_root,
        max_iters=1,
    )
    checkpoint = (
        tmp_path
        / "checkpoints"
        / "synthetic_pred_mem_e1_s2020"
        / "last.pt"
    )
    run_info = json.loads(
        (
            tmp_path
            / "results"
            / "synthetic_pred_mem_e1_s2020"
            / "run_info.json"
        ).read_text(encoding="utf-8")
    )
    assert checkpoint.is_file()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert "memory.items" in saved["model"]
    assert run_info["epochs_done"] == 1
    assert run_info["final_loss"] is not None

    metrics = evaluate_checkpoint(
        checkpoint,
        dataset_root,
        labels_path,
    )
    assert metrics["scored_frames"] == len(np.load(labels_path)) - 4 * 2
    assert metrics["auc"] is not None
    scores = np.load(
        tmp_path
        / "results"
        / "synthetic_pred_mem_e1_s2020"
        / "scores.npz"
    )
    assert len(scores["scores"]) == metrics["scored_frames"]
