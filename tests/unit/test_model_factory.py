"""Model factory, checkpoint loading, AMP safety and the E1 self-test."""

import pytest
import torch
import torch.nn.functional as F

from src.eval.scores import psnr_from_mse
from src.ext.local_score import local_psnr, topk_mean
from src.models.mnad import MNAD, load_model

CONFIG = {
    "variant": "pred",
    "num_items": 4,
    "fdim": 8,
    "tau": 1.0,
    "use_memory": True,
    "margin": 1.0,
}


def test_from_config_matches_explicit_constructor():
    model = MNAD.from_config(CONFIG)
    assert model.variant == "pred"
    assert model.memory is not None
    assert model.memory.num_items == 4
    assert model.memory.distance == "mse"


def test_from_config_distance_override_changes_only_the_distance():
    base = MNAD.from_config(CONFIG)
    l2 = MNAD.from_config(CONFIG, distance="l2")
    assert l2.memory.distance == "l2"
    assert base.state_dict().keys() == l2.state_dict().keys()


def test_load_model_restores_memory_and_rejects_missing_items(tmp_path):
    model = MNAD.from_config(CONFIG)
    model.memory.items.copy_(F.normalize(torch.randn(4, 8), dim=1))
    path = tmp_path / "model.pt"
    torch.save({"model": model.state_dict(), "config": CONFIG}, path)
    loaded, checkpoint = load_model(path, torch.device("cpu"))
    assert not loaded.training
    assert torch.equal(loaded.memory.items, model.memory.items)
    assert checkpoint["config"] == CONFIG

    broken = {k: v for k, v in model.state_dict().items() if k != "memory.items"}
    torch.save({"model": broken, "config": CONFIG}, path)
    with pytest.raises(ValueError, match="memory.items"):
        load_model(path, torch.device("cpu"))


def test_memory_maths_stays_fp32_inside_autocast():
    model = MNAD.from_config(CONFIG).eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        result = model(torch.randn(1, 12, 64, 64), update_memory=False)
    assert result["qf"].dtype == torch.float32
    assert result["dist"].dtype == torch.float32


def test_e1_full_frame_settings_reproduce_the_global_paper_score():
    """Brief 10.2 self-test: frac=1.0 and a whole-frame patch equal the paper score."""
    torch.manual_seed(0)
    output = torch.rand(1, 3, 64, 64) * 2 - 1
    target = torch.rand(1, 3, 64, 64) * 2 - 1
    mse = F.mse_loss((output + 1) / 2, (target + 1) / 2).item()
    assert local_psnr(output, target, patch=64, stride=64) == pytest.approx(
        float(psnr_from_mse(mse)), rel=1e-5
    )
    dist_map = torch.rand(1, 8, 8)
    assert topk_mean(dist_map, 1.0) == pytest.approx(float(dist_map.mean()), rel=1e-6)
