"""Brief Section 5.8: the ten unit tests that must pass before training (Phase 2).

Each test is numbered as in the brief. Where an older test in ``test_model.py``
or ``test_memory.py`` covers part of a requirement, this file adds the parts it
did not check (batch size 2, the reconstruction memory branch, compactness = 0
on exact queries, every parameter receiving a gradient, the memory changing in
training mode and not in evaluation mode, determinism of a memory model).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.eval.metrics import safe_auc
from src.eval.scores import align_labels, minmax
from src.models.memory import MemoryModule
from src.models.mnad import MNAD, load_model
from src.utils.seed import set_seed

SMALL = {"num_items": 4, "fdim": 16}


# 1. Shapes ---------------------------------------------------------------------------
@pytest.mark.slow
def test_1_prediction_shapes_at_paper_resolution_and_batch_two():
    model = MNAD(variant="pred", num_items=10, fdim=512, use_memory=True).eval()
    with torch.no_grad():
        result = model(torch.randn(2, 12, 256, 256), update_memory=False)
    assert result["out"].shape == (2, 3, 256, 256)
    assert result["z"].shape == (2, 1024, 32, 32)
    assert result["dist_map"].shape == (2, 32, 32)
    assert result["dist"].shape == (2,)


@pytest.mark.slow
def test_1_reconstruction_shapes_with_memory_at_paper_resolution():
    model = MNAD(variant="recon", num_items=10, fdim=512, use_memory=True).eval()
    with torch.no_grad():
        result = model(torch.randn(2, 3, 256, 256), update_memory=False)
    assert result["out"].shape == (2, 3, 256, 256)
    assert result["z"].shape == (2, 1024, 32, 32)


@pytest.mark.parametrize("variant,channels", [("pred", 12), ("recon", 3)])
def test_1_no_memory_models_run_and_report_no_distance(variant, channels):
    model = MNAD(variant=variant, use_memory=False, fdim=16).eval()
    with torch.no_grad():
        result = model(torch.randn(2, channels, 64, 64))
    assert result["out"].shape == (2, 3, 64, 64)
    assert result["dist"] is None and result["dist_map"] is None


def test_1_invalid_variant_is_rejected():
    with pytest.raises(ValueError):
        MNAD(variant="flow")


# 2. Output range ------------------------------------------------------------------------
@pytest.mark.parametrize("variant,channels", [("pred", 12), ("recon", 3)])
def test_2_output_stays_in_minus_one_one_even_for_extreme_inputs(variant, channels):
    model = MNAD(variant=variant, use_memory=True, **SMALL).eval()
    with torch.no_grad():
        out = model(100.0 * torch.randn(2, channels, 64, 64), update_memory=False)["out"]
    assert float(out.min()) >= -1.0 and float(out.max()) <= 1.0


# 3. Unit norm -----------------------------------------------------------------------------
@pytest.mark.parametrize("queries", ["random", "identical", "opposite"])
def test_3_items_have_unit_norm_after_commit(queries):
    torch.manual_seed(0)
    memory = MemoryModule(num_items=5, dim=8)
    base = F.normalize(torch.randn(1, 8), dim=1)
    qf = {
        "random": F.normalize(torch.randn(64, 8), dim=1),
        "identical": base.repeat(64, 1),
        "opposite": torch.cat([base, -base]).repeat(32, 1),
    }[queries]
    for _ in range(3):
        memory.commit(qf)
    norms = memory.items.norm(dim=1)
    torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=0)


# 4. Unassigned items unchanged ------------------------------------------------------------
def test_4_only_the_assigned_item_moves_when_every_query_points_to_item_zero():
    torch.manual_seed(1)
    memory = MemoryModule(num_items=6, dim=12)
    before = memory.items.clone()
    # queries close to item 0 (and far from the others) all choose item 0
    qf = F.normalize(before[0].repeat(20, 1) + 0.01 * torch.randn(20, 12), dim=1)
    assert (qf @ before.t()).argmax(dim=1).eq(0).all()
    memory.commit(qf)
    # Unassigned rows receive no delta; re-normalising an already unit vector can move
    # it by one float32 ulp (about 6e-8), so 'unchanged' is checked at float32 precision.
    torch.testing.assert_close(memory.items[1:], before[1:], atol=1e-6, rtol=0)
    assert not torch.allclose(memory.items[0], before[0])


# 5. Loss sanity ---------------------------------------------------------------------------
def test_5_losses_are_non_negative_on_random_queries():
    memory = MemoryModule(num_items=5, dim=8)
    compact, separate, distance = memory.losses(F.normalize(torch.randn(40, 8), dim=1))
    assert float(compact) >= 0 and float(separate) >= 0
    assert bool((distance >= 0).all())


def test_5_compactness_is_zero_when_queries_equal_their_items():
    memory = MemoryModule(num_items=4, dim=8)
    qf = memory.items[torch.tensor([0, 1, 2, 3, 0, 1])].clone()
    compact, separate, distance = memory.losses(qf)
    assert float(compact) == pytest.approx(0.0, abs=1e-7)
    assert float(distance.max()) == pytest.approx(0.0, abs=1e-7)
    assert float(separate) >= 0.0


def test_5_l2_distance_option_is_the_root_of_the_squared_distance():
    torch.manual_seed(2)
    memory_mse = MemoryModule(num_items=4, dim=8, distance="mse")
    memory_l2 = MemoryModule(num_items=4, dim=8, distance="l2")
    memory_l2.items.copy_(memory_mse.items)
    qf = F.normalize(torch.randn(10, 8), dim=1)
    _, _, mse = memory_mse.losses(qf)
    _, _, l2 = memory_l2.losses(qf)
    torch.testing.assert_close(l2, torch.sqrt(mse * 8), atol=1e-6, rtol=1e-5)


# 6. Gradients -----------------------------------------------------------------------------
def test_6_every_encoder_and_decoder_parameter_gets_a_gradient_and_items_do_not():
    torch.manual_seed(3)
    model = MNAD(variant="pred", use_memory=True, **SMALL).train()
    out = model(torch.randn(2, 12, 64, 64))
    loss = F.mse_loss(out["out"], torch.rand(2, 3, 64, 64) * 2 - 1) + 0.1 * out["compact"] + 0.1 * out["separate"]
    loss.backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert missing == []
    assert not model.memory.items.requires_grad
    assert "memory.items" not in dict(model.named_parameters())


def test_6_optimizer_step_never_touches_memory_items():
    model = MNAD(variant="recon", use_memory=True, **SMALL).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=10.0)
    x = torch.randn(2, 3, 64, 64)
    model(x, update_memory=False)          # no update in this forward pass
    before = model.memory.items.clone()
    loss = model(x, update_memory=False)["out"].pow(2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    torch.testing.assert_close(model.memory.items, before, atol=0, rtol=0)


def test_6_memory_updates_in_training_mode_and_not_in_evaluation_mode():
    torch.manual_seed(4)
    model = MNAD(variant="recon", use_memory=True, **SMALL)
    x = torch.randn(2, 3, 64, 64)
    model.eval()
    before = model.memory.items.clone()
    with torch.no_grad():
        model(x)                            # update_memory defaults to self.training
    torch.testing.assert_close(model.memory.items, before, atol=0, rtol=0)
    model.train()
    model(x)
    assert (model.memory.items - before).abs().max() > 0


# 7. Memory in checkpoint ------------------------------------------------------------------
def test_7_checkpoint_round_trip_restores_changed_items_and_identical_outputs(tmp_path):
    torch.manual_seed(5)
    config = {"variant": "pred", "num_items": 4, "fdim": 16, "use_memory": True, "tau": 1.0}
    model = MNAD.from_config(config).train()
    model(torch.randn(2, 12, 64, 64))       # one training step moves the items
    model.eval()
    probe = torch.randn(1, 12, 64, 64)
    with torch.no_grad():
        expected = model(probe, update_memory=False)
    path = tmp_path / "last.pt"
    torch.save({"model": model.state_dict(), "config": config, "epoch": 1}, path)
    restored, _ = load_model(path, torch.device("cpu"))
    with torch.no_grad():
        actual = restored(probe, update_memory=False)
    torch.testing.assert_close(restored.memory.items, model.memory.items, atol=0, rtol=0)
    torch.testing.assert_close(actual["out"], expected["out"])
    torch.testing.assert_close(actual["dist"], expected["dist"])


# 8. Scores ----------------------------------------------------------------------------------
def test_8_minmax_constant_array_has_no_nan_and_maps_to_zero():
    values = minmax(np.full(7, 3.25))
    assert np.isfinite(values).all() and np.allclose(values, 0.0)


def test_8_align_labels_returns_the_expected_length():
    lengths = [10, 12, 9]
    labels = np.zeros(sum(lengths))
    assert len(align_labels(labels, lengths, offset=4)) == sum(lengths) - 4 * len(lengths)
    assert len(align_labels(labels, lengths, offset=0)) == sum(lengths)


def test_8_a_perfect_score_vector_gives_auc_one():
    labels = np.array([0, 0, 1, 1, 0, 1])
    assert safe_auc(labels, labels.astype(float)) == 1.0


# 9. Overfit one batch -----------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("variant,channels,use_memory", [("recon", 3, True), ("pred", 12, True)])
def test_9_memory_models_overfit_one_fixed_batch(variant, channels, use_memory):
    set_seed(2020, deterministic=True)
    model = MNAD(variant=variant, use_memory=use_memory, num_items=4, fdim=16).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    batch = torch.rand(2, channels, 32, 32) * 2 - 1
    target = batch[:, -3:]
    with torch.no_grad():
        initial = F.mse_loss(model(batch, update_memory=False)["out"], target).item()
    for _ in range(100):
        out = model(batch)
        loss = F.mse_loss(out["out"], target) + 0.1 * out["compact"] + 0.1 * out["separate"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        final = F.mse_loss(model(batch, update_memory=False)["out"], target).item()
    assert final < 0.5 * initial


# 10. Determinism ----------------------------------------------------------------------------
def _first_step_loss(seed: int) -> float:
    set_seed(seed, deterministic=True)
    model = MNAD(variant="pred", use_memory=True, **SMALL).train()
    batch = torch.randn(2, 15, 32, 32)
    out = model(batch[:, :12])
    loss = F.mse_loss(out["out"], batch[:, 12:]) + 0.1 * out["compact"] + 0.1 * out["separate"]
    return float(loss)


def test_10_memory_model_first_step_loss_is_identical_for_the_same_seed():
    assert round(_first_step_loss(2020), 6) == round(_first_step_loss(2020), 6)


def test_10_a_different_seed_gives_a_different_first_step_loss():
    assert round(_first_step_loss(2020), 6) != round(_first_step_loss(2021), 6)
