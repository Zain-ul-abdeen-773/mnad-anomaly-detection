import pytest
import torch
import torch.nn.functional as F

from src.models.mnad import MNAD
from src.models.memory import MemoryModule
from src.utils.seed import set_seed


@pytest.mark.slow
def test_prediction_model_shapes_and_output_range():
    model = MNAD(variant="pred", num_items=10, fdim=512, use_memory=True).eval()
    with torch.no_grad():
        result = model(torch.randn(1, 12, 256, 256), update_memory=False)
    assert result["out"].shape == (1, 3, 256, 256)
    assert result["z"].shape == (1, 1024, 32, 32)
    assert -1.0 <= float(result["out"].min())
    assert float(result["out"].max()) <= 1.0


@pytest.mark.slow
def test_reconstruction_model_without_memory_runs():
    model = MNAD(variant="recon", use_memory=False, fdim=32).eval()
    with torch.no_grad():
        result = model(torch.randn(1, 3, 128, 128))
    assert result["out"].shape == (1, 3, 128, 128)
    assert result["dist"] is None


def test_memory_losses_and_encoder_decoder_gradients():
    model = MNAD(variant="pred", num_items=3, fdim=8, use_memory=True).train()
    inputs = torch.randn(2, 12, 64, 64)
    target = torch.randn(2, 3, 64, 64)
    output = model(inputs, update_memory=False)
    assert float(output["compact"]) >= 0.0
    assert float(output["separate"]) >= 0.0
    loss = (
        F.mse_loss(output["out"], target)
        + output["compact"]
        + output["separate"]
    )
    loss.backward()
    assert model.encoder.block1[0].weight.grad is not None
    assert model.decoder.head[2].weight.grad is not None
    assert not model.memory.items.requires_grad


def test_memory_buffer_survives_state_dict_round_trip(tmp_path):
    first = MNAD(variant="pred", num_items=3, fdim=8, use_memory=True).eval()
    inputs = torch.randn(1, 12, 64, 64)
    with torch.no_grad():
        expected = first(inputs, update_memory=False)["out"]
    checkpoint_path = tmp_path / "model.pt"
    torch.save({"model": first.state_dict()}, checkpoint_path)
    second = MNAD(variant="pred", num_items=3, fdim=8, use_memory=True).eval()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    second.load_state_dict(checkpoint["model"])
    with torch.no_grad():
        actual = second(inputs, update_memory=False)["out"]
    torch.testing.assert_close(first.memory.items, second.memory.items)
    torch.testing.assert_close(expected, actual)


@pytest.mark.slow
def test_reconstruction_overfits_one_fixed_batch():
    set_seed(2020, deterministic=True)
    model = MNAD(variant="recon", use_memory=False, fdim=8).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    fixed_batch = torch.rand(2, 3, 32, 32) * 2.0 - 1.0
    with torch.no_grad():
        initial = F.mse_loss(model(fixed_batch)["out"], fixed_batch).item()
    for _ in range(100):
        prediction = model(fixed_batch)["out"]
        loss = F.mse_loss(prediction, fixed_batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        final = F.mse_loss(model(fixed_batch)["out"], fixed_batch).item()
    assert final < initial * 0.5


@pytest.mark.slow
def test_cpu_first_step_loss_is_repeatable():
    def first_loss() -> float:
        set_seed(2020, deterministic=True)
        model = MNAD(variant="recon", use_memory=False, fdim=8).train()
        fixed_batch = torch.randn(2, 3, 32, 32)
        return float(F.mse_loss(model(fixed_batch)["out"], fixed_batch))

    assert round(first_loss(), 6) == round(first_loss(), 6)
