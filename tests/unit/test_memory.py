import torch
import torch.nn.functional as F

from src.models.memory import MemoryModule


def test_memory_commit_preserves_unit_norms():
    memory = MemoryModule(num_items=4, dim=8)
    memory.commit(torch.randn(32, 8))
    norms = memory.items.norm(dim=1)
    torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=0)


def test_memory_items_without_queries_remain_unchanged():
    memory = MemoryModule(num_items=4, dim=8)
    memory.items.copy_(F.normalize(torch.eye(4, 8), dim=1))
    queries = memory.items[0].repeat(5, 1)
    before = memory.items.clone()
    after = memory.updated_items(queries)
    torch.testing.assert_close(after[1:], before[1:], atol=1e-6, rtol=0)


def test_memory_items_are_buffers_not_trainable_parameters():
    memory = MemoryModule(num_items=4, dim=8)
    assert not memory.items.requires_grad
    assert "items" in memory.state_dict()


def test_memory_retrieval_shape_and_detached_weights():
    memory = MemoryModule(num_items=4, dim=8)
    features = torch.randn(2, 8, 3, 3, requires_grad=True)
    result = memory(features)
    assert result["z"].shape == (2, 16, 3, 3)
    assert result["dist_map"].shape == (2, 3, 3)
    assert result["dist"].shape == (2,)
    result["z"].sum().backward()
    assert features.grad is not None
    assert memory.items.grad is None


def test_memory_requires_two_items_and_positive_temperature():
    import pytest

    with pytest.raises(ValueError, match="At least two"):
        MemoryModule(num_items=1, dim=8)
    with pytest.raises(ValueError, match="temperature"):
        MemoryModule(num_items=2, dim=8, temperature=0)


def test_memory_rejects_unknown_feature_distance():
    import pytest

    with pytest.raises(ValueError, match="distance"):
        MemoryModule(num_items=2, dim=8, distance="cosine")
