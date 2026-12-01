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
