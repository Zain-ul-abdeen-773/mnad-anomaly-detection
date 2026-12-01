import pytest
import torch

from src.models.memory import MemoryModule


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_memory_commit_and_buffer_are_valid_on_cuda():
    memory = MemoryModule(num_items=10, dim=64).cuda()
    queries = torch.randn(256, 64, device="cuda")
    memory.commit(queries)
    torch.testing.assert_close(
        memory.items.norm(dim=1),
        torch.ones(10, device="cuda"),
        atol=1e-5,
        rtol=0,
    )
