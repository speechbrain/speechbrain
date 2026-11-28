import torch

from speechbrain.decoders.utils import _update_mem


def test_update_mem_preserves_token_dtype_when_memory_is_none():
    tokens = torch.tensor([1, 2, 3], dtype=torch.long)

    memory = _update_mem(tokens, None)

    assert memory.dtype == tokens.dtype
    assert torch.equal(memory, tokens.unsqueeze(1))
