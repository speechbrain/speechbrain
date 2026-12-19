from unittest.mock import patch

import torch


def test_greedy_search_returns_sampled_tokens_and_scores(device):
    from speechbrain.decoders.seq2seq import S2STransformerGreedySearcher

    class FixedDecoder:
        def decode(self, memory, enc_states, enc_lens):
            return enc_states, None

    searcher = S2STransformerGreedySearcher(
        modules=[FixedDecoder(), torch.nn.Identity()],
        bos_index=0,
        eos_index=3,
        min_decode_ratio=0.0,
        max_decode_ratio=1.0,
        temperature=1.0,
    )
    logits = torch.tensor([0.0, 2.0, 1.0, -1.0], device=device)
    samples = torch.tensor([[2, 1], [3, 2], [1, 3]], device=device)
    with patch.object(
        torch.distributions.Categorical, "sample", side_effect=samples
    ):
        hyps, _, scores, _ = searcher(
            logits.expand(2, 3, -1), torch.ones(2, device=device)
        )

    assert hyps == [[2], [1, 2]]
    log_probs = logits.log_softmax(dim=-1)
    expected = torch.zeros(2, 3, device=device)
    expected[0, 0] = log_probs[2]
    expected[1, :2] = log_probs[1:3]
    torch.testing.assert_close(scores[:, 0], expected)
