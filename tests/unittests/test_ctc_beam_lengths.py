import pytest
import torch

from speechbrain.decoders.ctc import CTCBeamSearcher, CTCPrefixBeamSearcher


@pytest.mark.parametrize(
    "searcher_cls", [CTCBeamSearcher, CTCPrefixBeamSearcher]
)
def test_ctc_beam_batch_preserves_last_valid_frame(searcher_cls):
    decoder = searcher_cls(blank_index=0, vocab_list=["", "a", "b", "c", " "])
    logits = torch.full((2, 22, 5), -15.0)
    logits[:, :, 0] = 0.0
    logits[0, 2, 1] = 15.0
    logits[0, 12, 2] = 15.0
    logits[0, 13:, 3] = 15.0  # Padding must not be decoded.
    log_probs = logits.log_softmax(-1)

    alone = decoder(log_probs[:1, :13])
    batched = decoder(log_probs, torch.tensor([13 / 22, 1.0]))

    assert alone[0][0].text == "ab"
    assert batched[0][0].text == alone[0][0].text
