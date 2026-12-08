from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F


def _fake_probs(idx, count):
    result = torch.zeros(count)
    result[idx] = 2.0
    return F.softmax(result, dim=-1)


def _batch_fake_probs(indexes, count):
    p_seq = torch.zeros(indexes.shape + (count,))

    for batch_idx in range(len(indexes)):
        for item_idx in range(indexes.size(1)):
            p_seq[batch_idx, item_idx, :] = _fake_probs(
                indexes[batch_idx, item_idx], count
            )
    return p_seq


def test_subsequence_loss():
    from speechbrain.lobes.models.g2p.homograph import SubsequenceLoss
    from speechbrain.nnet.losses import nll_loss

    phn_dim = 4
    phns = torch.tensor(
        [
            [1, 2, 3, 0, 3, 1, 2, 1, 0, 3, 1, 2, 0, 0],
            [1, 2, 3, 1, 0, 3, 2, 1, 0, 1, 3, 2, 0, 0],
            [1, 2, 3, 1, 2, 3, 0, 1, 3, 1, 3, 2, 0, 1],
        ]
    )
    phn_lens = torch.tensor([12, 12, 14])

    preds = torch.tensor(
        [
            [1, 3, 3, 0, 3, 1, 2, 1, 0, 3, 1, 2],
            [1, 1, 2, 1, 0, 3, 2, 1, 0, 1, 3, 2],
            [3, 2, 1, 1, 2, 3, 0, 1, 3, 2, 3, 3],
        ]
    )

    p_seq = _batch_fake_probs(preds, phn_dim)

    start = torch.tensor([0, 5, 7])
    end = torch.tensor([3, 8, 12])

    word_phns_pred = torch.tensor(
        [[1, 3, 3, 0, 0], [3, 2, 1, 0, 0], [1, 3, 2, 3, 3]]
    )
    word_phns_ref = torch.tensor(
        [[1, 2, 3, 0, 0], [3, 2, 1, 0, 0], [1, 3, 1, 3, 2]]
    )
    word_p_seq = _batch_fake_probs(word_phns_pred, phn_dim)
    word_lengths = torch.tensor([3, 3, 5]) / 5

    loss = SubsequenceLoss(seq_cost=nll_loss, word_separator=0)
    loss_value = loss.forward(phns, phn_lens, p_seq.log(), start, end)
    loss_value_ref = nll_loss(word_p_seq.log(), word_phns_ref, word_lengths)
    assert loss_value == loss_value_ref


def test_extract_hyps():
    from speechbrain.lobes.models.g2p.homograph import SubsequenceExtractor

    phns = torch.tensor(
        [
            [1, 2, 3, 0, 3, 1, 2, 1, 0, 3, 1, 2, 0, 0],
            [1, 2, 3, 1, 0, 3, 2, 1, 0, 1, 3, 2, 0, 0],
            [1, 2, 3, 1, 2, 3, 0, 1, 3, 1, 3, 2, 0, 1],
        ]
    )
    hyps = [
        [1, 2, 3, 2, 0, 3, 1, 2, 1, 0, 3, 1, 2],
        [1, 2, 3, 0, 3, 2, 1, 0, 1, 3, 2],
        [1, 2, 3, 1, 2, 3, 0, 1, 3, 1, 3, 2, 0, 1],
    ]
    subsequence_phn_start = torch.tensor([4, 0, 7])
    ref_hyps = [[3, 1, 2, 1], [1, 2, 3], [1, 3, 1, 3, 2]]

    extractor = SubsequenceExtractor(word_separator=0)
    subsequence_hyps = extractor.extract_hyps(
        ref_seq=phns, hyps=hyps, subsequence_phn_start=subsequence_phn_start
    )
    assert subsequence_hyps == ref_hyps


@pytest.fixture
def word_embeddings():
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    from speechbrain.integrations.huggingface.wordemb.transformer import (
        TransformerWordEmbeddings,
    )

    tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "red",
        ",",
        "play",
        "##ing",
        "next",
    ]
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordPiece(
            dict(zip(tokens, range(len(tokens)))), unk_token="[UNK]"
        )
    )
    tokenizer.normalizer = tokenizers.normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]"
    )

    class TokenIdModel(torch.nn.Module):
        device = torch.device("cpu")

        def forward(self, input_ids, **kwargs):
            ids = input_ids.float()
            return SimpleNamespace(
                hidden_states=(torch.stack([ids, -ids], dim=-1),)
            )

    return TransformerWordEmbeddings(TokenIdModel(), tokenizer, layers=[0])


@pytest.mark.parametrize(
    "text", ["red next", "red, next", "red , next", "playing next"]
)
def test_word_emb_pipeline_alignment(word_embeddings, text):
    from speechbrain.lobes.models.g2p.dataio import (
        clean_pipeline,
        word_emb_pipeline,
    )

    alphabet = " ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    encoder = SimpleNamespace(lab2ind={c: i for i, c in enumerate(alphabet)})
    graphemes = clean_pipeline(text, alphabet)
    seq = torch.tensor([encoder.lab2ind[c] for c in graphemes])
    expanded = word_emb_pipeline(
        text, seq, torch.tensor(1.0), encoder, lambda: word_embeddings, True
    )
    torch.testing.assert_close(
        expanded[-4:], torch.tensor([[8.0, -8.0]]).expand(4, 2)
    )
    assert torch.count_nonzero(expanded[seq == 0]) == 0


def test_word_embeddings_padded_batch(word_embeddings):
    from speechbrain.integrations.huggingface.wordemb.util import (
        expand_to_chars,
    )

    sentences = ["red, next", "playing next", "red"]
    embeddings = word_embeddings.batch_embeddings(sentences, wordwise=True)
    # Two positions in each word, a space, then padding for the shortest row.
    seq = torch.tensor([[1, 1, 0, 1, 1], [1, 1, 0, 1, 1], [1, 1, 1, 1, 1]])
    char_emb = expand_to_chars(
        embeddings, seq, torch.tensor([1.0, 1.0, 0.4]), 0
    )
    expected = torch.tensor(
        [[4, 4, 0, 8, 8], [6, 6, 0, 8, 8], [4, 4, 0, 0, 0]]
    ).float()
    torch.testing.assert_close(
        char_emb, torch.stack([expected, -expected], dim=-1)
    )

    tokens = word_embeddings.batch_embeddings(sentences)
    assert tokens[:2, :, 0].tolist() == [[4, 5, 8], [6, 7, 8]]
