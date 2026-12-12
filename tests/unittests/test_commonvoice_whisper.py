from types import SimpleNamespace

import pytest

from recipes.CommonVoice.ASR.transformer.train_with_whisper import (
    dataio_prepare,
)


@pytest.mark.parametrize("method", ["normalize", "_normalize"])
@pytest.mark.parametrize("enabled", [True, False, None])
def test_transcript_normalization(tmp_path, method, enabled):
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("ID,duration,wav,wrd\nutt,1,utt.wav,Hello WORLD\n")
    hparams = {
        "data_folder": str(tmp_path),
        "train_csv": csv_path,
        "valid_csv": csv_path,
        "test_csv": csv_path,
        "sorting": "random",
    }
    if enabled is not None:
        hparams["normalized_transcripts"] = enabled

    def encode(text, add_special_tokens):
        return list(text.encode())

    tokenizer = SimpleNamespace(encode=encode, **{method: str.lower})
    train, _, _ = dataio_prepare(hparams, tokenizer)
    train.set_output_keys(["tokens_list"])
    expected = "hello world" if enabled else "Hello WORLD"
    assert bytes(train[0]["tokens_list"]).decode() == expected
