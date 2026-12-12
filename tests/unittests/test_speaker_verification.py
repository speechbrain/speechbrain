import torch

from speechbrain.dataio import audio_io
from speechbrain.inference.speaker import SpeakerRecognition


def test_verify_files_threshold(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    audio_io.save("x.wav", torch.tensor([[0.5, 0.0]]), 16000)
    audio_io.save("y.wav", torch.tensor([[0.3, 0.4]]), 16000)
    system = SpeakerRecognition(
        modules={}, hparams={}, run_opts={"device": "cpu"}
    )
    monkeypatch.setattr(
        system, "encode_batch", lambda wavs, *args, **kwargs: wavs
    )

    score, decision = system.verify_files("x.wav", "y.wav")
    torch.testing.assert_close(score, torch.tensor(0.6), atol=1e-4, rtol=0)
    assert decision
    same_score, decision = system.verify_files(
        "x.wav", "y.wav", threshold=score.item(), savedir=tmp_path
    )
    torch.testing.assert_close(same_score, score)
    assert not decision
