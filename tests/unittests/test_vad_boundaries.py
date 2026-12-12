"""Regression tests for VAD boundary extraction."""

import torch


def test_boundaries_from_threshold(device):
    """Consecutive active frames must form one interval, including hysteresis."""
    from speechbrain.inference.VAD import VAD

    vad = VAD(
        modules={},
        hparams={
            "sample_rate": 16000,
            "time_resolution": 0.01,
            "device": device,
        },
    )
    probabilities = torch.tensor(
        [0.0, 0.9, 0.4, 0.8, 0.0, 0.8, 0.9, 0.0], device=device
    ).reshape(1, -1, 1)
    mask = vad.apply_threshold(probabilities)

    expected = torch.tensor([[0.01, 0.03], [0.05, 0.06]], device=device)
    torch.testing.assert_close(vad.get_boundaries(mask), expected)
    torch.testing.assert_close(vad.get_boundaries(mask.float()), expected)
