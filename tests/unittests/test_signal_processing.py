import torch


def test_normalize(device):
    import random

    import numpy as np

    from speechbrain.processing.signal_processing import (
        compute_amplitude,
        rescale,
    )

    for scale in ["dB", "linear"]:
        for amp_type in ["peak", "avg"]:
            for test_vec in [
                torch.zeros((100), device=device),
                torch.rand((10, 100), device=device),
                torch.rand((10, 100, 5), device=device),
            ]:
                lengths = (
                    test_vec.size(1)
                    if len(test_vec.shape) > 1
                    else test_vec.size(0)
                )
                amp = compute_amplitude(test_vec, lengths, amp_type, scale)
                scaled_back = rescale(
                    random.random() * test_vec, lengths, amp, amp_type, scale
                )
                np.testing.assert_array_almost_equal(
                    scaled_back.cpu().numpy(), test_vec.cpu().numpy()
                )


def test_amplitude_lengths_shape(device):
    from speechbrain.processing.signal_processing import (
        compute_amplitude,
        normalize,
        rescale,
    )

    torch.manual_seed(0)
    lengths = torch.tensor([1000.0, 500.0, 250.0], device=device)
    x = torch.rand((3, 1000), device=device) - 0.5
    for i, length in enumerate(lengths.long().tolist()):
        x[i, length:] = 0.0

    for amp_type in ["avg", "rms"]:
        expected = torch.stack(
            [
                (
                    x[i, : int(n)].abs().mean()
                    if amp_type == "avg"
                    else x[i, : int(n)].pow(2).mean().sqrt()
                )
                for i, n in enumerate(lengths)
            ]
        ).unsqueeze(1)
        for lens in [lengths, lengths.unsqueeze(1)]:
            amp = compute_amplitude(x, lens, amp_type)
            assert amp.shape == (3, 1)
            torch.testing.assert_close(amp, expected)

    # Multichannel input with lengths of shape [batch]
    x3 = torch.stack([x, x], dim=2)
    amp = compute_amplitude(x3, lengths)
    assert amp.shape == (3, 1, 2)

    for out in [normalize(x, lengths), rescale(x, lengths, 1.0)]:
        torch.testing.assert_close(
            compute_amplitude(out, lengths),
            torch.ones((3, 1), device=device),
        )
