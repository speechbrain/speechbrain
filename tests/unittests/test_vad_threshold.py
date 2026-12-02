import pytest
import torch

from speechbrain.inference.VAD import VAD


@pytest.mark.parametrize("activation,deactivation", [(0.5, 0.25), (0.25, 0.5)])
def test_vad_threshold_preserves_state_per_stream(
    device, activation, deactivation
):
    stream = torch.tensor(
        [0.25, 0.5, 0.3, float("nan"), 0.25, 1.0, 0.0], device=device
    )
    channels = torch.stack([stream, stream.flip([0])], dim=1)
    probabilities = torch.stack([channels, channels.flip([1])])
    expected = probabilities >= activation
    for frame in range(1, probabilities.size(1)):
        expected[:, frame] = (expected[:, frame] | expected[:, frame - 1]) & (
            probabilities[:, frame] >= deactivation
        )

    actual = VAD.apply_threshold(None, probabilities, activation, deactivation)
    torch.testing.assert_close(actual, expected)
    empty = probabilities[:, :0]
    torch.testing.assert_close(
        VAD.apply_threshold(None, empty, activation, deactivation), empty.bool()
    )
