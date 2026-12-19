import torch


def test_streaming_feature_wrapper(device):
    from speechbrain.lobes.features import StreamingFeatureWrapper
    from speechbrain.utils.filter_analysis import FilterProperties
    from speechbrain.utils.streaming import split_fixed_chunks

    # dummy filter that lies about its properties
    class DummySumModule(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x: torch.Tensor):
            return x

    props = FilterProperties(window_size=5, stride=2)

    m = StreamingFeatureWrapper(DummySumModule(), props)

    chunk_size = 3
    chunk_size_frames = (props.stride - 1) * chunk_size

    x = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]], device=device
    )

    chunks = split_fixed_chunks(x, chunk_size_frames)
    assert len(chunks) == 3

    ctx = m.make_streaming_context()
    outs = [m(chunk, ctx) for chunk in chunks]

    # the streaming feature wrapper will truncate output module frames that are
    # centered on "padding" frames (as described in the code)

    # currently, the expected output is as follows:
    assert torch.allclose(outs[0], torch.tensor([0.0, 0.0, 0.0, 1.0, 2.0]))
    assert torch.allclose(outs[1], torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert torch.allclose(outs[2], torch.tensor([4.0, 5.0, 6.0, 7.0, 8.0]))

    # thus we have outputs centered on:
    # [0, 0, 2]
    # [1, 3, 5]
    # [4, 6, 8]
    # which preserves the filter properties as expected, and the chunk size we
    # requested.


def test_split_fixed_chunks_respects_dim(device):
    from speechbrain.utils.streaming import split_fixed_chunks

    # 1D tensor with default dim=-1
    x_1d = torch.arange(10, device=device)
    chunks_1d = split_fixed_chunks(x_1d, chunk_size=4)
    assert [c.shape for c in chunks_1d] == [
        torch.Size([4]),
        torch.Size([4]),
        torch.Size([2]),
    ]
    assert torch.equal(torch.cat(chunks_1d, dim=-1), x_1d)

    # 2D tensor with dim=0
    x_2d = torch.arange(15, device=device).reshape(5, 3)
    chunks_2d = split_fixed_chunks(x_2d, chunk_size=2, dim=0)
    assert [c.shape for c in chunks_2d] == [
        torch.Size([2, 3]),
        torch.Size([2, 3]),
        torch.Size([1, 3]),
    ]
    assert torch.equal(torch.cat(chunks_2d, dim=0), x_2d)

    # 3D tensor with dim=-1 and dim=2
    x_3d = torch.arange(2 * 10 * 7, device=device).reshape(2, 10, 7)
    for dim in (-1, 2):
        chunks_3d = split_fixed_chunks(x_3d, chunk_size=3, dim=dim)
        assert [c.shape for c in chunks_3d] == [
            torch.Size([2, 10, 3]),
            torch.Size([2, 10, 3]),
            torch.Size([2, 10, 1]),
        ]
        assert torch.equal(torch.cat(chunks_3d, dim=dim), x_3d)
