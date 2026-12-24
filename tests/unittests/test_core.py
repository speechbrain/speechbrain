def test_parse_arguments():
    from speechbrain.utils.run_opts import RunOptions

    filename, run_opts, overrides = RunOptions.from_command_line_args(
        ["params.yaml", "--device=cpu", "--seed=3", "--data_folder", "TIMIT"]
    )
    assert filename == "params.yaml"
    assert run_opts["device"] == "cpu"
    assert overrides == "seed: 3\ndata_folder: TIMIT"


def test_parse_arguments_both_formats():
    """Test that both --arg=value and --arg value formats work correctly."""
    from speechbrain.utils.run_opts import RunOptions

    # Test with --arg=value format
    filename1, run_opts1, overrides1 = RunOptions.from_command_line_args(
        ["params.yaml", "--device=cuda:0", "--seed=42"]
    )
    assert filename1 == "params.yaml"
    assert run_opts1["device"] == "cuda:0"
    assert "device" in run_opts1.overridden_args

    # Test with --arg value format
    filename2, run_opts2, overrides2 = RunOptions.from_command_line_args(
        [
            "params.yaml",
            "--device",
            "cuda:1",
            "--max_grad_norm",
            "10.0",
            "--seed",
            "99",
        ]
    )
    assert filename2 == "params.yaml"
    assert run_opts2["device"] == "cuda:1"
    assert run_opts2["max_grad_norm"] == 10.0
    assert "device" in run_opts2.overridden_args
    assert "max_grad_norm" in run_opts2.overridden_args
    assert overrides2 == "seed: 99"

    # Test with mixed formats
    filename3, run_opts3, overrides3 = RunOptions.from_command_line_args(
        ["params.yaml", "--device=cuda:2", "--max_grad_norm", "5.0", "--seed=7"]
    )
    assert filename3 == "params.yaml"
    assert run_opts3["device"] == "cuda:2"
    assert run_opts3["max_grad_norm"] == 5.0
    assert "device" in run_opts3.overridden_args
    assert "max_grad_norm" in run_opts3.overridden_args
    assert overrides3 == "seed: 7"


def test_brain(device):
    import torch
    from torch.optim import SGD

    from speechbrain.core import Brain, Stage

    model = torch.nn.Linear(in_features=10, out_features=10, device=device)

    class SimpleBrain(Brain):
        def compute_forward(self, batch, stage):
            return self.modules.model(batch[0])

        def compute_objectives(self, predictions, batch, stage):
            return torch.nn.functional.l1_loss(predictions, batch[1])

    brain = SimpleBrain(
        {"model": model}, lambda x: SGD(x, 0.1), run_opts={"device": device}
    )

    inputs = torch.rand(10, 10, device=device)
    targets = torch.rand(10, 10, device=device)
    train_set = ([inputs, targets],)
    valid_set = ([inputs, targets],)

    start_output = brain.compute_forward(inputs, Stage.VALID)
    start_loss = brain.compute_objectives(start_output, targets, Stage.VALID)
    brain.fit(epoch_counter=range(10), train_set=train_set, valid_set=valid_set)
    end_output = brain.compute_forward(inputs, Stage.VALID)
    end_loss = brain.compute_objectives(end_output, targets, Stage.VALID)
    assert end_loss < start_loss


def test_dynamic_batch_sampler_set_epoch(device):
    from unittest.mock import call, patch

    import torch

    from speechbrain.core import Brain
    from speechbrain.dataio.sampler import DynamicBatchSampler

    class SimpleBrain(Brain):
        def fit_batch(self, batch):
            return torch.tensor(0.0)

    data = list(range(8))
    sampler = DynamicBatchSampler(
        data,
        max_batch_length=4,
        bucket_boundaries=[1],
        lengths_list=[1] * len(data),
        shuffle=True,
        batch_ordering="random",
    )
    brain = SimpleBrain(
        {"model": torch.nn.Linear(1, 1)},
        lambda params: torch.optim.SGD(params, lr=0.1),
        run_opts={"device": device},
    )
    with patch.object(
        sampler, "set_epoch", wraps=sampler.set_epoch
    ) as set_epoch:
        brain.fit(
            range(1, 3), data, train_loader_kwargs={"batch_sampler": sampler}
        )
        assert set_epoch.call_args_list == [call(1), call(2)]
