import pytest


def test_epoch_loop_recovery(tmpdir):
    from speechbrain.utils.checkpoints import Checkpointer
    from speechbrain.utils.epoch_loop import EpochCounter

    epoch_counter = EpochCounter(2)
    recoverer = Checkpointer(tmpdir, {"epoch": epoch_counter})
    for epoch in epoch_counter:
        assert epoch == 1
        # Save a mid-epoch checkpoint:
        recoverer.save_checkpoint(end_of_epoch=False)
        # Simulate interruption
        break
    # Now after recovery still at epoch 1:
    recoverer.recover_if_possible()
    second_epoch = False  # Will manually update this
    for epoch in epoch_counter:
        if not second_epoch:
            assert epoch == 1
            recoverer.save_checkpoint(end_of_epoch=True)
            second_epoch = True
        else:
            assert epoch == 2
            # Again simulate interruption
            break
    # Now after recovery we are in epoch 2:
    recoverer.recover_if_possible()
    loop_runs = 0
    for epoch in epoch_counter:
        assert epoch == 2
        loop_runs += 1
        recoverer.save_checkpoint(end_of_epoch=True)
    # And that is that:
    assert loop_runs == 1
    # And now after recovery, no more epochs:
    recoverer.recover_if_possible()
    for epoch in epoch_counter:
        # Will not get here:
        assert False


@pytest.mark.parametrize(
    "direction, metrics",
    [
        ("min", [0.5, 0.2, 0.1]),  # e.g. an error rate
        ("min", [-5.0, -10.0, -12.0]),  # e.g. a negative SI-SNR loss
        ("max", [0.5, 0.8, 0.9]),  # e.g. an accuracy
        ("max", [-30.0, -20.0, -10.0]),  # e.g. a log-likelihood
    ],
)
def test_epoch_counter_with_stopper_plateau(direction, metrics):
    from speechbrain.utils.epoch_loop import EpochCounterWithStopper

    epoch_counter = EpochCounterWithStopper(
        limit=20, limit_to_stop=3, limit_warmup=0, direction=direction
    )
    epochs = []
    for epoch in epoch_counter:
        # Improves at every epoch, then stays at its best value.
        epoch_counter.update_metric(metrics[min(epoch, len(metrics)) - 1])
        epochs.append(epoch)

    # The best value is reached at epoch 3, then 3 epochs of patience.
    assert epoch_counter.best_limit == 3
    assert epoch_counter.best_score == metrics[-1]
    assert epochs == [1, 2, 3, 4, 5, 6]


def test_epoch_counter_with_stopper_margin():
    from speechbrain.utils.epoch_loop import EpochCounterWithStopper

    for direction, sign in [("min", -1), ("max", 1)]:
        for best in [100.0, -100.0]:
            epoch_counter = EpochCounterWithStopper(
                limit=20, limit_to_stop=3, limit_warmup=0, direction=direction
            )
            epoch_counter.min_delta = 0.01
            next(epoch_counter)
            epoch_counter.update_metric(best)
            next(epoch_counter)
            epoch_counter.update_metric(best + sign * 0.9)  # within the margin
            assert epoch_counter.best_score == best
            epoch_counter.update_metric(best + sign * 1.1)
            assert epoch_counter.best_score == best + sign * 1.1
