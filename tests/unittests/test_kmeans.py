"""Unit tests for safe checkpoint serialization in `MiniBatchKMeansSklearn`."""

import json
import pickle
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pytest
import torch

from speechbrain.integrations.audio_tokenizers import kmeans as kmeans_mod
from speechbrain.integrations.audio_tokenizers.kmeans import (
    MiniBatchKMeansSklearn,
)
from speechbrain.utils.checkpoints import Checkpointer


class _ExploitPayload:
    """Pickle payload that creates a marker file if deserialized."""

    def __init__(self, marker_path):
        self.marker_path = str(marker_path)

    def __reduce__(self):
        return (Path.write_text, (Path(self.marker_path), "pwned"))


def _write_raw_npz(path, entries):
    """Writes an NPZ archive from raw mapping values using an open file."""
    with open(path, "wb") as handle:
        np.savez(handle, **entries)


def _write_checkpoint_npz(path, metadata, **arrays):
    """Writes a checkpoint archive with JSON-encoded metadata."""
    meta_bytes = np.frombuffer(
        json.dumps(metadata, sort_keys=True).encode("utf-8"), dtype=np.uint8
    )
    _write_raw_npz(path, {"metadata": meta_bytes, **arrays})


def test_read_checkpoint_rejects_malicious_pickle_without_sklearn(tmp_path):
    marker = tmp_path / "rce_pickle.marker"
    ckpt = tmp_path / "quantizer.ckpt"
    ckpt.write_bytes(pickle.dumps(_ExploitPayload(marker)))

    with pytest.raises(ValueError, match="pickle|joblib|unsupported"):
        kmeans_mod._read_kmeans_checkpoint(ckpt)

    assert not marker.exists()


def test_read_checkpoint_rejects_malicious_joblib_without_sklearn(tmp_path):
    marker = tmp_path / "rce_joblib.marker"
    ckpt = tmp_path / "quantizer.ckpt"
    joblib.dump(_ExploitPayload(marker), ckpt)

    with pytest.raises(ValueError, match="pickle|joblib|unsupported"):
        kmeans_mod._read_kmeans_checkpoint(ckpt)

    assert not marker.exists()


def test_read_checkpoint_rejects_object_dtype_npz_without_sklearn(tmp_path):
    marker = tmp_path / "rce_npz.marker"
    ckpt = tmp_path / "quantizer.ckpt"
    _write_raw_npz(
        ckpt, {"payload": np.array([_ExploitPayload(marker)], dtype=object)}
    )

    with pytest.raises(ValueError):
        kmeans_mod._read_kmeans_checkpoint(ckpt)

    assert not marker.exists()


@pytest.mark.parametrize(
    "case",
    [
        "truncated",
        "missing_metadata",
        "invalid_json",
        "wrong_format",
        "wrong_version",
        "object_extra_array",
        "corrupted_zip",
    ],
)
def test_read_checkpoint_rejects_invalid_archives_without_sklearn(
    tmp_path, case
):
    ckpt = tmp_path / "quantizer.ckpt"
    if case == "truncated":
        ckpt.write_bytes(b"PK\x03\x04broken")
    elif case == "missing_metadata":
        _write_raw_npz(ckpt, {"other": np.array([1.0], dtype=np.float32)})
    elif case == "invalid_json":
        _write_raw_npz(
            ckpt, {"metadata": np.frombuffer(b"{not-json", dtype=np.uint8)}
        )
    elif case == "wrong_format":
        _write_checkpoint_npz(
            ckpt,
            {
                "format": "other.format",
                "version": 1,
                "params": {},
                "fitted": False,
            },
        )
    elif case == "wrong_version":
        _write_checkpoint_npz(
            ckpt,
            {
                "format": "speechbrain.MiniBatchKMeansSklearn",
                "version": 999,
                "params": {},
                "fitted": False,
            },
        )
    elif case == "object_extra_array":
        marker = tmp_path / "extra.marker"
        _write_checkpoint_npz(
            ckpt,
            {
                "format": "speechbrain.MiniBatchKMeansSklearn",
                "version": 1,
                "params": {},
                "fitted": False,
            },
            extra=np.array([_ExploitPayload(marker)], dtype=object),
        )
    elif case == "corrupted_zip":
        with zipfile.ZipFile(ckpt, "w") as archive:
            archive.writestr("metadata.npy", b"corrupted-npy-payload")

    with pytest.raises(ValueError):
        kmeans_mod._read_kmeans_checkpoint(ckpt)


def test_read_checkpoint_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        kmeans_mod._read_kmeans_checkpoint(tmp_path / "does_not_exist.ckpt")


def test_load_rejects_malicious_joblib_checkpoint(tmp_path):
    pytest.importorskip("sklearn")
    marker = tmp_path / "model_rce.marker"
    ckpt = tmp_path / "quantizer.ckpt"
    joblib.dump(_ExploitPayload(marker), ckpt)

    model = MiniBatchKMeansSklearn(n_clusters=4, random_state=0)
    with pytest.raises(ValueError, match="pickle|joblib|unsupported"):
        model.load(ckpt, end_of_epoch=True)

    assert not marker.exists()


def test_checkpointer_rejects_malicious_joblib_checkpoint(tmp_path):
    pytest.importorskip("sklearn")
    marker = tmp_path / "checkpointer_rce.marker"
    model = MiniBatchKMeansSklearn(n_clusters=4, random_state=0)
    checkpointer = Checkpointer(
        tmp_path,
        recoverables={"quantizer": model},
        custom_save_hooks={"quantizer": MiniBatchKMeansSklearn.save},
        custom_load_hooks={"quantizer": MiniBatchKMeansSklearn.load},
    )
    saved = checkpointer.save_checkpoint(name="evil")
    ckpt_file = saved.path / "quantizer.ckpt"
    joblib.dump(_ExploitPayload(marker), ckpt_file)

    reloaded = MiniBatchKMeansSklearn(n_clusters=4, random_state=0)
    loader = Checkpointer(
        tmp_path,
        recoverables={"quantizer": reloaded},
        custom_save_hooks={"quantizer": MiniBatchKMeansSklearn.save},
        custom_load_hooks={"quantizer": MiniBatchKMeansSklearn.load},
    )
    with pytest.raises(ValueError, match="pickle|joblib|unsupported"):
        loader.recover_if_possible()

    assert not marker.exists()


def test_load_rejects_object_dtype_npz(tmp_path):
    pytest.importorskip("sklearn")
    marker = tmp_path / "model_npz_rce.marker"
    ckpt = tmp_path / "quantizer.ckpt"
    _write_raw_npz(
        ckpt, {"payload": np.array([_ExploitPayload(marker)], dtype=object)}
    )

    model = MiniBatchKMeansSklearn(n_clusters=4, random_state=0)
    with pytest.raises(ValueError):
        model.load(ckpt, end_of_epoch=True)

    assert not marker.exists()


def test_checkpointer_roundtrip_partial_fit_and_continue(tmp_path):
    pytest.importorskip("sklearn")
    gen = torch.Generator().manual_seed(123)
    x1 = torch.randn(4, 16, 8, generator=gen, dtype=torch.float32)
    x2 = torch.randn(4, 16, 8, generator=gen, dtype=torch.float32)
    x3 = torch.randn(4, 16, 8, generator=gen, dtype=torch.float32)
    x_eval = torch.randn(3, 10, 8, generator=gen, dtype=torch.float32)

    model_a = MiniBatchKMeansSklearn(
        n_clusters=6,
        batch_size=32,
        random_state=1986,
        reassignment_ratio=0.1,
        n_init=3,
    )
    model_a.partial_fit(x1)

    saver = Checkpointer(
        tmp_path,
        recoverables={"quantizer": model_a},
        custom_save_hooks={"quantizer": MiniBatchKMeansSklearn.save},
        custom_load_hooks={"quantizer": MiniBatchKMeansSklearn.load},
    )
    ckpt = saver.save_checkpoint(name="step1")
    assert (ckpt.path / "quantizer.ckpt").exists()
    assert not (ckpt.path / "quantizer.ckpt.npz").exists()

    model_b = MiniBatchKMeansSklearn(n_clusters=2, batch_size=16)
    loader = Checkpointer(
        tmp_path,
        recoverables={"quantizer": model_b},
        custom_save_hooks={"quantizer": MiniBatchKMeansSklearn.save},
        custom_load_hooks={"quantizer": MiniBatchKMeansSklearn.load},
    )
    recovered = loader.recover_if_possible()
    assert recovered is not None

    assert model_b.kmeans.get_params(deep=False) == model_a.kmeans.get_params(
        deep=False
    )
    assert torch.equal(model_a(x_eval), model_b(x_eval))
    assert torch.allclose(model_a.inertia(x_eval), model_b.inertia(x_eval))
    assert torch.allclose(model_a.cluster_centers, model_b.cluster_centers)
    assert model_a.n_steps == model_b.n_steps
    assert np.array_equal(model_a.kmeans._counts, model_b.kmeans._counts)
    assert model_a.kmeans.n_features_in_ == model_b.kmeans.n_features_in_

    for batch in (x2, x3):
        model_a.partial_fit(batch)
        model_b.partial_fit(batch)
        assert torch.equal(model_a(x_eval), model_b(x_eval))
        assert torch.allclose(model_a.inertia(x_eval), model_b.inertia(x_eval))
        assert torch.allclose(model_a.cluster_centers, model_b.cluster_centers)
        assert model_a.n_steps == model_b.n_steps
        assert np.array_equal(model_a.kmeans._counts, model_b.kmeans._counts)


@pytest.mark.parametrize("compute_labels", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_roundtrip_fit_compute_labels_variants(tmp_path, compute_labels, dtype):
    pytest.importorskip("sklearn")
    gen = torch.Generator().manual_seed(42)
    x_train = torch.randn(48, 6, generator=gen, dtype=dtype)
    x_next = torch.randn(24, 6, generator=gen, dtype=dtype)
    x_eval = torch.randn(16, 6, generator=gen, dtype=dtype)

    model_a = MiniBatchKMeansSklearn(
        n_clusters=5,
        batch_size=24,
        random_state=7,
        compute_labels=compute_labels,
    )
    model_a.fit(x_train)

    ckpt = tmp_path / "fitted.ckpt"
    model_a.save(ckpt)

    model_b = MiniBatchKMeansSklearn(n_clusters=2)
    model_b.load(ckpt, end_of_epoch=True)

    assert torch.equal(model_a(x_eval), model_b(x_eval))
    assert torch.allclose(model_a.inertia(x_eval), model_b.inertia(x_eval))
    assert torch.allclose(model_a.cluster_centers, model_b.cluster_centers)
    assert model_a.n_steps == model_b.n_steps
    assert model_a.kmeans.n_iter_ == model_b.kmeans.n_iter_
    assert np.isclose(model_a.kmeans.inertia_, model_b.kmeans.inertia_)
    assert hasattr(model_a.kmeans, "labels_") == hasattr(
        model_b.kmeans, "labels_"
    )
    if compute_labels:
        assert np.array_equal(model_a.kmeans.labels_, model_b.kmeans.labels_)

    model_a.partial_fit(x_next)
    model_b.partial_fit(x_next)
    assert torch.equal(model_a(x_eval), model_b(x_eval))
    assert torch.allclose(model_a.inertia(x_eval), model_b.inertia(x_eval))
    assert torch.allclose(model_a.cluster_centers, model_b.cluster_centers)
    assert model_a.n_steps == model_b.n_steps


@pytest.mark.parametrize("rs_mode", ["none", "int", "random_state"])
def test_roundtrip_custom_ndarray_init_and_random_states(tmp_path, rs_mode):
    pytest.importorskip("sklearn")
    rng_data = np.random.RandomState(99)
    x1 = torch.from_numpy(rng_data.randn(32, 5).astype(np.float32))
    x2 = torch.from_numpy(rng_data.randn(32, 5).astype(np.float32))
    x_eval = torch.from_numpy(rng_data.randn(12, 5).astype(np.float32))
    init_centers = rng_data.randn(4, 5).astype(np.float32)

    if rs_mode == "none":
        random_state = None
    elif rs_mode == "int":
        random_state = 2026
    else:
        random_state = np.random.RandomState(2026)

    model_a = MiniBatchKMeansSklearn(
        n_clusters=4,
        init=init_centers,
        n_init=1,
        random_state=random_state,
    )
    model_a.partial_fit(x1)

    ckpt = tmp_path / f"custom_{rs_mode}.ckpt"
    model_a.save(ckpt)

    model_b = MiniBatchKMeansSklearn(n_clusters=2)
    model_b.load(ckpt, end_of_epoch=False)

    assert np.array_equal(model_b.kmeans.init, model_a.kmeans.init)
    assert torch.equal(model_a(x_eval), model_b(x_eval))
    assert torch.allclose(model_a.cluster_centers, model_b.cluster_centers)

    if rs_mode != "none":
        model_a.partial_fit(x2)
        model_b.partial_fit(x2)
        assert torch.equal(model_a(x_eval), model_b(x_eval))
        assert torch.allclose(model_a.cluster_centers, model_b.cluster_centers)


def test_roundtrip_unfitted_and_overwrite_fitted(tmp_path):
    pytest.importorskip("sklearn")
    x1 = torch.randn(20, 4, generator=torch.Generator().manual_seed(5))
    unfitted = MiniBatchKMeansSklearn(n_clusters=5, tol=1e-3, random_state=11)
    ckpt = tmp_path / "unfitted.ckpt"
    unfitted.save(ckpt)

    fresh = MiniBatchKMeansSklearn(n_clusters=2)
    fresh.load(ckpt, end_of_epoch=True)
    assert not hasattr(fresh.kmeans, "cluster_centers_")
    assert torch.equal(fresh.cluster_centers, torch.tensor(0.0))
    assert fresh.kmeans.n_clusters == 5
    assert fresh.kmeans.tol == 1e-3
    assert fresh.kmeans.random_state == 11
    fresh.partial_fit(x1)
    assert fresh.cluster_centers.shape == torch.Size([5, 4])

    fitted = MiniBatchKMeansSklearn(n_clusters=3, random_state=1)
    fitted.partial_fit(x1)
    assert hasattr(fitted.kmeans, "cluster_centers_")
    fitted.load(ckpt, end_of_epoch=True)
    assert not hasattr(fitted.kmeans, "cluster_centers_")
    assert torch.equal(fitted.cluster_centers, torch.tensor(0.0))
    assert fitted.kmeans.n_clusters == 5


def test_save_rejects_callable_init(tmp_path):
    pytest.importorskip("sklearn")

    def custom_init(X, n_clusters, random_state):
        return X[:n_clusters]

    model = MiniBatchKMeansSklearn(n_clusters=2, init=custom_init, n_init=1)
    with pytest.raises(TypeError, match="callable"):
        model.save(tmp_path / "callable.ckpt")


@pytest.mark.parametrize(
    "tamper",
    [
        "unexpected_param",
        "unexpected_fitted_attr",
        "counts_shape_mismatch",
        "n_features_mismatch",
        "centers_ndim",
        "bad_random_state",
    ],
)
def test_load_rejects_tampered_metadata_or_shapes(tmp_path, tamper):
    pytest.importorskip("sklearn")
    ckpt = tmp_path / "tampered.ckpt"
    centers = np.zeros((3, 4), dtype=np.float32)
    counts = np.ones((3,), dtype=np.float32)
    metadata = {
        "format": "speechbrain.MiniBatchKMeansSklearn",
        "version": 1,
        "params": {"n_clusters": 3, "random_state": 0},
        "fitted": True,
        "fitted_scalars": {
            "n_features_in_": 4,
            "_n_features_out": 3,
            "n_steps_": 1,
            "_batch_size": 8,
            "_tol": 0.0,
            "_max_no_improvement": 10,
            "_init_size": 8,
            "_n_init": 1,
            "_reassignment_ratio": 0.01,
            "_n_since_last_reassign": 0,
            "inertia_": 1.0,
        },
        "fitted_arrays": ["cluster_centers_", "_counts"],
    }
    arrays = {
        "fitted_cluster_centers_": centers,
        "fitted__counts": counts,
    }

    if tamper == "unexpected_param":
        metadata["params"]["evil_param"] = 1
    elif tamper == "unexpected_fitted_attr":
        metadata["fitted_scalars"]["__dict__"] = 1
    elif tamper == "counts_shape_mismatch":
        arrays["fitted__counts"] = np.ones((2,), dtype=np.float32)
    elif tamper == "n_features_mismatch":
        metadata["fitted_scalars"]["n_features_in_"] = 99
    elif tamper == "centers_ndim":
        arrays["fitted_cluster_centers_"] = np.zeros((12,), dtype=np.float32)
    elif tamper == "bad_random_state":
        metadata["fitted_random_state"] = {
            "bit_generator": "INVALID",
            "pos": 0,
            "has_gauss": 0,
            "cached_gaussian": 0.0,
        }
        arrays["fitted_random_state_keys"] = np.zeros((624,), dtype=np.uint32)

    _write_checkpoint_npz(ckpt, metadata, **arrays)
    model = MiniBatchKMeansSklearn(n_clusters=3)
    with pytest.raises(ValueError):
        model.load(ckpt, end_of_epoch=True)
