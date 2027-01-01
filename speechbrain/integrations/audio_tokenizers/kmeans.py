"""K-means implementation.

Authors
* Luca Della Libera 2024
"""

import json
import zipfile

import numpy as np
import torch

from speechbrain.utils import checkpoints

_CHECKPOINT_FORMAT = "speechbrain.MiniBatchKMeansSklearn"
_CHECKPOINT_VERSION = 1
_ALLOWED_PARAMS = (
    "n_clusters",
    "init",
    "max_iter",
    "batch_size",
    "verbose",
    "compute_labels",
    "random_state",
    "tol",
    "max_no_improvement",
    "init_size",
    "n_init",
    "reassignment_ratio",
)
_ALLOWED_FITTED_ARRAYS = ("cluster_centers_", "_counts", "labels_")
_ALLOWED_FITTED_SCALARS = (
    "n_features_in_",
    "_n_features_out",
    "n_steps_",
    "n_iter_",
    "inertia_",
    "_batch_size",
    "_tol",
    "_max_no_improvement",
    "_init_size",
    "_n_init",
    "_reassignment_ratio",
    "_n_since_last_reassign",
    "_ewa_inertia",
    "_ewa_inertia_min",
    "_no_improvement",
)


def _to_json_scalar(value):
    """Converts a Python or NumPy scalar to a plain JSON-serializable scalar.

    Arguments
    ---------
    value : None, bool, int, float, str, or numpy scalar
        Value to normalize for JSON serialization.

    Returns
    -------
    None, bool, int, float, or str
        Plain Python scalar.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(
        f"Unsupported scalar type in MiniBatchKMeansSklearn state: {type(value).__name__}"
    )


def _is_valid_json_primitive(value, allow_str):
    """Checks whether a decoded JSON value is a permitted primitive type.

    Arguments
    ---------
    value : object
        Decoded JSON value to validate.
    allow_str : bool
        Whether string values are permitted.

    Returns
    -------
    bool
        True if the value has an allowed primitive type.
    """
    if value is None or isinstance(value, (bool, int, float)):
        return True
    return allow_str and isinstance(value, str)


def _serialize_random_state(rng):
    """Serializes a NumPy MT19937 `RandomState` into JSON metadata and array data.

    Arguments
    ---------
    rng : numpy.random.RandomState
        Random number generator instance to serialize.

    Returns
    -------
    tuple of (dict, numpy.ndarray)
        JSON-serializable MT19937 metadata and the `uint32` key array.
    """
    if not isinstance(rng, np.random.RandomState):
        raise TypeError(
            "MiniBatchKMeansSklearn.save only supports numpy.random.RandomState "
            f"for RNG state, got {type(rng).__name__}."
        )
    bit_generator, keys, pos, has_gauss, cached_gaussian = rng.get_state()
    if bit_generator != "MT19937":
        raise TypeError(
            f"Unsupported RandomState bit generator: {bit_generator!r}."
        )
    meta = {
        "bit_generator": bit_generator,
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }
    return meta, np.array(keys, dtype=np.uint32, copy=True)


def _deserialize_random_state(meta, keys):
    """Reconstructs a NumPy MT19937 `RandomState` from validated state data.

    Arguments
    ---------
    meta : dict
        Serialized MT19937 metadata dictionary.
    keys : numpy.ndarray
        Serialized MT19937 state key array of shape `(624,)` and dtype `uint32`.

    Returns
    -------
    numpy.random.RandomState
        Restored random number generator instance.
    """
    expected_keys = {"bit_generator", "pos", "has_gauss", "cached_gaussian"}
    if not isinstance(meta, dict) or set(meta) != expected_keys:
        raise ValueError("Invalid RandomState metadata in checkpoint.")
    if meta["bit_generator"] != "MT19937":
        raise ValueError(
            f"Unsupported RandomState bit generator in checkpoint: {meta['bit_generator']!r}."
        )
    if keys.dtype != np.uint32 or keys.shape != (624,):
        raise ValueError(
            "Invalid RandomState key array shape or dtype in checkpoint."
        )
    pos = meta["pos"]
    has_gauss = meta["has_gauss"]
    cached_gaussian = meta["cached_gaussian"]
    if (
        isinstance(pos, bool)
        or not isinstance(pos, int)
        or isinstance(has_gauss, bool)
        or not isinstance(has_gauss, int)
        or isinstance(cached_gaussian, bool)
        or not isinstance(cached_gaussian, (int, float))
    ):
        raise ValueError("Invalid RandomState scalar fields in checkpoint.")
    rng = np.random.RandomState()
    rng.set_state(
        (
            "MT19937",
            np.array(keys, dtype=np.uint32, copy=True),
            pos,
            has_gauss,
            float(cached_gaussian),
        )
    )
    return rng


def _read_kmeans_checkpoint(path):
    """Reads and validates a data-only `MiniBatchKMeansSklearn` checkpoint.

    Legacy pickle/joblib checkpoints are intentionally rejected before calling
    any deserializer because they can execute arbitrary code.

    Arguments
    ---------
    path : str or pathlib.Path
        Checkpoint file path to read.

    Returns
    -------
    tuple of (dict, dict)
        Decoded metadata dictionary and mapping of copied NumPy arrays.
    """
    with open(path, "rb") as handle:
        if not zipfile.is_zipfile(handle):
            raise ValueError(
                "Unsupported MiniBatchKMeansSklearn checkpoint format. "
                "Legacy pickle/joblib checkpoints are not loaded because they "
                "can execute arbitrary code; re-save with this version."
            )
        handle.seek(0)
        try:
            with np.load(handle, allow_pickle=False) as archive:
                if not isinstance(archive, np.lib.npyio.NpzFile):
                    raise ValueError(
                        "Unsupported MiniBatchKMeansSklearn checkpoint format."
                    )
                if "metadata" not in archive.files:
                    raise ValueError(
                        "Invalid MiniBatchKMeansSklearn checkpoint: missing metadata."
                    )
                arrays = {}
                for name in archive.files:
                    value = archive[name]
                    if not isinstance(value, np.ndarray):
                        raise ValueError(
                            f"Invalid MiniBatchKMeansSklearn checkpoint: entry {name!r} is not a NumPy array."
                        )
                    if value.dtype.hasobject:
                        raise ValueError(
                            "Invalid MiniBatchKMeansSklearn checkpoint: "
                            "object arrays are not allowed."
                        )
                    arrays[name] = np.array(value, copy=True)
        except (
            ValueError,
            zipfile.BadZipFile,
            KeyError,
            EOFError,
        ) as exc:
            raise ValueError(
                f"Invalid or unsupported MiniBatchKMeansSklearn checkpoint: {exc}"
            ) from exc

    meta_bytes = arrays.pop("metadata")
    if meta_bytes.dtype != np.uint8 or meta_bytes.ndim != 1:
        raise ValueError(
            "Invalid MiniBatchKMeansSklearn checkpoint: malformed metadata array."
        )
    try:
        metadata = json.loads(meta_bytes.tobytes().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Invalid MiniBatchKMeansSklearn checkpoint metadata: {exc}"
        ) from exc

    if not isinstance(metadata, dict):
        raise ValueError(
            "Invalid MiniBatchKMeansSklearn checkpoint: metadata must be a dict."
        )
    if metadata.get("format") != _CHECKPOINT_FORMAT:
        raise ValueError(
            "Unsupported MiniBatchKMeansSklearn checkpoint format identifier."
        )
    if metadata.get("version") != _CHECKPOINT_VERSION:
        raise ValueError(
            "Unsupported MiniBatchKMeansSklearn checkpoint version."
        )
    if not isinstance(metadata.get("params"), dict) or not isinstance(
        metadata.get("fitted"), bool
    ):
        raise ValueError(
            "Invalid MiniBatchKMeansSklearn checkpoint: malformed schema."
        )
    return metadata, arrays


def _extract_kmeans_state(kmeans):
    """Extracts data-only metadata and NumPy arrays from a `MiniBatchKMeans`.

    Arguments
    ---------
    kmeans : sklearn.cluster.MiniBatchKMeans
        Estimator instance whose hyperparameters and fitted state are saved.

    Returns
    -------
    tuple of (dict, dict)
        Metadata dictionary and mapping of NumPy arrays to persist.
    """
    raw_params = kmeans.get_params(deep=False)
    params = {}
    arrays = {}
    metadata = {
        "format": _CHECKPOINT_FORMAT,
        "version": _CHECKPOINT_VERSION,
        "params": params,
        "fitted": hasattr(kmeans, "cluster_centers_"),
    }

    for key, value in raw_params.items():
        if key not in _ALLOWED_PARAMS:
            raise ValueError(f"Unsupported MiniBatchKMeans parameter: {key!r}.")
        if key == "init":
            if callable(value):
                raise TypeError(
                    "MiniBatchKMeansSklearn.save does not support callable "
                    "`init` functions in the data-only checkpoint format."
                )
            if isinstance(value, np.ndarray):
                if value.dtype.hasobject:
                    raise TypeError(
                        "MiniBatchKMeansSklearn.save does not support object "
                        "`init` arrays."
                    )
                arrays["param_init"] = np.array(value, copy=True)
                continue
            if not isinstance(value, str):
                raise TypeError(
                    f"Unsupported `init` type in MiniBatchKMeansSklearn.save: {type(value).__name__}"
                )
            params[key] = value
        elif key == "random_state" and isinstance(value, np.random.RandomState):
            rs_meta, rs_keys = _serialize_random_state(value)
            metadata["param_random_state"] = rs_meta
            arrays["param_random_state_keys"] = rs_keys
        else:
            params[key] = _to_json_scalar(value)

    if metadata["fitted"]:
        fitted_scalars = {}
        fitted_arrays = []
        for name in _ALLOWED_FITTED_SCALARS:
            if hasattr(kmeans, name):
                fitted_scalars[name] = _to_json_scalar(getattr(kmeans, name))
        for name in _ALLOWED_FITTED_ARRAYS:
            if hasattr(kmeans, name):
                arr = np.asarray(getattr(kmeans, name))
                if arr.dtype.hasobject:
                    raise TypeError(
                        f"Unsupported object array attribute: {name!r}."
                    )
                fitted_arrays.append(name)
                arrays[f"fitted_{name}"] = np.array(arr, copy=True)
        metadata["fitted_scalars"] = fitted_scalars
        metadata["fitted_arrays"] = fitted_arrays
        if getattr(kmeans, "_random_state", None) is not None:
            rs_meta, rs_keys = _serialize_random_state(kmeans._random_state)
            metadata["fitted_random_state"] = rs_meta
            arrays["fitted_random_state_keys"] = rs_keys

    return metadata, arrays


def _get_effective_n_threads():
    """Returns the effective OpenMP thread count for scikit-learn estimators.

    Returns
    -------
    int
        Effective thread count, defaulting to 1 if the helper is unavailable.
    """
    try:
        from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
    except ImportError:
        return 1
    return int(_openmp_effective_n_threads())


def _restore_kmeans_state(metadata, arrays, kmeans_cls):
    """Validates and reconstructs a `MiniBatchKMeans` from data-only state.

    Arguments
    ---------
    metadata : dict
        Validated checkpoint metadata dictionary.
    arrays : dict
        Mapping of array names to NumPy arrays loaded with `allow_pickle=False`.
    kmeans_cls : type
        The `sklearn.cluster.MiniBatchKMeans` class to instantiate.

    Returns
    -------
    sklearn.cluster.MiniBatchKMeans
        Reconstructed estimator instance.
    """
    raw_params = metadata["params"]
    if not set(raw_params).issubset(_ALLOWED_PARAMS):
        unexpected = sorted(set(raw_params) - set(_ALLOWED_PARAMS))
        raise ValueError(
            f"Invalid MiniBatchKMeansSklearn checkpoint: unexpected params {unexpected}."
        )
    params = {}
    for key, value in raw_params.items():
        if not _is_valid_json_primitive(value, allow_str=True):
            raise ValueError(
                f"Invalid MiniBatchKMeansSklearn checkpoint: bad value for param {key!r}."
            )
        params[key] = value

    expected_arrays = set()
    if "param_init" in arrays:
        if "init" in params:
            raise ValueError(
                "Invalid MiniBatchKMeansSklearn checkpoint: duplicate `init`."
            )
        init_arr = arrays["param_init"]
        if init_arr.ndim != 2 or not np.issubdtype(init_arr.dtype, np.number):
            raise ValueError(
                "Invalid MiniBatchKMeansSklearn checkpoint: malformed `init` array."
            )
        params["init"] = np.array(init_arr, copy=True)
        expected_arrays.add("param_init")

    if "param_random_state" in metadata:
        if "random_state" in params:
            raise ValueError(
                "Invalid MiniBatchKMeansSklearn checkpoint: duplicate `random_state`."
            )
        if "param_random_state_keys" not in arrays:
            raise ValueError(
                "Invalid MiniBatchKMeansSklearn checkpoint: missing `random_state` keys."
            )
        params["random_state"] = _deserialize_random_state(
            metadata["param_random_state"], arrays["param_random_state_keys"]
        )
        expected_arrays.add("param_random_state_keys")

    if not metadata["fitted"]:
        for forbidden in (
            "fitted_scalars",
            "fitted_arrays",
            "fitted_random_state",
        ):
            if forbidden in metadata:
                raise ValueError(
                    "Invalid MiniBatchKMeansSklearn checkpoint: unexpected fitted state."
                )
        if set(arrays) != expected_arrays:
            raise ValueError(
                "Invalid MiniBatchKMeansSklearn checkpoint: unexpected arrays."
            )
        return kmeans_cls(**params)

    fitted_scalars = metadata.get("fitted_scalars")
    fitted_arrays = metadata.get("fitted_arrays")
    if not isinstance(fitted_scalars, dict) or not isinstance(
        fitted_arrays, list
    ):
        raise ValueError(
            "Invalid MiniBatchKMeansSklearn checkpoint: missing fitted state."
        )
    if not set(fitted_scalars).issubset(_ALLOWED_FITTED_SCALARS):
        unexpected = sorted(set(fitted_scalars) - set(_ALLOWED_FITTED_SCALARS))
        raise ValueError(
            f"Invalid MiniBatchKMeansSklearn checkpoint: unexpected fitted scalars {unexpected}."
        )
    for key, value in fitted_scalars.items():
        if not _is_valid_json_primitive(value, allow_str=False):
            raise ValueError(
                f"Invalid MiniBatchKMeansSklearn checkpoint: bad value for fitted scalar {key!r}."
            )
    if (
        len(fitted_arrays) != len(set(fitted_arrays))
        or not all(isinstance(name, str) for name in fitted_arrays)
        or not set(fitted_arrays).issubset(_ALLOWED_FITTED_ARRAYS)
    ):
        raise ValueError(
            "Invalid MiniBatchKMeansSklearn checkpoint: invalid fitted array list."
        )
    for required_arr in ("cluster_centers_", "_counts"):
        if required_arr not in fitted_arrays:
            raise ValueError(
                f"Invalid MiniBatchKMeansSklearn checkpoint: missing {required_arr!r}."
            )
    if "n_features_in_" not in fitted_scalars:
        raise ValueError(
            "Invalid MiniBatchKMeansSklearn checkpoint: missing 'n_features_in_'."
        )

    for name in fitted_arrays:
        array_key = f"fitted_{name}"
        if array_key not in arrays:
            raise ValueError(
                f"Invalid MiniBatchKMeansSklearn checkpoint: missing array {array_key!r}."
            )
        expected_arrays.add(array_key)

    fitted_rng = None
    if "fitted_random_state" in metadata:
        if "fitted_random_state_keys" not in arrays:
            raise ValueError(
                "Invalid MiniBatchKMeansSklearn checkpoint: missing fitted RNG keys."
            )
        fitted_rng = _deserialize_random_state(
            metadata["fitted_random_state"], arrays["fitted_random_state_keys"]
        )
        expected_arrays.add("fitted_random_state_keys")

    if set(arrays) != expected_arrays:
        raise ValueError(
            "Invalid MiniBatchKMeansSklearn checkpoint: unexpected arrays."
        )

    centers = arrays["fitted_cluster_centers_"]
    counts = arrays["fitted__counts"]
    n_features_in = fitted_scalars["n_features_in_"]
    if centers.ndim != 2 or not np.issubdtype(centers.dtype, np.floating):
        raise ValueError(
            "Invalid MiniBatchKMeansSklearn checkpoint: malformed cluster centers."
        )
    if (
        counts.ndim != 1
        or not np.issubdtype(counts.dtype, np.number)
        or counts.shape[0] != centers.shape[0]
    ):
        raise ValueError(
            "Invalid MiniBatchKMeansSklearn checkpoint: malformed cluster counts."
        )
    if (
        isinstance(n_features_in, bool)
        or not isinstance(n_features_in, int)
        or n_features_in != centers.shape[1]
    ):
        raise ValueError(
            "Invalid MiniBatchKMeansSklearn checkpoint: n_features_in_ mismatch."
        )
    if "labels_" in fitted_arrays:
        labels = arrays["fitted_labels_"]
        if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(
                "Invalid MiniBatchKMeansSklearn checkpoint: malformed labels array."
            )

    kmeans = kmeans_cls(**params)
    if (
        isinstance(kmeans.n_clusters, int)
        and centers.shape[0] != kmeans.n_clusters
    ):
        raise ValueError(
            "Invalid MiniBatchKMeansSklearn checkpoint: n_clusters mismatch."
        )

    for key, value in fitted_scalars.items():
        setattr(kmeans, key, value)
    for name in fitted_arrays:
        setattr(kmeans, name, np.array(arrays[f"fitted_{name}"], copy=True))
    if fitted_rng is not None:
        kmeans._random_state = fitted_rng
    kmeans._n_threads = _get_effective_n_threads()
    return kmeans


@checkpoints.register_checkpoint_hooks
class MiniBatchKMeansSklearn(torch.nn.Module):
    """A wrapper for scikit-learn MiniBatchKMeans, providing integration with PyTorch tensors.

    See https://scikit-learn.org/stable/modules/generated/sklearn.cluster.MiniBatchKMeans.html.

    Arguments
    ---------
    *args : tuple
        Positional arguments passed to scikit-learn `MiniBatchKMeans`.
    **kwargs : dict
        Keyword arguments passed to scikit-learn `MiniBatchKMeans`.

    Example
    -------
    >>> import torch
    >>> device = "cpu"
    >>> n_clusters = 20
    >>> batch_size = 8
    >>> seq_length = 100
    >>> hidden_size = 256
    >>> model = MiniBatchKMeansSklearn(n_clusters).to(device)
    >>> input = torch.randn(batch_size, seq_length, hidden_size, device=device)
    >>> model.partial_fit(input)
    >>> labels = model(input)
    >>> labels.shape
    torch.Size([8, 100])
    >>> centers = model.cluster_centers
    >>> centers.shape
    torch.Size([20, 256])
    >>> len(list(model.buffers()))
    1
    >>> model.n_steps
    1
    >>> inertia = model.inertia(input)
    """

    def __init__(self, *args, **kwargs):
        try:
            from sklearn.cluster import MiniBatchKMeans
        except ImportError:
            err_msg = "The optional dependency `scikit-learn` must be installed to use this module.\n"
            err_msg += "Install using `pip install scikit-learn`.\n"
            raise ImportError(err_msg)

        super().__init__()
        self.kmeans = MiniBatchKMeans(*args, **kwargs)
        self.device = torch.device("cpu")
        self.register_buffer(
            "cluster_centers", self.cluster_centers_, persistent=False
        )

    def to(self, device=None, **kwargs):
        """See documentation of `torch.nn.Module.to`."""
        self.device = device
        return super().to(device)

    @checkpoints.mark_as_saver
    def save(self, path):
        """Saves the model to the specified file in a data-only NumPy archive.

        The checkpoint stores JSON metadata and NumPy arrays with no pickle
        payload, written through an open file handle so the target path is not
        modified with an extra `.npz` suffix.

        Arguments
        ---------
        path : str or pathlib.Path
            The file path to save the model.
        """
        metadata, arrays = _extract_kmeans_state(self.kmeans)
        meta_bytes = np.frombuffer(
            json.dumps(metadata, sort_keys=True).encode("utf-8"), dtype=np.uint8
        )
        with open(path, "wb") as handle:
            np.savez(handle, metadata=meta_bytes, **arrays)

    @checkpoints.mark_as_loader
    def load(self, path, end_of_epoch):
        """Loads the model from a data-only NumPy checkpoint archive.

        Checkpoints are parsed strictly with `allow_pickle=False` and validated
        against an allowlist of `MiniBatchKMeans` parameters and numeric state.
        Legacy pickle/joblib checkpoints are rejected with `ValueError` because
        deserializing them can execute arbitrary code.

        Arguments
        ---------
        path : str or pathlib.Path
            The file path from which to load the model.
        end_of_epoch : bool
            Indicates if this load is triggered at the end of an epoch.
        """
        from sklearn.cluster import MiniBatchKMeans

        metadata, arrays = _read_kmeans_checkpoint(path)
        self.kmeans = _restore_kmeans_state(metadata, arrays, MiniBatchKMeans)
        self.cluster_centers = self.cluster_centers_

    def fit(self, input):
        """Fits the model to the input data.

        Arguments
        ---------
        input : torch.Tensor
            The input data tensor of shape (..., n_features).
        """
        numpy_input = input.detach().flatten(end_dim=-2).cpu().numpy()
        self.kmeans.fit(numpy_input)
        self.cluster_centers = self.cluster_centers_

    def partial_fit(self, input):
        """Performs an incremental fit of the model on the input data.

        Arguments
        ---------
        input : torch.Tensor
            The input data tensor of shape (..., n_features).
        """
        numpy_input = input.detach().flatten(end_dim=-2).cpu().numpy()
        self.kmeans.partial_fit(numpy_input)
        self.cluster_centers = self.cluster_centers_

    def forward(self, input):
        """Predicts cluster indices for the input data.

        Arguments
        ---------
        input : torch.Tensor
            The input data tensor of shape (..., n_features).

        Returns
        -------
        torch.Tensor
            Predicted cluster indices of shape (...,).
        """
        numpy_input = input.detach().flatten(end_dim=-2).cpu().numpy()
        cluster_idxes = self.kmeans.predict(numpy_input)
        cluster_idxes = torch.tensor(cluster_idxes, device=self.device).long()
        cluster_idxes = cluster_idxes.reshape(input.shape[:-1])
        return cluster_idxes

    def inertia(self, input):
        """Returns the inertia of the clustering.

        Arguments
        ---------
        input : torch.Tensor
            The input data tensor of shape (..., n_features).

        Returns
        -------
        torch.Tensor
            Inertia (sum of squared distances to the cluster centers).
        """
        numpy_input = input.detach().flatten(end_dim=-2).cpu().numpy()
        score = self.kmeans.score(numpy_input)
        inertia = -torch.tensor(score, device=self.device).float()
        return inertia

    @property
    def n_steps(self):
        """Returns the number of minibatches processed.

        Returns
        -------
        int
            Number of minibatches processed.
        """
        return self.kmeans.n_steps_

    @property
    def cluster_centers_(self):
        """Returns the cluster centers.

        Returns
        -------
        torch.Tensor
            Cluster centers of shape (n_clusters, n_features).
        """
        if hasattr(self.kmeans, "cluster_centers_"):
            cluster_centers = self.kmeans.cluster_centers_
            cluster_centers = torch.tensor(
                cluster_centers, device=self.device
            ).float()
        else:
            cluster_centers = torch.tensor(0.0, device=self.device)
        return cluster_centers
