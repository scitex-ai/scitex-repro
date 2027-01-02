"""Calculate fingerprints for the reproducibility cache."""

import hashlib
import json
from typing import Any


def fingerprint(obj: Any) -> str:
    """
    Compute hash for various object types.

    Supports:
    - NumPy arrays
    - PyTorch tensors
    - TensorFlow tensors
    - JAX arrays
    - Pandas DataFrames/Series
    - Lists, tuples, dicts
    - Basic types (int, float, str, bool)
    """
    import numpy as np

    # NumPy array
    if isinstance(obj, np.ndarray):
        return hashlib.sha256(obj.tobytes()).hexdigest()[:32]

    # PyTorch tensor
    try:
        import torch

        if isinstance(obj, torch.Tensor):
            # Move to CPU and convert to numpy for consistent hashing
            obj_np = obj.detach().cpu().numpy()
            return hashlib.sha256(obj_np.tobytes()).hexdigest()[:32]
    except ImportError:
        pass

    # TensorFlow tensor — catch any import-time failure (protobuf
    # runtime version mismatch raises VersionError, not ImportError).
    try:
        import tensorflow as tf

        if isinstance(obj, (tf.Tensor, tf.Variable)):
            obj_np = obj.numpy()
            return hashlib.sha256(obj_np.tobytes()).hexdigest()[:32]
    except Exception:
        pass

    # JAX array
    try:
        import jax.numpy as jnp

        if isinstance(obj, jnp.ndarray):
            obj_np = np.array(obj)
            return hashlib.sha256(obj_np.tobytes()).hexdigest()[:32]
    except (ImportError, AttributeError, RuntimeError):
        pass

    # Pandas DataFrame/Series
    try:
        import pandas as pd

        if isinstance(obj, (pd.DataFrame, pd.Series)):
            obj_str = obj.to_json(orient="split", date_format="iso")
            return hashlib.sha256(obj_str.encode()).hexdigest()[:32]
    except ImportError:
        pass

    # Lists and tuples - convert to numpy array if numeric
    if isinstance(obj, (list, tuple)):
        try:
            obj_np = np.array(obj)
            if obj_np.dtype != object:  # Numeric array
                return hashlib.sha256(obj_np.tobytes()).hexdigest()[:32]
        except BaseException:
            pass
        # Fall through to string representation

    # Dictionaries - serialize to JSON
    if isinstance(obj, dict):
        try:
            obj_str = json.dumps(obj, sort_keys=True, default=str)
            return hashlib.sha256(obj_str.encode()).hexdigest()[:32]
        except BaseException:
            pass

    # Default: convert to string
    obj_str = str(obj)
    return hashlib.sha256(obj_str.encode()).hexdigest()[:32]
