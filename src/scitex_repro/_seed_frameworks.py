"""Seed Python, NumPy, and optional frameworks for a random-state manager."""

import os


def seed_frameworks(manager, verbose, log):
    # OS environment
    os.environ["PYTHONHASHSEED"] = str(manager.seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    fixed_modules = []

    # Python random
    try:
        import random

        random.seed(manager.seed)
        fixed_modules.append("random")
    except ImportError:
        pass

    # NumPy
    try:
        import numpy as np

        np.random.seed(manager.seed)
        # Also set default_rng for new API
        manager._np = np
        manager._np_default_rng = np.random.default_rng(manager.seed)
        fixed_modules.append("numpy")
    except ImportError:
        manager._np = None

    # PyTorch
    try:
        import torch

        torch.manual_seed(manager.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(manager.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            fixed_modules.append("torch+cuda")
        else:
            fixed_modules.append("torch")
    except Exception as e:
        # ImportError: torch not installed (silent skip).
        # Anything else (e.g. CUDA driver mismatch, broken install): log
        # at debug and skip. Auto-seed is best-effort — a misconfigured
        # ML runtime should never block @stx.session for non-ML users.
        log.debug(f"torch seed skipped: {type(e).__name__}: {e}")

    # TensorFlow
    try:
        import tensorflow as tf

        tf.random.set_seed(manager.seed)
        fixed_modules.append("tensorflow")
    except Exception as e:
        # A missing optional framework is normal. A broken installation
        # needs a diagnostic even when the manager is quiet.
        if not (isinstance(e, ModuleNotFoundError) and e.name == "tensorflow"):
            detail = " ".join(str(e).splitlines())
            log.warning(f"TensorFlow seeding skipped: {type(e).__name__}: {detail}")

    # JAX (deferred import to avoid circular imports)
    try:
        import jax

        manager._jax_key = jax.random.PRNGKey(manager.seed)
        fixed_modules.append("jax")
    except (ImportError, AttributeError, RuntimeError):
        # ImportError: jax not installed
        # AttributeError: circular import in jax._src.clusters
        # RuntimeError: other jax initialization errors
        manager._jax_key = None
        pass

    # First-time framework imports can consume Python and NumPy global
    # entropy. Normalize both streams after framework initialization so
    # cold and warm manager construction leave the same seeded state.
    import random as _random

    _random.seed(manager.seed)
    try:
        import numpy as _np

        _np.random.seed(manager.seed)
    except ImportError:
        pass

    if verbose and fixed_modules:
        log.info(f"Fixed random seeds for: {', '.join(fixed_modules)}")
