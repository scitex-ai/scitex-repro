"""Random-state manager construction and seeding."""

import random
import subprocess
import sys
import traceback
import warnings
from pathlib import Path

import numpy as np
import pytest

from scitex_repro import RandomStateManager, fix_seeds, get, reset

try:
    import torch  # noqa: F401

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

_TORCH_REQUIRED = pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")


# ============================================================================
# Basic construction
# ============================================================================


def test_random_state_manager_instance_is_not_none_when_constructed():
    # Arrange
    seed = 42
    # Act
    mgr = RandomStateManager(seed=seed, verbose=False)
    # Assert
    assert mgr is not None


def test_random_state_manager_records_seed_on_construction():
    # Arrange
    seed = 42
    # Act
    mgr = RandomStateManager(seed=seed, verbose=False)
    # Assert
    assert mgr.seed == seed


def test_random_state_manager_records_verbose_true_on_construction():
    # Arrange
    # (no inputs)
    # Act
    mgr = RandomStateManager(seed=42, verbose=True)
    # Assert
    assert mgr.verbose is True


def test_random_state_manager_uses_default_seed_42_when_unspecified():
    # Arrange
    # (no inputs)
    # Act
    mgr = RandomStateManager(verbose=False)
    # Assert
    assert mgr.seed == 42


def test_random_state_manager_accepts_custom_seed_value():
    # Arrange
    seed = 123
    # Act
    mgr = RandomStateManager(seed=seed, verbose=False)
    # Assert
    assert mgr.seed == seed


# ============================================================================
# Seed fixing for Python / NumPy / torch
# ============================================================================


def test_construction_seeds_python_random_for_reproducibility():
    # Arrange
    RandomStateManager(seed=42, verbose=False)
    val1 = random.random()
    RandomStateManager(seed=42, verbose=False)
    # Act
    val2 = random.random()
    # Assert
    assert val1 == val2


def test_cold_construction_normalizes_python_random_after_framework_imports():
    # Arrange — a fresh process prevents test collection or order warming ML imports.
    script = """
import random
from scitex_repro import RandomStateManager

expected = random.Random(42).random()
RandomStateManager(seed=42)
first = random.random()
RandomStateManager(seed=42)
second = random.random()
assert (first, second) == (expected, expected), (first, second, expected)
"""
    # Act
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
    )
    # Assert
    assert result.returncode == 0, result.stdout + result.stderr


def test_construction_seeds_numpy_random_for_reproducibility():
    # Arrange
    RandomStateManager(seed=42, verbose=False)
    arr1 = np.random.rand(5)
    RandomStateManager(seed=42, verbose=False)
    # Act
    arr2 = np.random.rand(5)
    # Assert
    assert np.array_equal(arr1, arr2)


def test_different_seeds_produce_different_python_random_outputs():
    # Arrange
    RandomStateManager(seed=42, verbose=False)
    val1 = random.random()
    RandomStateManager(seed=123, verbose=False)
    # Act
    val2 = random.random()
    # Assert
    assert val1 != val2


@_TORCH_REQUIRED
def test_construction_seeds_torch_random_when_torch_is_available():
    # Arrange
    torch = pytest.importorskip("torch")
    RandomStateManager(seed=42, verbose=False)
    t1 = torch.rand(5)
    RandomStateManager(seed=42, verbose=False)
    # Act
    t2 = torch.rand(5)
    # Assert
    assert torch.allclose(t1, t2)


# ============================================================================
# Global singleton
# ============================================================================


def test_get_returns_same_global_instance_across_two_calls():
    # Arrange
    mgr1 = get()
    # Act
    mgr2 = get()
    # Assert
    assert mgr1 is mgr2


def test_reset_creates_new_distinct_global_instance():
    # Arrange
    mgr1 = get()
    # Act
    mgr2 = reset(seed=123, verbose=False)
    # Assert
    assert mgr1 is not mgr2


def test_reset_applies_supplied_seed_to_new_global_instance():
    # Arrange
    # (no inputs)
    # Act
    mgr = reset(seed=123, verbose=False)
    # Assert
    assert mgr.seed == 123


def test_reset_replaces_previous_global_instance_with_new_object():
    # Arrange
    reset(seed=42, verbose=False)
    mgr1 = get()
    # Act
    mgr2 = reset(seed=999, verbose=False)
    # Assert
    assert mgr1 is not mgr2


def test_reset_with_999_records_999_on_returned_manager():
    # Arrange
    reset(seed=42, verbose=False)
    # Act
    mgr = reset(seed=999, verbose=False)
    # Assert
    assert mgr.seed == 999


# ============================================================================
# Legacy fix_seeds shim
# ============================================================================


def test_fix_seeds_legacy_helper_is_callable_at_module_level():
    # Arrange
    # (no inputs)
    # Act
    is_callable = callable(fix_seeds)
    # Assert
    assert is_callable


def test_fix_seeds_returns_random_state_manager_instance():
    # Arrange
    # (no inputs)
    # Act
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        mgr = fix_seeds(seed=42)
    # Assert
    assert isinstance(mgr, RandomStateManager)


def test_fix_seeds_returned_manager_records_supplied_seed():
    # Arrange
    # (no inputs)
    # Act
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        mgr = fix_seeds(seed=42)
    # Assert
    assert mgr.seed == 42


def test_fix_seeds_emits_deprecation_warning_when_called():
    # Arrange
    # (no inputs)
    # Act
    ctx = pytest.warns(DeprecationWarning)
    # Assert
    with ctx:
        fix_seeds(seed=42)


def test_fix_seeds_seeds_python_random_module_for_reproducibility():
    # Arrange
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        fix_seeds(seed=42)
    val1 = random.random()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        fix_seeds(seed=42)
    # Act
    val2 = random.random()
    # Assert
    assert val1 == val2


# ============================================================================
# Optional-framework seeding — TensorFlow / JAX
# ============================================================================


@pytest.fixture
def tensorflow():
    try:
        return pytest.importorskip("tensorflow")
    except AttributeError as exc:
        known_error = (
            "builtin_function_or_method" in str(exc)
            and "has no attribute" in str(exc)
            and "_tf_api_names" in str(exc)
            and any(
                Path(frame.filename).parts[-5:]
                == ("tensorflow", "python", "ops", "numpy_ops", "np_dtypes.py")
                for frame in traceback.extract_tb(exc.__traceback__)
            )
        )
        if not known_error:
            raise
        pytest.skip(f"TensorFlow cannot be imported with NumPy {np.__version__}: {exc}")


def test_construction_seeds_tensorflow_random_when_tensorflow_is_available(tensorflow):
    # Arrange
    tf = tensorflow
    RandomStateManager(seed=42, verbose=False)
    t1 = tf.random.uniform([5])
    RandomStateManager(seed=42, verbose=False)
    # Act
    t2 = tf.random.uniform([5])
    # Assert
    assert bool(tf.reduce_all(tf.equal(t1, t2)))


def test_construction_warns_once_and_keeps_numpy_when_tensorflow_import_is_broken(
    tmp_path,
):
    # Arrange
    failure = "'builtin_function_or_method' object has no attribute '_tf_api_names'"
    (tmp_path / "tensorflow.py").write_text(
        f"raise AttributeError({failure!r})\n", encoding="utf-8"
    )
    script = """
import sys

sys.modules["torch"] = None
sys.modules["jax"] = None

from scitex_repro import RandomStateManager

manager = RandomStateManager(seed=42)
manager.get_np_generator("after-tensorflow").random()
"""
    expected = f"TensorFlow seeding skipped: AttributeError: {failure}"
    # Act
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    # Assert
    output = result.stdout + result.stderr
    assert (result.returncode, output.count(expected)) == (0, 1), output


def test_construction_derives_jax_key_from_seed_when_jax_is_available():
    # Arrange
    jax = pytest.importorskip("jax")
    expected = jax.random.PRNGKey(42)
    # Act
    mgr = RandomStateManager(seed=42, verbose=False)
    # Assert
    assert bool((jax.numpy.asarray(mgr._jax_key) == jax.numpy.asarray(expected)).all())


# ============================================================================
# Edge cases — seeds and names
# ============================================================================


def test_random_state_manager_accepts_seed_zero():
    # Arrange
    # (no inputs)
    # Act
    mgr = RandomStateManager(seed=0, verbose=False)
    # Assert
    assert mgr.seed == 0


def test_random_state_manager_accepts_large_seed_value():
    # Arrange
    large_seed = 2**31 - 1
    # Act
    mgr = RandomStateManager(seed=large_seed, verbose=False)
    # Assert
    assert mgr.seed == large_seed


def test_named_generator_with_special_characters_in_name_is_not_none():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    gen = mgr("data-model_v1")
    # Assert
    assert gen is not None


def test_named_generator_with_digit_characters_in_name_is_not_none():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    gen = mgr("data123")
    # Assert
    assert gen is not None


# ============================================================================
# Verification API surface
# ============================================================================


def test_random_state_manager_has_verify_attribute():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    present = hasattr(mgr, "verify")
    # Assert
    assert present


def test_random_state_manager_verify_attribute_is_callable():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    is_callable = callable(mgr.verify)
    # Assert
    assert is_callable


def test_verify_first_call_returns_true_for_freshly_cached_name(tmp_path):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    data = np.array([1, 2, 3, 4, 5])
    # Act
    result = mgr.verify(data, "test_data")
    # Assert
    assert result is True
