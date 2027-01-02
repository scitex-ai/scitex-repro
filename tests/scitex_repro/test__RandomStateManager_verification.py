"""Result verification, fingerprints, and the verification cache."""

import numpy as np
import pytest
import scitex_logging as slogging

from scitex_repro import RandomStateManager

try:
    import torch  # noqa: F401
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

try:
    import pandas as _pd  # noqa: F401
    _HAS_PANDAS = True
except ImportError:
    _HAS_PANDAS = False

_TORCH_REQUIRED = pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
_PANDAS_REQUIRED = pytest.mark.skipif(not _HAS_PANDAS, reason="pandas not installed")


# ============================================================================
# clear_cache
# ============================================================================

def test_clear_cache_with_no_pattern_removes_all_json_files(tmp_path):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    for name in ("test1.json", "test2.json", "test3.json"):
        (tmp_path / name).write_text("{}")
    # Act
    removed = mgr.clear_cache()
    # Assert
    assert removed == 3


def test_clear_cache_with_no_pattern_leaves_no_json_files(tmp_path):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    for name in ("test1.json", "test2.json", "test3.json"):
        (tmp_path / name).write_text("{}")
    # Act
    mgr.clear_cache()
    remaining = list(tmp_path.glob("*.json"))
    # Assert
    assert remaining == []


def test_clear_cache_with_glob_pattern_removes_matching_files(tmp_path):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    (tmp_path / "exp_001.json").write_text("{}")
    (tmp_path / "exp_002.json").write_text("{}")
    (tmp_path / "other.json").write_text("{}")
    # Act
    removed = mgr.clear_cache("exp_*")
    # Assert
    assert removed == 2


def test_clear_cache_with_glob_pattern_preserves_non_matching_files(tmp_path):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    (tmp_path / "exp_001.json").write_text("{}")
    (tmp_path / "exp_002.json").write_text("{}")
    (tmp_path / "other.json").write_text("{}")
    # Act
    mgr.clear_cache("exp_*")
    # Assert
    assert (tmp_path / "other.json").exists()


def test_clear_cache_with_exact_name_removes_exactly_one_file(tmp_path):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    (tmp_path / "target.json").write_text("{}")
    (tmp_path / "keep.json").write_text("{}")
    # Act
    removed = mgr.clear_cache("target")
    # Assert
    assert removed == 1


def test_clear_cache_with_exact_name_removes_only_target_file(tmp_path):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    (tmp_path / "target.json").write_text("{}")
    (tmp_path / "keep.json").write_text("{}")
    # Act
    mgr.clear_cache("target")
    # Assert
    assert not (tmp_path / "target.json").exists()


def test_clear_cache_with_exact_name_preserves_unrelated_file(tmp_path):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    (tmp_path / "target.json").write_text("{}")
    (tmp_path / "keep.json").write_text("{}")
    # Act
    mgr.clear_cache("target")
    # Assert
    assert (tmp_path / "keep.json").exists()


def test_clear_cache_with_name_list_removes_count_matching_list_length(tmp_path):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "b.json").write_text("{}")
    (tmp_path / "c.json").write_text("{}")
    # Act
    removed = mgr.clear_cache(["a", "b"])
    # Assert
    assert removed == 2


def test_clear_cache_with_name_list_preserves_files_not_in_list(tmp_path):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "b.json").write_text("{}")
    (tmp_path / "c.json").write_text("{}")
    # Act
    mgr.clear_cache(["a", "b"])
    # Assert
    assert (tmp_path / "c.json").exists()


def test_clear_cache_with_nonexistent_name_returns_zero(tmp_path):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    # Act
    removed = mgr.clear_cache("nonexistent")
    # Assert
    assert removed == 0


def test_clear_cache_with_empty_directory_returns_zero(tmp_path):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    # Act
    removed = mgr.clear_cache()
    # Assert
    assert removed == 0


# ============================================================================
# _compute_hash
# ============================================================================

def test_compute_hash_of_numpy_array_returns_string():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    arr = np.array([1, 2, 3, 4, 5])
    # Act
    h = mgr._compute_hash(arr)
    # Assert
    assert isinstance(h, str)


def test_compute_hash_of_numpy_array_returns_32_char_string():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    arr = np.array([1, 2, 3, 4, 5])
    # Act
    h = mgr._compute_hash(arr)
    # Assert
    assert len(h) == 32


def test_compute_hash_of_list_returns_string():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    h = mgr._compute_hash([1, 2, 3, 4, 5])
    # Assert
    assert isinstance(h, str)


def test_compute_hash_of_list_returns_32_char_string():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    h = mgr._compute_hash([1, 2, 3, 4, 5])
    # Assert
    assert len(h) == 32


def test_compute_hash_of_dict_returns_string():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    h = mgr._compute_hash({"a": 1, "b": 2, "c": 3})
    # Assert
    assert isinstance(h, str)


def test_compute_hash_of_dict_returns_32_char_string():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    h = mgr._compute_hash({"a": 1, "b": 2, "c": 3})
    # Assert
    assert len(h) == 32


def test_compute_hash_of_dict_is_independent_of_key_order():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    h1 = mgr._compute_hash({"a": 1, "b": 2})
    # Act
    h2 = mgr._compute_hash({"b": 2, "a": 1})
    # Assert
    assert h1 == h2


def test_compute_hash_of_tuple_returns_32_char_string():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    h = mgr._compute_hash((1, 2, 3, 4, 5))
    # Assert
    assert len(h) == 32


def test_compute_hash_of_string_returns_32_char_string():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    h = mgr._compute_hash("test string")
    # Assert
    assert len(h) == 32


def test_compute_hash_of_int_returns_32_char_string():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    h = mgr._compute_hash(42)
    # Assert
    assert len(h) == 32


def test_compute_hash_of_float_returns_32_char_string():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    h = mgr._compute_hash(3.14)
    # Assert
    assert len(h) == 32


def test_compute_hash_of_bool_returns_32_char_string():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    h = mgr._compute_hash(True)
    # Assert
    assert len(h) == 32


@_TORCH_REQUIRED
def test_compute_hash_of_torch_tensor_returns_32_char_string():
    # Arrange
    torch = pytest.importorskip("torch")
    mgr = RandomStateManager(seed=42, verbose=False)
    tensor = torch.tensor([1.0, 2.0, 3.0])
    # Act
    h = mgr._compute_hash(tensor)
    # Assert
    assert len(h) == 32


@_PANDAS_REQUIRED
def test_compute_hash_of_pandas_dataframe_returns_32_char_string():
    # Arrange
    import pandas as pd
    mgr = RandomStateManager(seed=42, verbose=False)
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    # Act
    h = mgr._compute_hash(df)
    # Assert
    assert len(h) == 32


@_PANDAS_REQUIRED
def test_compute_hash_of_pandas_series_returns_32_char_string():
    # Arrange
    import pandas as pd
    mgr = RandomStateManager(seed=42, verbose=False)
    series = pd.Series([1, 2, 3, 4, 5])
    # Act
    h = mgr._compute_hash(series)
    # Assert
    assert len(h) == 32


def test_compute_hash_is_deterministic_for_identical_input():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    arr = np.array([1, 2, 3])
    h1 = mgr._compute_hash(arr)
    # Act
    h2 = mgr._compute_hash(arr)
    # Assert
    assert h1 == h2


def test_compute_hash_differs_for_arrays_differing_by_one_element():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    h1 = mgr._compute_hash(np.array([1, 2, 3]))
    # Act
    h2 = mgr._compute_hash(np.array([1, 2, 4]))
    # Assert
    assert h1 != h2


# ============================================================================
# Deliberate verification confirmation output
# ============================================================================


@pytest.mark.parametrize("level", ["INFO", "WARNING", "ERROR"])
@pytest.mark.parametrize("name", ["confirmation", "日本語 'confirmation'"])
def test_verify_repeat_confirmation_is_verbatim_stdout_at_log_threshold(
    tmp_path, capsys, level, name
):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    mgr.verify("confirmation-payload", name)
    cache_before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    previous_level = slogging.get_level()
    slogging.set_level(level)
    expected_level = slogging.get_level()
    capsys.readouterr()
    # Act
    try:
        result = mgr.verify("confirmation-payload", name)
        captured = capsys.readouterr()
        level_after = slogging.get_level()
    finally:
        slogging.set_level(previous_level)
    cache_after = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    # Assert
    assert (result, captured.out, captured.err, level_after, cache_after) == (
        True,
        f"OK: Reproducibility verified for '{name}'\n",
        "",
        expected_level,
        cache_before,
    )


@pytest.mark.parametrize("verbose,instance_verbose", [(False, True), (False, False), (None, False), (0, True)])
def test_verify_repeat_falsey_effective_verbose_stays_quiet(
    tmp_path, capsys, verbose, instance_verbose
):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    mgr.verbose = instance_verbose
    mgr.verify("confirmation-payload", "quiet", verbose=False)
    capsys.readouterr()
    # Act
    result = mgr.verify("confirmation-payload", "quiet", verbose=verbose)
    captured = capsys.readouterr()
    # Assert
    assert (result, captured.out, captured.err) == (True, "", "")


@pytest.mark.parametrize("level", ["INFO", "WARNING", "ERROR"])
def test_verify_none_verbose_uses_truthy_instance_confirmation(
    tmp_path, capsys, level
):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    mgr.verbose = True
    mgr.verify("confirmation-payload", "instance", verbose=False)
    previous_level = slogging.get_level()
    slogging.set_level(level)
    capsys.readouterr()
    # Act
    try:
        result = mgr.verify("confirmation-payload", "instance", verbose=None)
        captured = capsys.readouterr()
    finally:
        slogging.set_level(previous_level)
    # Assert
    assert (result, captured.out, captured.err) == (
        True, "OK: Reproducibility verified for 'instance'\n", ""
    )


@pytest.mark.parametrize("level", ["INFO", "WARNING", "ERROR"])
def test_verify_first_cache_call_does_not_confirm_even_when_verbose(
    tmp_path, capsys, level
):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    previous_level = slogging.get_level()
    slogging.set_level(level)
    capsys.readouterr()
    # Act
    try:
        result = mgr.verify("confirmation-payload", "first", verbose=True)
        captured = capsys.readouterr()
    finally:
        slogging.set_level(previous_level)
    # Assert
    assert (result, captured.out, captured.err, (tmp_path / "first.json").is_file()) == (
        True, "", "", True
    )


def test_verify_falsey_verbose_mismatch_preserves_cache_and_returns_false(
    tmp_path, capsys
):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    mgr.verify("original-payload", "mismatch", verbose=False)
    cache_before = (tmp_path / "mismatch.json").read_bytes()
    capsys.readouterr()
    # Act
    result = mgr.verify("different-payload", "mismatch", verbose=False)
    captured = capsys.readouterr()
    cache_after = (tmp_path / "mismatch.json").read_bytes()
    # Assert
    assert (result, captured.out, captured.err, cache_after) == (
        False, "", "", cache_before
    )


@pytest.mark.parametrize("level", ["INFO", "WARNING", "ERROR"])
def test_verify_verbose_mismatch_keeps_exception_and_stderr_diagnostics(
    tmp_path, capsys, level
):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    mgr.verify("original-payload", "mismatch", verbose=False)
    cache_before = (tmp_path / "mismatch.json").read_bytes()
    previous_level = slogging.get_level()
    slogging.set_level(level)
    error_message = None
    capsys.readouterr()
    # Act
    try:
        try:
            mgr.verify("different-payload", "mismatch", verbose=True)
        except ValueError as error:
            error_message = str(error)
        captured = capsys.readouterr()
    finally:
        slogging.set_level(previous_level)
    cache_after = (tmp_path / "mismatch.json").read_bytes()
    # Assert
    assert (
        error_message,
        captured.out,
        "WARNING: Reproducibility broken for 'mismatch'!" in captured.err,
        "Expected:" in captured.err,
        "Got:" in captured.err,
        "OK: Reproducibility verified" in captured.err,
        cache_after,
    ) == (
        "Reproducibility verification failed for 'mismatch'", "", True, True,
        True, False, cache_before
    )


if __name__ == "__main__":
    import os
    pytest.main([os.path.abspath(__file__)])
