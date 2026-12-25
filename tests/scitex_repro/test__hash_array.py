#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Time-stamp: "2026-05-18"
# File: tests/scitex_repro/test__hash_array.py

"""Tests for hash_array function.

All tests follow the SciTeX no-mocks + AAA + single-assert testing
discipline (see scitex general skills 02_package_12_no-mocks.md and
02_package_13_test-quality.md).
"""

import tracemalloc

import numpy as np
import pytest

from scitex_repro import hash_array


# ----- basic behaviour -------------------------------------------------------

def test_hash_array_function_is_callable_at_module_level():
    # Arrange
    # (no inputs)
    # Act
    is_callable = callable(hash_array)
    # Assert
    assert is_callable


def test_hash_array_returns_string_for_simple_1d_array():
    # Arrange
    arr = np.array([1, 2, 3, 4, 5])
    # Act
    result = hash_array(arr)
    # Assert
    assert isinstance(result, str)


def test_hash_array_returns_sixteen_char_digest_for_1d_array():
    # Arrange
    arr = np.array([1, 2, 3, 4, 5])
    # Act
    result = hash_array(arr)
    # Assert
    assert len(result) == 16


def test_hash_array_returns_sixteen_char_digest_for_2d_array():
    # Arrange
    arr = np.array([[1, 2], [3, 4]])
    # Act
    result = hash_array(arr)
    # Assert
    assert len(result) == 16


def test_hash_array_returns_sixteen_char_digest_for_float_array():
    # Arrange
    arr = np.array([1.1, 2.2, 3.3])
    # Act
    result = hash_array(arr)
    # Assert
    assert len(result) == 16


# ----- determinism -----------------------------------------------------------

def test_hash_array_returns_identical_hash_for_same_array_object():
    # Arrange
    arr = np.array([1, 2, 3, 4, 5])
    # Act
    hashes = (hash_array(arr), hash_array(arr))
    # Assert
    assert hashes[0] == hashes[1]


def test_hash_array_returns_different_hash_for_one_element_change():
    # Arrange
    arr1 = np.array([1, 2, 3, 4, 5])
    arr2 = np.array([1, 2, 3, 4, 6])
    # Act
    hashes = (hash_array(arr1), hash_array(arr2))
    # Assert
    assert hashes[0] != hashes[1]


def test_hash_array_returns_identical_hash_for_array_copy():
    # Arrange
    arr1 = np.array([1, 2, 3, 4, 5])
    arr2 = arr1.copy()
    # Act
    hashes = (hash_array(arr1), hash_array(arr2))
    # Assert
    assert hashes[0] == hashes[1]


# ----- dtype variations ------------------------------------------------------

@pytest.mark.parametrize(
    "arr",
    [
        np.array([1, 2, 3], dtype=np.int32),
        np.array([1.0, 2.0, 3.0], dtype=np.float64),
        np.array([1 + 2j, 3 + 4j], dtype=np.complex128),
        np.array([True, False, True]),
    ],
    ids=["int32", "float64", "complex128", "bool"],
)
def test_hash_array_returns_sixteen_char_digest_for_various_dtypes(arr):
    # Arrange
    array_in = arr
    # Act
    result = hash_array(array_in)
    # Assert
    assert len(result) == 16


# ----- shape variations ------------------------------------------------------

@pytest.mark.parametrize(
    "arr",
    [
        np.array([1, 2, 3, 4, 5]),
        np.array([[1, 2], [3, 4], [5, 6]]),
        np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]),
        np.array([42]),
        np.array([]),
    ],
    ids=["1d", "2d", "3d", "single-element", "empty"],
)
def test_hash_array_returns_sixteen_char_digest_for_various_shapes(arr):
    # Arrange
    array_in = arr
    # Act
    result = hash_array(array_in)
    # Assert
    assert len(result) == 16


# ----- sensitivity -----------------------------------------------------------

def test_hash_array_treats_element_order_as_significant():
    # Arrange
    arr1 = np.array([1, 2, 3])
    arr2 = np.array([3, 2, 1])
    # Act
    hashes = (hash_array(arr1), hash_array(arr2))
    # Assert
    assert hashes[0] != hashes[1]


def test_hash_array_version_one_ignores_shape_when_underlying_bytes_match():
    # Arrange
    arr1 = np.array([1, 2, 3, 4])
    arr2 = np.array([[1, 2], [3, 4]])
    # Act
    hashes = (hash_array(arr1), hash_array(arr2))
    # Assert
    assert hashes[0] == hashes[1]


def test_hash_array_treats_dtype_as_significant_for_byte_layout():
    # Arrange
    arr1 = np.array([1, 2, 3], dtype=np.int32)
    arr2 = np.array([1, 2, 3], dtype=np.int64)
    # Act
    hashes = (hash_array(arr1), hash_array(arr2))
    # Assert
    assert hashes[0] != hashes[1]


def test_hash_array_detects_sub_epsilon_value_changes():
    # Arrange
    arr1 = np.array([1.0, 2.0, 3.0])
    arr2 = np.array([1.0, 2.0, 3.0000001])
    # Act
    hashes = (hash_array(arr1), hash_array(arr2))
    # Assert
    assert hashes[0] != hashes[1]


# ----- reproducibility integration ------------------------------------------

def test_hash_array_matches_for_reproduced_random_data_with_same_seed():
    # Arrange
    from scitex_repro import RandomStateManager
    mgr1 = RandomStateManager(seed=42, verbose=False)
    data1 = mgr1("data").random(100)
    mgr2 = RandomStateManager(seed=42, verbose=False)
    data2 = mgr2("data").random(100)
    # Act
    hashes = (hash_array(data1), hash_array(data2))
    # Assert
    assert hashes[0] == hashes[1]


def test_hash_array_differs_for_random_data_with_different_seeds():
    # Arrange
    from scitex_repro import RandomStateManager
    mgr1 = RandomStateManager(seed=42, verbose=False)
    data1 = mgr1("data").random(100)
    mgr2 = RandomStateManager(seed=123, verbose=False)
    data2 = mgr2("data").random(100)
    # Act
    hashes = (hash_array(data1), hash_array(data2))
    # Assert
    assert hashes[0] != hashes[1]


# ----- edge cases ------------------------------------------------------------

def test_hash_array_returns_sixteen_char_digest_for_large_random_array():
    # Arrange
    arr = np.random.rand(10000)
    # Act
    result = hash_array(arr)
    # Assert
    assert len(result) == 16


def test_hash_array_returns_sixteen_char_digest_for_array_containing_nan():
    # Arrange
    arr = np.array([1.0, np.nan, 3.0])
    # Act
    result = hash_array(arr)
    # Assert
    assert len(result) == 16


def test_hash_array_returns_sixteen_char_digest_for_array_containing_inf():
    # Arrange
    arr = np.array([1.0, np.inf, -np.inf])
    # Act
    result = hash_array(arr)
    # Assert
    assert len(result) == 16


def test_hash_array_returns_identical_digest_for_two_equal_nan_arrays():
    # Arrange
    arr1 = np.array([1.0, np.nan, 3.0])
    arr2 = np.array([1.0, np.nan, 3.0])
    # Act
    hashes = (hash_array(arr1), hash_array(arr2))
    # Assert
    assert hashes[0] == hashes[1]


# ----- integration workflows ------------------------------------------------

def test_hash_array_workflow_preserves_hash_when_data_is_unchanged():
    # Arrange
    data = np.array([1, 2, 3, 4, 5])
    original_hash = hash_array(data)
    _ = data * 2  # processing does not mutate data
    # Act
    new_hash = hash_array(data)
    # Assert
    assert new_hash == original_hash


def test_hash_array_workflow_changes_hash_after_data_transformation():
    # Arrange
    data = np.array([1, 2, 3, 4, 5])
    original_hash = hash_array(data)
    processed = data * 2
    # Act
    processed_hash = hash_array(processed)
    # Assert
    assert processed_hash != original_hash


def test_hash_array_experiment_workflow_matches_under_same_seed():
    # Arrange
    from scitex_repro import RandomStateManager, gen_id
    _ = gen_id(N=6)
    mgr = RandomStateManager(seed=42, verbose=False)
    results = mgr("experiment").random(100)
    results_hash = hash_array(results)
    mgr2 = RandomStateManager(seed=42, verbose=False)
    verified = mgr2("experiment").random(100)
    # Act
    verified_hash = hash_array(verified)
    # Assert
    assert results_hash == verified_hash


# ----- version 1: stored values must stay comparable -------------------------

def test_hash_array_default_value_is_unchanged_since_first_release():
    # Arrange
    arr = np.arange(6, dtype="<i8").reshape(2, 3)
    # Act
    result = hash_array(arr)
    # Assert
    assert result == "f190072c5052f4f4"


def test_hash_array_version_one_equals_the_default():
    # Arrange
    arr = np.arange(6, dtype="<i8")
    # Act
    result = hash_array(arr, version=1)
    # Assert
    assert result == hash_array(arr)


def test_hash_array_version_one_still_takes_other_objects_with_tobytes():
    # Arrange
    arr = np.arange(3)
    # Act
    result = hash_array(memoryview(arr))
    # Assert
    assert result == hash_array(arr)


def test_hash_array_version_one_warns_for_object_arrays():
    # Arrange
    arr = np.array(["a", None], dtype=object)
    # Act
    call = pytest.warns(UserWarning, match="memory addresses")
    # Assert
    with call:
        hash_array(arr)


def test_hash_array_rejects_an_unknown_version():
    # Arrange
    arr = np.arange(3)
    # Act
    call = pytest.raises(ValueError, match="version")
    # Assert
    with call:
        hash_array(arr, version=3)


# ----- version 2: dtype and shape count --------------------------------------

def test_hash_array_version_two_value_is_pinned():
    # Arrange
    arr = np.arange(6, dtype="<i8").reshape(2, 3)
    # Act
    result = hash_array(arr, version=2)
    # Assert
    assert result == "v2-86f9bcdd56de0687"


ALIGNED = np.dtype([("a", "i1"), ("b", "<i8")], align=True)


def _aligned_records(fill):
    """Two equal records whose padding bytes hold ``fill``."""
    raw = np.full(2 * ALIGNED.itemsize, fill, dtype=np.uint8).view(ALIGNED)
    raw["a"] = [1, 2]
    raw["b"] = [3, 4]
    return raw


def _long_doubles(fill):
    """Two equal long doubles whose padding bytes hold ``fill``."""
    size = np.dtype(np.longdouble).itemsize
    raw = np.full(2 * size, fill, dtype=np.uint8).view(np.longdouble)
    raw[:] = [1, 2]
    return raw


@pytest.mark.parametrize(
    "left, right",
    [
        (np.arange(6).reshape(2, 3), np.arange(6).reshape(3, 2)),
        (np.arange(6), np.arange(6).reshape(1, 6)),
        (np.array(5), np.array([5])),
        (np.zeros((0, 3)), np.zeros((3, 0))),
        (np.zeros(4, dtype="i8"), np.zeros(4, dtype="f8")),
        (np.zeros(2, dtype="M8[s]"), np.zeros(2, dtype="M8[ns]")),
        (np.zeros(2, dtype=[("a", "i4")]), np.zeros(2, dtype=[("b", "i4")])),
        (np.array([1, None], object), np.array(["1", None], object)),
        (np.array([1], object), np.array([1.0], object)),
        (np.array(["ab", "c"], object), np.array(["a", "bc"], object)),
        (np.array([1.0, np.nan]), np.array([1.0, np.inf])),
        (np.arange(200_000), np.arange(200_000)[::-1]),
    ],
    ids=[
        "shape", "ndim", "0-d", "empty-shape", "dtype", "time-unit",
        "field-name", "object-type", "object-number-type", "object-boundary",
        "nan", "order-of-a-big-array",
    ],
)
def test_hash_array_version_two_differs_for_different_arrays(left, right):
    # Arrange
    first = hash_array(left, version=2)
    # Act
    second = hash_array(right, version=2)
    # Assert
    assert first != second


GRID = np.arange(300_000, dtype="<f8").reshape(500, 600)


@pytest.mark.parametrize(
    "left, right",
    [
        (GRID, np.asfortranarray(GRID)),
        (GRID[::2, ::3], GRID[::2, ::3].copy()),
        (GRID[::-1], GRID[::-1].copy()),
        (GRID, GRID.astype(">f8")),
        (np.array(["a", "bc"], "<U2"), np.array(["a", "bc"], ">U2")),
        (np.array([1.0, np.nan]), np.array([1.0, np.nan])),
        (np.array(5), np.array(5)),
        (_aligned_records(0), _aligned_records(255)),
        (_aligned_records(0), _aligned_records(0).astype([("a", "i1"), ("b", ">i8")])),
        (_long_doubles(0), _long_doubles(255)),
        (
            np.array(["x" * 50, 10**30, None, (1.5, [True])], object),
            np.array(["x" * 25 + "x" * 25, 10**30, None, (1.5, [True])], object),
        ),
    ],
    ids=[
        "fortran", "strided", "negative-stride", "byte-order",
        "text-byte-order", "nan", "0-d", "struct-padding",
        "struct-byte-order", "long-double-padding", "object",
    ],
)
def test_hash_array_version_two_matches_for_equal_content(left, right):
    # Arrange
    first = hash_array(left, version=2)
    # Act
    second = hash_array(right, version=2)
    # Assert
    assert first == second


@pytest.mark.parametrize(
    "value",
    [
        np.array([object()], dtype=object),
        np.array({"a": 1}, dtype=object),
        np.ma.masked_array([1, 2], mask=[True, False]),
        [1, 2, 3],
    ],
    ids=["unknown-item", "dict-item", "masked-array", "list"],
)
def test_hash_array_version_two_refuses_what_it_cannot_hash_by_content(value):
    # Arrange
    call = pytest.raises(TypeError, match="version 2")
    # Act
    # Assert
    with call:
        hash_array(value, version=2)


def test_hash_array_version_two_does_not_copy_a_big_array():
    # Arrange
    arr = np.zeros((4000, 1000), order="F")
    tracemalloc.start()
    # Act
    hash_array(arr, version=2)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # Assert
    assert peak < arr.nbytes / 10


if __name__ == "__main__":
    import os
    pytest.main([os.path.abspath(__file__)])
