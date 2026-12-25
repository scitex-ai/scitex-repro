#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Extracted from scitex-python/src/scitex/repro/_hash_array.py
from __future__ import annotations

import hashlib
import struct
import warnings
from typing import Any

import numpy as np

_V2_MARK = "v2-"
_V2_DOMAIN = b"scitex-repro:hash_array:v2"
_V2_PLAIN_KINDS = "biufcmMSUV"
_V2_BUFFER_ITEMS = 1 << 16


def hash_array(array_data: np.ndarray, *, version: int = 1) -> str:
    """Generate hash for array data.

    Creates a deterministic hash for numpy arrays, useful for
    verifying data integrity and reproducibility.

    Use ``version=2`` for new records. Version 1, the default, stays as it
    was so that stored values can still be compared, but it covers the raw
    bytes only: it gives the same value for arrays that differ in shape
    (``(2, 3)`` and ``(3, 2)``) or in dtype (``np.zeros(4, int)`` and
    ``np.zeros(4)``).

    Parameters
    ----------
    array_data : np.ndarray
        Array to hash
    version : {1, 2}, keyword-only
        1: raw bytes in C order, 16 hexadecimal characters.
        2: dtype, shape and content, ``"v2-"`` and 16 hexadecimal
        characters. A stored value that starts with ``"v2-"`` is version 2,
        any other is version 1.

    Returns
    -------
    str
        16-character hash string, with the mark ``"v2-"`` in front for
        version 2

    Raises
    ------
    ValueError
        If ``version`` is unknown.
    TypeError
        For version 2, if the content cannot be hashed: not a numpy array, a
        masked array, or an object array with items other than None, bool,
        int, float, complex, str, bytes, list, tuple and numpy values.

    Notes
    -----
    Version 1 hashes an object array by the memory addresses of its items, so
    its value has no meaning there; a ``UserWarning`` says so.

    Version 2 ignores how the array is stored: memory order, strides, byte
    order and padding bytes. Floats are compared by their bits, so ``0.0`` and
    ``-0.0`` differ, and so do NaNs with different bits. It reads the array in
    small blocks instead of copying it.

    Examples
    --------
    >>> import numpy as np
    >>> data = np.array([1, 2, 3, 4, 5])
    >>> hash1 = hash_array(data)
    >>> hash2 = hash_array(data)
    >>> hash1 == hash2
    True
    >>> a, b = data[:4].reshape(1, 4), data[:4].reshape(2, 2)
    >>> hash_array(a) == hash_array(b)
    True
    >>> hash_array(a, version=2) == hash_array(b, version=2)
    False
    """
    if version == 1:
        if isinstance(array_data, np.ndarray) and array_data.dtype.hasobject:
            warnings.warn(
                "hash_array() version 1 hashes the memory addresses of the "
                "items of an object array, not their content; use version=2",
                UserWarning,
                stacklevel=2,
            )
        return hashlib.sha256(array_data.tobytes()).hexdigest()[:16]
    if version == 2:
        if not isinstance(array_data, (np.ndarray, np.generic)):
            raise TypeError(
                "hash_array() version 2 needs a numpy array, "
                f"not {type(array_data).__name__}"
            )
        hasher = hashlib.sha256(_V2_DOMAIN)
        _add_array(hasher, array_data)
        return _V2_MARK + hasher.hexdigest()[:16]
    raise ValueError(f"unknown hash_array() version: {version!r} (use 1 or 2)")


def _add(hasher: Any, tag: str, data: bytes) -> None:
    """Add bytes with their tag and length, so that no two inputs run together."""
    hasher.update(f"{tag}{len(data)}:".encode())
    hasher.update(data)


def _add_array(hasher: Any, value: Any) -> None:
    """Add dtype, shape and content of a numpy array or scalar."""
    if isinstance(value, np.ma.MaskedArray):
        raise TypeError(
            "hash_array() version 2 does not take a masked array; "
            "hash its data and its mask separately"
        )
    arr = np.asarray(value)
    dtype = arr.dtype

    if dtype.names is not None:
        # Field by field: padding bytes between fields hold random content.
        _add(hasher, "fields", repr((dtype.names, arr.shape)).encode())
        for name in dtype.names:
            _add_array(hasher, arr[name])
        return

    if dtype.kind in "OT":  # objects, and the variable-width strings of numpy 2
        _add(hasher, "items", repr((dtype.kind, arr.shape)).encode())
        for item in arr.astype(object).flat:
            _add_item(hasher, item)
        return

    is_foreign_void = dtype.kind == "V" and not issubclass(dtype.type, np.void)
    if dtype.kind not in _V2_PLAIN_KINDS or is_foreign_void:
        raise TypeError(f"hash_array() version 2 does not know the dtype {dtype}")
    dtype = dtype.newbyteorder("<")
    _add(hasher, "array", repr((dtype.str, arr.shape)).encode())
    _add_plain_data(hasher, arr, dtype)


def _add_plain_data(hasher: Any, arr: np.ndarray, dtype: np.dtype) -> None:
    """Add the elements in C order and little-endian, block by block."""
    if arr.size == 0 or dtype.itemsize == 0:
        return
    is_x87 = (
        dtype.type in (np.longdouble, np.clongdouble)
        and np.finfo(np.longdouble).nmant == 63
    )
    blocks = np.nditer(
        arr,
        flags=["external_loop", "buffered"],
        op_flags=[["readonly", "contig"]],
        op_dtypes=[dtype],
        order="C",
        casting="equiv",
        buffersize=_V2_BUFFER_ITEMS,
    )
    for block in blocks:
        raw = block.view(np.uint8)
        if is_x87:  # 10 bytes of value, the rest is padding with random content
            raw = raw.reshape(-1, np.dtype(np.longdouble).itemsize).copy()
            raw[:, 10:] = 0
        hasher.update(raw)


def _add_item(hasher: Any, item: Any) -> None:
    """Add one item of an object array by type and content."""
    kind = type(item)
    if item is None:
        _add(hasher, "none", b"")
    elif kind is bool:
        _add(hasher, "bool", b"1" if item else b"0")
    elif kind is int:
        _add(hasher, "int", hex(item).encode())
    elif kind is float:
        _add(hasher, "float", struct.pack("<d", item))
    elif kind is complex:
        _add(hasher, "complex", struct.pack("<dd", item.real, item.imag))
    elif kind is str:
        _add(hasher, "str", item.encode("utf-8", "surrogatepass"))
    elif kind is bytes:
        _add(hasher, "bytes", item)
    elif kind in (list, tuple):
        _add(hasher, kind.__name__, str(len(item)).encode())
        for part in item:
            _add_item(hasher, part)
    elif isinstance(item, (np.ndarray, np.generic)):
        _add_array(hasher, item)
    else:
        raise TypeError(
            "hash_array() version 2 cannot hash an item of type "
            f"{kind.__module__}.{kind.__qualname__} by its content"
        )
