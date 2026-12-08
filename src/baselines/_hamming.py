"""Shared 64-bit Hamming helpers for Member 4 baseline indices.

Kept private to `src/baselines/` so the frozen `src/core/` contracts stay untouched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.core.types import HashArray

# 256-entry popcount lookup table used when `np.bitwise_count` (NumPy >= 2.0) is absent.
_POPCOUNT_TABLE: NDArray[np.uint8] = np.array(
    [bin(i).count("1") for i in range(256)],
    dtype=np.uint8,
)


def popcount64(values: NDArray[np.uint64]) -> NDArray[np.int64]:
    """Count set bits of every element of a `np.uint64` array.

    Args:
        values: `np.ndarray` of `dtype=np.uint64` (any shape).

    Returns:
        `np.int64` array of the same shape holding the per-element popcount.
    """
    values = np.ascontiguousarray(values, dtype=np.uint64)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values).astype(np.int64, copy=False)
    as_bytes = values.view(np.uint8).reshape(values.shape + (8,))
    return _POPCOUNT_TABLE[as_bytes].sum(axis=-1, dtype=np.int64)


def hamming_distances(query_hash: np.uint64, hashes: HashArray) -> NDArray[np.int64]:
    """Exact 64-bit Hamming distances from one query hash to many hashes (XOR + popcount)."""
    return popcount64(np.bitwise_xor(hashes, np.uint64(query_hash)))


def validate_build_inputs(
    hashes: HashArray,
    image_ids: list[int] | None,
) -> tuple[HashArray, NDArray[np.int64]]:
    """Validate `BaseHammingIndex.build` arguments and return contiguous arrays.

    Raises:
        ValueError: If `hashes` is not a 1-D `np.uint64` array or ID length mismatches.
    """
    if not isinstance(hashes, np.ndarray) or hashes.ndim != 1 or hashes.dtype != np.uint64:
        raise ValueError("hashes must be a 1-D np.ndarray with dtype=np.uint64")
    hashes = np.ascontiguousarray(hashes, dtype=np.uint64)
    if image_ids is None:
        ids = np.arange(hashes.shape[0], dtype=np.int64)
    else:
        if len(image_ids) != hashes.shape[0]:
            raise ValueError("len(image_ids) must equal len(hashes)")
        ids = np.asarray(image_ids, dtype=np.int64)
    return hashes, ids


def validate_tau_1(tau_1: int) -> int:
    """Ensure `0 <= tau_1 <= 64`."""
    if not 0 <= int(tau_1) <= 64:
        raise ValueError(f"tau_1 must be in [0, 64], got {tau_1}")
    return int(tau_1)


def validate_query_batch(query_hashes: HashArray) -> None:
    """Ensure a query batch is a 1-D `np.uint64` array."""
    if (
        not isinstance(query_hashes, np.ndarray)
        or query_hashes.ndim != 1
        or query_hashes.dtype != np.uint64
    ):
        raise ValueError("query_hashes must be a 1-D np.ndarray with dtype=np.uint64")


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    """Write a small JSON manifest."""
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def read_manifest(path: Path) -> dict[str, Any]:
    """Read a JSON manifest written by `write_manifest`."""
    return json.loads(path.read_text(encoding="utf-8"))
