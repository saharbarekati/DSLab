"""Member 4: Exhaustive brute-force Linear Scan baseline in 64-bit Hamming space.

Computes exact bitwise XOR + popcount against all N hashes in the corpus.
Serves both as the O(N) latency baseline and as the exact ground-truth oracle
to verify MIH's 100% exact recall guarantee.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.core.interfaces import BaseHammingIndex
from src.core.types import Hash64, HashArray, QueryResult


class LinearScanIndex(BaseHammingIndex):
    """Exact O(N) vectorized linear scan over 64-bit perceptual hashes."""

    def __init__(self, chunk_size: int = 262_144) -> None:
        """Configure chunked vectorized scan size for cache efficiency.

        Args:
            chunk_size: Number of `np.uint64` codes scanned per vectorized block.
        """
        self.chunk_size = chunk_size
        self._hashes: HashArray | None = None
        self._image_ids: NDArray[np.int64] | None = None

    @property
    def name(self) -> str:
        """Return canonical baseline identifier."""
        return "linear_scan"

    @property
    def size(self) -> int:
        """Return number of indexed 64-bit hashes."""
        return 0 if self._hashes is None else int(self._hashes.shape[0])

    def build(
        self,
        hashes: HashArray,
        image_ids: list[int] | None = None,
    ) -> None:
        """Store contiguous `np.uint64` hashes and integer IDs for linear scanning.

        Args:
            hashes: 1-D `np.ndarray` of shape `(N,)` and `dtype=np.uint64`.
            image_ids: Optional list of N integer image IDs.

        Invariants:
            - `self.size == len(hashes)` after build.
        """
        raise NotImplementedError("Assigned to Member 4")

    def query(self, query_hash: Hash64, tau_1: int) -> QueryResult:
        """Scan all N stored hashes via 64-bit XOR + popcount and filter `d_H <= tau_1`.

        Args:
            query_hash: 64-bit query perceptual hash (`np.uint64`).
            tau_1: Inclusive Hamming distance threshold.

        Returns:
            Exact `QueryResult` containing every corpus item with `d_H <= tau_1`.

        Invariants:
            - Exactness: 100% recall and 100% precision relative to Hamming ball `B(h_q, tau_1)`.
        """
        raise NotImplementedError("Assigned to Member 4")

    def query_batch(
        self,
        query_hashes: HashArray,
        tau_1: int,
    ) -> list[QueryResult]:
        """Run exhaustive linear scan for Q query hashes.

        Args:
            query_hashes: 1-D `np.ndarray` of shape `(Q,)` and `dtype=np.uint64`.
            tau_1: Inclusive Hamming distance threshold.

        Returns:
            List of Q `QueryResult` objects aligned with `query_hashes`.
        """
        raise NotImplementedError("Assigned to Member 4")

    def save(self, output_dir: Path) -> None:
        """Serialize stored `uint64` hashes and IDs to `output_dir`.

        Args:
            output_dir: Destination directory for baseline artifacts.
        """
        raise NotImplementedError("Assigned to Member 4")

    @classmethod
    def load(cls, input_dir: Path) -> LinearScanIndex:
        """Load a serialized `LinearScanIndex` from `input_dir`.

        Args:
            input_dir: Directory containing saved linear scan artifacts.

        Returns:
            Loaded `LinearScanIndex` instance.
        """
        raise NotImplementedError("Assigned to Member 4")

    def memory_usage_bytes(self) -> int:
        """Return total byte footprint of stored hash and ID arrays.

        Returns:
            Non-negative integer byte count.
        """
        raise NotImplementedError("Assigned to Member 4")
