"""Member 4: Approximate Hamming Locality-Sensitive Hashing (LSH) baseline.

Uses L bit-sampling hash tables (each sampling k bit positions from the 64-bit
hash) to retrieve approximate Hamming-space candidates, followed by exact 64-bit
XOR + popcount distance filtering at threshold tau_1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.core.interfaces import BaseHammingIndex
from src.core.types import Hash64, HashArray, QueryResult


class HammingLSHIndex(BaseHammingIndex):
    """Bit-sampling Hamming LSH baseline implementing `BaseHammingIndex`."""

    def __init__(
        self,
        num_tables: int = 16,
        bits_per_table: int = 16,
        seed: int = 42,
    ) -> None:
        """Configure Hamming bit-sampling LSH parameters.

        Args:
            num_tables: Number of independent bit-sampling tables L.
            bits_per_table: Number of sampled bit positions k per table (k <= 64).
            seed: Random seed governing sampled bit masks per table.
        """
        self.num_tables = num_tables
        self.bits_per_table = bits_per_table
        self.seed = seed
        self._hashes: HashArray | None = None
        self._image_ids: NDArray[np.int64] | None = None

    @property
    def name(self) -> str:
        """Return canonical baseline identifier."""
        return "hamming_lsh"

    @property
    def size(self) -> int:
        """Return number of indexed 64-bit hashes."""
        return 0 if self._hashes is None else int(self._hashes.shape[0])

    def build(
        self,
        hashes: HashArray,
        image_ids: list[int] | None = None,
    ) -> None:
        """Build L bit-sampling hash tables over N 64-bit perceptual hashes.

        Args:
            hashes: 1-D `np.ndarray` of shape `(N,)` and `dtype=np.uint64`.
            image_ids: Optional list of N integer image IDs.

        Invariants:
            - Bit projections are deterministic given `self.seed`.
            - `self.size == len(hashes)` after build.
        """
        raise NotImplementedError("Assigned to Member 4")

    def query(self, query_hash: Hash64, tau_1: int) -> QueryResult:
        """Probe all L bit-sampling tables, deduplicate candidates, and verify `d_H <= tau_1`.

        Args:
            query_hash: 64-bit query perceptual hash (`np.uint64`).
            tau_1: Inclusive Hamming distance threshold.

        Returns:
            `QueryResult` with colliding candidates `C_1` (approximate recall <= 100%).

        Invariants:
            - All returned candidates satisfy exact `d_H(h_q, h_i) <= tau_1`.
        """
        raise NotImplementedError("Assigned to Member 4")

    def query_batch(
        self,
        query_hashes: HashArray,
        tau_1: int,
    ) -> list[QueryResult]:
        """Run approximate Hamming LSH search for Q query hashes.

        Args:
            query_hashes: 1-D `np.ndarray` of shape `(Q,)` and `dtype=np.uint64`.
            tau_1: Inclusive Hamming distance threshold.

        Returns:
            List of Q `QueryResult` objects aligned with `query_hashes`.
        """
        raise NotImplementedError("Assigned to Member 4")

    def save(self, output_dir: Path) -> None:
        """Serialize LSH bit masks, tables, and raw `uint64` hashes to `output_dir`.

        Args:
            output_dir: Destination directory for baseline artifacts.
        """
        raise NotImplementedError("Assigned to Member 4")

    @classmethod
    def load(cls, input_dir: Path) -> HammingLSHIndex:
        """Load a serialized `HammingLSHIndex` from `input_dir`.

        Args:
            input_dir: Directory containing saved LSH artifacts.

        Returns:
            Loaded `HammingLSHIndex` instance.
        """
        raise NotImplementedError("Assigned to Member 4")

    def memory_usage_bytes(self) -> int:
        """Return total RAM footprint of LSH tables, masks, and stored hashes in bytes.

        Returns:
            Non-negative integer byte count.
        """
        raise NotImplementedError("Assigned to Member 4")
