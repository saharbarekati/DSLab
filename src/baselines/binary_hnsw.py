"""Member 4: Approximate Binary HNSW (Hierarchical Navigable Small World) baseline.

Graph-based approximate nearest-neighbor baseline operating directly on 64-bit
binary hashes under Hamming distance, filtered by threshold tau_1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.core.interfaces import BaseHammingIndex
from src.core.types import Hash64, HashArray, QueryResult


class BinaryHNSWIndex(BaseHammingIndex):
    """Binary-code HNSW graph baseline implementing `BaseHammingIndex`."""

    def __init__(
        self,
        m_neighbors: int = 16,
        ef_construction: int = 200,
        ef_search: int = 100,
        seed: int = 42,
    ) -> None:
        """Configure Binary HNSW graph construction and search parameters.

        Args:
            m_neighbors: Maximum bi-directional links per node per layer (M).
            ef_construction: Dynamic candidate list size during graph construction.
            ef_search: Dynamic candidate list size during online graph traversal.
            seed: Random seed for layer assignment.
        """
        self.m_neighbors = m_neighbors
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.seed = seed
        self._hashes: HashArray | None = None
        self._image_ids: NDArray[np.int64] | None = None

    @property
    def name(self) -> str:
        """Return canonical baseline identifier."""
        return "binary_hnsw"

    @property
    def size(self) -> int:
        """Return number of indexed 64-bit hashes."""
        return 0 if self._hashes is None else int(self._hashes.shape[0])

    def build(
        self,
        hashes: HashArray,
        image_ids: list[int] | None = None,
    ) -> None:
        """Build multi-layer HNSW proximity graph over N 64-bit Hamming codes.

        Args:
            hashes: 1-D `np.ndarray` of shape `(N,)` and `dtype=np.uint64`.
            image_ids: Optional list of N integer image IDs.

        Invariants:
            - Graph edges use exact 64-bit Hamming distance.
            - `self.size == len(hashes)` after build.
        """
        raise NotImplementedError("Assigned to Member 4")

    def query(self, query_hash: Hash64, tau_1: int) -> QueryResult:
        """Traverse Binary HNSW graph and return visited nodes with `d_H <= tau_1`.

        Args:
            query_hash: 64-bit query perceptual hash (`np.uint64`).
            tau_1: Inclusive Hamming distance threshold.

        Returns:
            `QueryResult` with candidate set `C_1` (approximate recall <= 100%).

        Invariants:
            - Every returned candidate satisfies exact `d_H(h_q, h_i) <= tau_1`.
        """
        raise NotImplementedError("Assigned to Member 4")

    def query_batch(
        self,
        query_hashes: HashArray,
        tau_1: int,
    ) -> list[QueryResult]:
        """Run Binary HNSW radius search across Q query hashes.

        Args:
            query_hashes: 1-D `np.ndarray` of shape `(Q,)` and `dtype=np.uint64`.
            tau_1: Inclusive Hamming distance threshold.

        Returns:
            List of Q `QueryResult` objects aligned with `query_hashes`.
        """
        raise NotImplementedError("Assigned to Member 4")

    def save(self, output_dir: Path) -> None:
        """Serialize Binary HNSW adjacency lists and raw `uint64` hashes to `output_dir`.

        Args:
            output_dir: Destination directory for baseline artifacts.
        """
        raise NotImplementedError("Assigned to Member 4")

    @classmethod
    def load(cls, input_dir: Path) -> BinaryHNSWIndex:
        """Load a serialized `BinaryHNSWIndex` from `input_dir`.

        Args:
            input_dir: Directory containing saved Binary HNSW artifacts.

        Returns:
            Loaded `BinaryHNSWIndex` instance.
        """
        raise NotImplementedError("Assigned to Member 4")

    def memory_usage_bytes(self) -> int:
        """Return total RAM footprint of HNSW graph layers and stored hashes in bytes.

        Returns:
            Non-negative integer byte count.
        """
        raise NotImplementedError("Assigned to Member 4")
