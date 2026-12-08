"""Member 4: Exhaustive brute-force Linear Scan baseline in 64-bit Hamming space.

Computes exact bitwise XOR + popcount against all N hashes in the corpus.
Serves both as the O(N) latency baseline and as the exact ground-truth oracle
to verify MIH's 100% exact recall guarantee.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.baselines._hamming import (
    popcount64,
    read_manifest,
    validate_build_inputs,
    validate_query_batch,
    validate_tau_1,
    write_manifest,
)
from src.core.interfaces import BaseHammingIndex
from src.core.types import Hash64, HashArray, QueryResult


class LinearScanIndex(BaseHammingIndex):
    """Exact O(N) vectorized linear scan over 64-bit perceptual hashes."""

    def __init__(self, chunk_size: int = 262_144) -> None:
        """Configure chunked vectorized scan size for cache efficiency.

        Args:
            chunk_size: Number of `np.uint64` codes scanned per vectorized block.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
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
        self._hashes, self._image_ids = validate_build_inputs(hashes, image_ids)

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
        if self._hashes is None or self._image_ids is None:
            raise RuntimeError("LinearScanIndex is empty: call build() or load() first")
        tau_1 = validate_tau_1(tau_1)
        q = np.uint64(query_hash)

        start = time.perf_counter()
        id_parts: list[NDArray[np.int64]] = []
        dist_parts: list[NDArray[np.int64]] = []
        n = self._hashes.shape[0]
        for lo in range(0, n, self.chunk_size):
            hi = min(lo + self.chunk_size, n)
            dists = popcount64(np.bitwise_xor(self._hashes[lo:hi], q))
            keep = np.flatnonzero(dists <= tau_1)
            if keep.size:
                id_parts.append(self._image_ids[lo:hi][keep])
                dist_parts.append(dists[keep])

        if id_parts:
            ids = np.concatenate(id_parts)
            dists_out = np.concatenate(dist_parts)
            order = np.lexsort((ids, dists_out))  # by distance, then image id
            cand_ids = ids[order].tolist()
            cand_dists = dists_out[order].tolist()
        else:
            cand_ids, cand_dists = [], []
        latency_ms = (time.perf_counter() - start) * 1000.0

        return QueryResult(
            query_hash=q,
            tau_1=tau_1,
            candidate_ids=cand_ids,
            distances=cand_dists,
            num_buckets_probed=0,
            num_candidates_verified=int(n),
            latency_ms=latency_ms,
        )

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
        validate_query_batch(query_hashes)
        # Per-query loop (not one fused matrix op) so every result carries honest latency.
        return [self.query(np.uint64(h), tau_1) for h in query_hashes]

    def save(self, output_dir: Path) -> None:
        """Serialize stored `uint64` hashes and IDs to `output_dir`.

        Args:
            output_dir: Destination directory for baseline artifacts.
        """
        if self._hashes is None or self._image_ids is None:
            raise RuntimeError("LinearScanIndex is empty: nothing to save")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "hashes_uint64.npy", self._hashes)
        np.save(output_dir / "image_ids.npy", self._image_ids)
        write_manifest(
            output_dir / "linear_scan_manifest.json",
            {"name": self.name, "size": self.size, "chunk_size": self.chunk_size},
        )

    @classmethod
    def load(cls, input_dir: Path) -> LinearScanIndex:
        """Load a serialized `LinearScanIndex` from `input_dir`.

        Args:
            input_dir: Directory containing saved linear scan artifacts.

        Returns:
            Loaded `LinearScanIndex` instance.
        """
        input_dir = Path(input_dir)
        manifest = read_manifest(input_dir / "linear_scan_manifest.json")
        inst = cls(chunk_size=int(manifest["chunk_size"]))
        hashes = np.load(input_dir / "hashes_uint64.npy")
        ids = np.load(input_dir / "image_ids.npy")
        inst.build(hashes, ids.tolist())
        return inst

    def memory_usage_bytes(self) -> int:
        """Return total byte footprint of stored hash and ID arrays.

        Returns:
            Non-negative integer byte count.
        """
        if self._hashes is None or self._image_ids is None:
            return 0
        return int(self._hashes.nbytes + self._image_ids.nbytes)
