"""Member 4: Approximate Hamming Locality-Sensitive Hashing (LSH) baseline.

Uses L bit-sampling hash tables (each sampling k bit positions from the 64-bit
hash) to retrieve approximate Hamming-space candidates, followed by exact 64-bit
XOR + popcount distance filtering at threshold tau_1.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.baselines._hamming import (
    hamming_distances,
    read_manifest,
    validate_build_inputs,
    validate_query_batch,
    validate_tau_1,
    write_manifest,
)
from src.core.interfaces import BaseHammingIndex
from src.core.types import Hash64, HashArray, QueryResult


def _project_bits(hashes: NDArray[np.uint64], positions: NDArray[np.int64]) -> NDArray[np.uint64]:
    """Gather bits at `positions` from every hash into a compact `k`-bit key."""
    keys = np.zeros(hashes.shape, dtype=np.uint64)
    for j, pos in enumerate(positions.tolist()):
        bit = (hashes >> np.uint64(pos)) & np.uint64(1)
        keys |= bit << np.uint64(j)
    return keys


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
        if num_tables <= 0:
            raise ValueError("num_tables must be positive")
        if not 1 <= bits_per_table <= 64:
            raise ValueError("bits_per_table must be in [1, 64]")
        self.num_tables = num_tables
        self.bits_per_table = bits_per_table
        self.seed = seed
        self._hashes: HashArray | None = None
        self._image_ids: NDArray[np.int64] | None = None
        # Sampled bit positions, shape (L, k).
        self._positions: NDArray[np.int64] | None = None
        # Per table: bucket keys sorted ascending, and the corpus row each sorted key came from.
        self._sorted_keys: list[NDArray[np.uint64]] = []
        self._row_order: list[NDArray[np.int64]] = []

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
        hashes, ids = validate_build_inputs(hashes, image_ids)
        rng = np.random.default_rng(self.seed)
        positions = np.stack(
            [
                np.sort(rng.choice(64, size=self.bits_per_table, replace=False))
                for _ in range(self.num_tables)
            ]
        ).astype(np.int64)

        sorted_keys: list[NDArray[np.uint64]] = []
        row_order: list[NDArray[np.int64]] = []
        for table_pos in positions:
            keys = _project_bits(hashes, table_pos)
            order = np.argsort(keys, kind="stable").astype(np.int64)
            sorted_keys.append(np.ascontiguousarray(keys[order]))
            row_order.append(order)

        self._hashes, self._image_ids = hashes, ids
        self._positions = positions
        self._sorted_keys = sorted_keys
        self._row_order = row_order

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
        if self._hashes is None or self._image_ids is None or self._positions is None:
            raise RuntimeError("HammingLSHIndex is empty: call build() or load() first")
        tau_1 = validate_tau_1(tau_1)
        q = np.uint64(query_hash)

        start = time.perf_counter()
        q_arr = np.array([q], dtype=np.uint64)
        parts: list[NDArray[np.int64]] = []
        for table_pos, keys, order in zip(self._positions, self._sorted_keys, self._row_order):
            key = _project_bits(q_arr, table_pos)[0]
            lo = int(np.searchsorted(keys, key, side="left"))
            hi = int(np.searchsorted(keys, key, side="right"))
            if hi > lo:
                parts.append(order[lo:hi])

        if parts:
            rows = np.unique(np.concatenate(parts))
            dists = hamming_distances(q, self._hashes[rows])
            keep = dists <= tau_1
            kept_rows, kept_dists = rows[keep], dists[keep]
            ids = self._image_ids[kept_rows]
            order_out = np.lexsort((ids, kept_dists))
            cand_ids = ids[order_out].tolist()
            cand_dists = kept_dists[order_out].tolist()
            verified = int(rows.shape[0])
        else:
            cand_ids, cand_dists, verified = [], [], 0
        latency_ms = (time.perf_counter() - start) * 1000.0

        return QueryResult(
            query_hash=q,
            tau_1=tau_1,
            candidate_ids=cand_ids,
            distances=cand_dists,
            num_buckets_probed=self.num_tables,
            num_candidates_verified=verified,
            latency_ms=latency_ms,
        )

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
        validate_query_batch(query_hashes)
        return [self.query(np.uint64(h), tau_1) for h in query_hashes]

    def save(self, output_dir: Path) -> None:
        """Serialize LSH bit masks, tables, and raw `uint64` hashes to `output_dir`.

        Args:
            output_dir: Destination directory for baseline artifacts.
        """
        if self._hashes is None or self._image_ids is None or self._positions is None:
            raise RuntimeError("HammingLSHIndex is empty: nothing to save")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "hashes_uint64.npy", self._hashes)
        np.save(output_dir / "image_ids.npy", self._image_ids)
        tables: dict[str, NDArray] = {"positions": self._positions}
        for t, (keys, order) in enumerate(zip(self._sorted_keys, self._row_order)):
            tables[f"sorted_keys_{t}"] = keys
            tables[f"row_order_{t}"] = order
        np.savez(output_dir / "lsh_tables.npz", **tables)
        write_manifest(
            output_dir / "hamming_lsh_manifest.json",
            {
                "name": self.name,
                "size": self.size,
                "num_tables": self.num_tables,
                "bits_per_table": self.bits_per_table,
                "seed": self.seed,
            },
        )

    @classmethod
    def load(cls, input_dir: Path) -> HammingLSHIndex:
        """Load a serialized `HammingLSHIndex` from `input_dir`.

        Args:
            input_dir: Directory containing saved LSH artifacts.

        Returns:
            Loaded `HammingLSHIndex` instance.
        """
        input_dir = Path(input_dir)
        manifest = read_manifest(input_dir / "hamming_lsh_manifest.json")
        inst = cls(
            num_tables=int(manifest["num_tables"]),
            bits_per_table=int(manifest["bits_per_table"]),
            seed=int(manifest["seed"]),
        )
        inst._hashes = np.load(input_dir / "hashes_uint64.npy")
        inst._image_ids = np.load(input_dir / "image_ids.npy")
        with np.load(input_dir / "lsh_tables.npz") as tables:
            inst._positions = tables["positions"]
            inst._sorted_keys = [tables[f"sorted_keys_{t}"] for t in range(inst.num_tables)]
            inst._row_order = [tables[f"row_order_{t}"] for t in range(inst.num_tables)]
        return inst

    def memory_usage_bytes(self) -> int:
        """Return total RAM footprint of LSH tables, masks, and stored hashes in bytes.

        Returns:
            Non-negative integer byte count.
        """
        if self._hashes is None or self._image_ids is None or self._positions is None:
            return 0
        total = self._hashes.nbytes + self._image_ids.nbytes + self._positions.nbytes
        total += sum(a.nbytes for a in self._sorted_keys)
        total += sum(a.nbytes for a in self._row_order)
        return int(total)
