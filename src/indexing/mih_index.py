"""Member 3: Exact Multi-Index Hashing (MIH) index in 64-bit Hamming space.

Partitions each q = 64-bit hash (`np.uint64`) into m = 4 disjoint contiguous
substrings of width s = 16 bits, stored in 4 sparse direct-address CSR NumPy
tables (2^16 = 65,536 buckets each) to eliminate Python object overhead at
N > 10^6 scale.

Online search probes each table within sub-radius r' = floor(tau_1 / m)
(Pigeonhole Principle guarantee of 100% exact recall), deduplicates candidate
IDs, and verifies full 64-bit Hamming distance d_H(h_q, h_i) <= tau_1 via
bitwise XOR + popcount.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.core.interfaces import BaseHammingIndex
from src.core.types import Hash64, HashArray, MIHTableCSR, QueryResult


class MIHIndex(BaseHammingIndex):
    """Exact sub-linear Multi-Index Hashing index over 64-bit binary codes."""

    def __init__(self, q: int = 64, m: int = 4, s: int = 16) -> None:
        """Configure MIH partitioning parameters.

        Args:
            q: Total binary code bit-length (default: 64).
            m: Number of disjoint contiguous substrings / hash tables (default: 4).
            s: Substring bit-width per table (default: 16; 2^s = 65,536 buckets).

        Invariants:
            - `q == m * s` (64 == 4 * 16).
        """
        self.q = q
        self.m = m
        self.s = s
        self._hashes: HashArray | None = None
        self._image_ids: NDArray[np.int64] | None = None
        self._tables: list[MIHTableCSR] = []

    @property
    def name(self) -> str:
        """Return canonical index identifier."""
        return "mih"

    @property
    def size(self) -> int:
        """Return number of indexed 64-bit hashes currently loaded in RAM."""
        return 0 if self._hashes is None else int(self._hashes.shape[0])

    def extract_substrings(self, hashes: HashArray) -> NDArray[np.uint16]:
        """Partition each 64-bit hash into m = 4 disjoint s = 16-bit substrings.

        Args:
            hashes: 1-D `np.ndarray` of shape `(N,)` and `dtype=np.uint64`.

        Returns:
            2-D `np.ndarray` of shape `(m, N)` and `dtype=np.uint16`, where row
            `j` holds the `j`-th 16-bit chunk `(hashes >> (j * 16)) & 0xFFFF`.

        Invariants:
            - Output shape is `(self.m, len(hashes))` with `dtype=np.uint16`.
            - Recombining all `m` chunks recovers `hashes` losslessly.
        """
        raise NotImplementedError("Assigned to Member 3")

    def compute_subradius(self, tau_1: int) -> int:
        """Compute Pigeonhole Principle table probing radius r' = floor(tau_1 / m).

        Args:
            tau_1: Full 64-bit Hamming distance threshold (0 <= tau_1 <= q).

        Returns:
            Non-negative integer sub-radius `r_prime = tau_1 // m`.

        Invariants:
            - Any code `h_i` with `d_H(h_q, h_i) <= tau_1` MUST agree with `h_q`
              within Hamming distance `r'` in at least one of the `m` substrings.
        """
        raise NotImplementedError("Assigned to Member 3")

    def generate_ball_keys(self, substring_key: int, subradius: int) -> NDArray[np.uint16]:
        """Enumerate all s-bit bucket keys within Hamming distance <= `subradius` of `substring_key`.

        Args:
            substring_key: 16-bit integer key in `[0, 2^s - 1]`.
            subradius: Maximum number of flipped bits `r'` in `[0, s]`.

        Returns:
            1-D `np.ndarray` of unique `np.uint16` bucket indices to probe.

        Invariants:
            - Number of returned keys equals `sum_{k=0}^{r'} C(s, k)`.
            - Every returned key `b` satisfies `popcount(b ^ substring_key) <= subradius`.
        """
        raise NotImplementedError("Assigned to Member 3")

    def verify_candidates(
        self,
        query_hash: Hash64,
        candidate_indices: NDArray[np.uint32],
        tau_1: int,
    ) -> tuple[list[int], list[int]]:
        """Filter deduplicated candidate indices via exact 64-bit XOR + popcount.

        Args:
            query_hash: 64-bit query perceptual hash `h_q` (`np.uint64`).
            candidate_indices: 1-D array of unique internal row indices gathered from MIH tables.
            tau_1: Inclusive full 64-bit Hamming distance threshold.

        Returns:
            Tuple `(candidate_ids, distances)` containing only items where
            `d_H(h_q, h_i) <= tau_1`.

        Invariants:
            - Exactness: zero false negatives relative to exhaustive linear scan.
            - `len(candidate_ids) == len(distances)` and all `0 <= d <= tau_1`.
        """
        raise NotImplementedError("Assigned to Member 3")

    def build(
        self,
        hashes: HashArray,
        image_ids: list[int] | None = None,
    ) -> None:
        """Construct the m = 4 flat CSR direct-address hash tables over N hashes.

        Args:
            hashes: 1-D `np.ndarray` of shape `(N,)` and `dtype=np.uint64`.
            image_ids: Optional list of N integer image IDs (defaults to `[0..N-1]`).

        Invariants:
            - `len(self._tables) == self.m`.
            - Each table stores `offsets` of shape `(2**self.s + 1,)` and flat
              `image_ids` of shape `(N,)` using contiguous NumPy arrays (no Python lists).
            - `self.size == len(hashes)`.
        """
        raise NotImplementedError("Assigned to Member 3")

    def query(self, query_hash: Hash64, tau_1: int) -> QueryResult:
        """Execute exact sub-linear MIH Hamming radius search for a single query hash.

        Splits `query_hash` into m = 4 chunks, probes each table within
        `r' = floor(tau_1 / m)`, deduplicates candidate IDs, and applies exact
        64-bit XOR + popcount verification.

        Args:
            query_hash: 64-bit query perceptual hash `h_q` (`np.uint64`).
            tau_1: Inclusive Hamming distance threshold (0 <= tau_1 <= 64).

        Returns:
            `QueryResult` with colliding candidate set `C_1`, exact distances,
            and probe/latency telemetry.

        Invariants:
            - 100% exact recall compared to brute-force linear scan at radius `tau_1`.
        """
        raise NotImplementedError("Assigned to Member 3")

    def query_batch(
        self,
        query_hashes: HashArray,
        tau_1: int,
    ) -> list[QueryResult]:
        """Execute exact MIH Hamming radius search across a batch of Q query hashes.

        Args:
            query_hashes: 1-D `np.ndarray` of shape `(Q,)` and `dtype=np.uint64`.
            tau_1: Inclusive Hamming distance threshold.

        Returns:
            List of Q `QueryResult` instances aligned with `query_hashes`.

        Invariants:
            - `len(results) == len(query_hashes)`.
        """
        raise NotImplementedError("Assigned to Member 3")

    def save(self, output_dir: Path) -> None:
        """Serialize raw `uint64` hashes, image IDs, and all 4 CSR MIH tables to disk.

        Args:
            output_dir: Artifact directory (e.g., `artifacts/`).

        Invariants:
            - Writes raw `uint64` hash array, CSR table arrays, and index manifest.
        """
        raise NotImplementedError("Assigned to Member 3")

    @classmethod
    def load(cls, input_dir: Path) -> MIHIndex:
        """Load serialized `uint64` hashes and all 4 CSR MIH tables into RAM.

        Args:
            input_dir: Artifact directory produced by `save()`.

        Returns:
            Populated `MIHIndex` ready for online queries.

        Invariants:
            - Loaded index is strictly read-ready and matches pre-save query results.
        """
        raise NotImplementedError("Assigned to Member 3")

    def memory_usage_bytes(self) -> int:
        """Calculate total RAM usage of stored `uint64` hashes, IDs, and CSR tables.

        Returns:
            Total NumPy `.nbytes` across hash array, ID array, and all 4 CSR tables.

        Invariants:
            - Return value is a non-negative integer in bytes.
        """
        raise NotImplementedError("Assigned to Member 3")
