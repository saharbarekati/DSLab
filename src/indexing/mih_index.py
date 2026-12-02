"""Member 3: Exact Multi-Index Hashing (MIH) index in 64-bit Hamming space.

Partitions each q = 64-bit hash (`np.uint64`) into m = 4 disjoint contiguous
substrings of width s = 16 bits, stored in 4 sparse direct-address CSR NumPy
tables (2^16 = 65,536 buckets each) to eliminate Python object overhead at
N > 10^6 scale.

Online search probes the tables using the exact Pigeonhole Principle guarantee
(Norouzi et al., TPAMI 2014: r' = floor(tau_1 / m) on the first (tau_1 mod m) + 1
tables and r' - 1 on the remaining tables, guaranteeing 100% exact recall),
deduplicates candidate IDs, and verifies full 64-bit Hamming distance
d_H(h_q, h_i) <= tau_1 via bitwise XOR + popcount.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.core.interfaces import BaseHammingIndex
from src.core.types import Hash64, HashArray, MIHTableCSR, QueryResult

# 8-bit popcount lookup table fallback for NumPy < 2.0 (256 bytes, L1-resident)
_POPCOUNT_LUT8: NDArray[np.uint8] = np.array(
    [bin(i).count("1") for i in range(256)],
    dtype=np.uint8,
)
_HAS_BITWISE_COUNT: bool = hasattr(np, "bitwise_count")


def _popcount_uint64(values: NDArray[np.uint64]) -> NDArray[np.uint8]:
    """Compute exact popcount for a 1-D contiguous array of `np.uint64` values."""
    if values.size == 0:
        return np.empty(0, dtype=np.uint8)
    if _HAS_BITWISE_COUNT:
        return np.bitwise_count(values).astype(np.uint8, copy=False)
    byte_view = np.ascontiguousarray(values, dtype=np.uint64).view(np.uint8).reshape(-1, 8)
    return _POPCOUNT_LUT8[byte_view].sum(axis=1, dtype=np.uint8)


class MIHIndex(BaseHammingIndex):
    """Exact sub-linear Multi-Index Hashing index over 64-bit binary codes."""

    HASHES_FILENAME = "hashes_uint64.npy"
    TABLES_FILENAME = "mih_tables_csr.npz"
    MANIFEST_FILENAME = "index_manifest.json"

    def __init__(self, q: int = 64, m: int = 4, s: int = 16) -> None:
        """Configure MIH partitioning parameters.

        Args:
            q: Total binary code bit-length (default: 64).
            m: Number of disjoint contiguous substrings / hash tables (default: 4).
            s: Substring bit-width per table (default: 16; 2^s = 65,536 buckets).

        Invariants:
            - `q == 64`, `q == m * s`, and `1 <= s <= 16`.
        """
        if q != 64:
            raise ValueError(f"Layer 1 MIH requires q == 64 bits, got q={q}")
        if m <= 0 or s <= 0 or m * s != q:
            raise ValueError(f"Invalid MIH partition: m={m}, s={s} must satisfy m * s == {q}")
        if s > 16:
            raise ValueError(f"Substring width s={s} exceeds 16-bit direct-address uint16 limit")

        self.q = q
        self.m = m
        self.s = s
        self._num_buckets: int = 1 << s
        self._chunk_mask: np.uint64 = np.uint64((1 << s) - 1)

        self._hashes: HashArray | None = None
        self._image_ids: NDArray[np.int64] | None = None
        self._is_dense_ids: bool = True
        self._tables: list[MIHTableCSR] = []
        self._ball_masks_cache: dict[int, NDArray[np.uint16]] = {}

    @property
    def name(self) -> str:
        """Return canonical index identifier."""
        return "mih"

    @property
    def size(self) -> int:
        """Return number of indexed 64-bit hashes currently loaded in RAM."""
        return 0 if self._hashes is None else int(self._hashes.shape[0])

    def _get_ball_masks(self, subradius: int) -> NDArray[np.uint16]:
        """Return cached array of all s-bit XOR flip masks with popcount <= subradius."""
        cached = self._ball_masks_cache.get(subradius)
        if cached is not None:
            return cached

        masks: list[int] = [0]
        for weight in range(1, subradius + 1):
            for bit_positions in itertools.combinations(range(self.s), weight):
                mask = 0
                for pos in bit_positions:
                    mask |= 1 << pos
                masks.append(mask)

        arr = np.asarray(masks, dtype=np.uint16)
        self._ball_masks_cache[subradius] = arr
        return arr

    def extract_substrings(self, hashes: HashArray) -> NDArray[np.uint16]:
        """Partition each 64-bit hash into m = 4 disjoint s = 16-bit substrings.

        Args:
            hashes: 1-D `np.ndarray` of shape `(N,)` and `dtype=np.uint64`.

        Returns:
            2-D `np.ndarray` of shape `(m, N)` and `dtype=np.uint16`, where row
            `j` holds the `j`-th s-bit chunk `(hashes >> (j * s)) & ((1 << s) - 1)`.

        Invariants:
            - Output shape is `(self.m, len(hashes))` with `dtype=np.uint16`.
            - Recombining all `m` chunks recovers `hashes` losslessly.
        """
        if not isinstance(hashes, np.ndarray) or hashes.ndim != 1 or hashes.dtype != np.uint64:
            raise ValueError(
                f"Expected 1-D np.ndarray with dtype=np.uint64, got "
                f"type={type(hashes).__name__}, ndim={getattr(hashes, 'ndim', None)}, "
                f"dtype={getattr(hashes, 'dtype', None)}"
            )

        n = int(hashes.shape[0])
        out = np.empty((self.m, n), dtype=np.uint16)
        if n == 0:
            return out

        for j in range(self.m):
            shift = np.uint64(j * self.s)
            out[j] = ((hashes >> shift) & self._chunk_mask).astype(np.uint16)
        return out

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
        if not isinstance(tau_1, (int, np.integer)) or tau_1 < 0 or tau_1 > self.q:
            raise ValueError(f"tau_1 must be an integer in [0, {self.q}], got {tau_1!r}")
        return int(tau_1) // self.m

    def generate_ball_keys(self, substring_key: int, subradius: int) -> NDArray[np.uint16]:
        """Enumerate all s-bit bucket keys within Hamming distance <= `subradius` of `substring_key`.

        Args:
            substring_key: s-bit integer key in `[0, 2^s - 1]`.
            subradius: Maximum number of flipped bits `r'` in `[0, s]`.

        Returns:
            1-D `np.ndarray` of unique `np.uint16` bucket indices to probe.

        Invariants:
            - Number of returned keys equals `sum_{k=0}^{r'} C(s, k)`.
            - Every returned key `b` satisfies `popcount(b ^ substring_key) <= subradius`.
        """
        key_int = int(substring_key)
        if key_int < 0 or key_int >= self._num_buckets:
            raise ValueError(
                f"substring_key must be in [0, {self._num_buckets - 1}], got {substring_key!r}"
            )
        if subradius < 0 or subradius > self.s:
            raise ValueError(f"subradius must be in [0, {self.s}], got {subradius!r}")

        masks = self._get_ball_masks(int(subradius))
        return np.bitwise_xor(masks, np.uint16(key_int))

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
            `d_H(h_q, h_i) <= tau_1`, ordered by ascending `(distance, candidate_id)`.

        Invariants:
            - Exactness: zero false negatives relative to exhaustive linear scan.
            - `len(candidate_ids) == len(distances)` and all `0 <= d <= tau_1`.
        """
        if self._hashes is None:
            raise RuntimeError("MIHIndex is not built or loaded; call build() or load() first.")
        if tau_1 < 0 or tau_1 > self.q:
            raise ValueError(f"tau_1 must be in [0, {self.q}], got {tau_1!r}")

        if candidate_indices.size == 0:
            return [], []

        q_val = np.uint64(query_hash)
        xor_vals = np.bitwise_xor(self._hashes[candidate_indices], q_val)
        dists = _popcount_uint64(xor_vals)

        hit_mask = dists <= tau_1
        if not np.any(hit_mask):
            return [], []

        hit_rows = candidate_indices[hit_mask]
        hit_dists = dists[hit_mask]

        if self._is_dense_ids or self._image_ids is None:
            hit_ids = hit_rows.astype(np.int64, copy=False)
        else:
            hit_ids = self._image_ids[hit_rows]

        # Deterministic ordering: ascending Hamming distance, then ascending image_id
        order = np.lexsort((hit_ids, hit_dists))
        return hit_ids[order].tolist(), hit_dists[order].astype(np.int64).tolist()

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
        if not isinstance(hashes, np.ndarray) or hashes.ndim != 1 or hashes.dtype != np.uint64:
            raise ValueError(
                f"hashes must be a 1-D np.ndarray with dtype=np.uint64, got "
                f"ndim={getattr(hashes, 'ndim', None)}, dtype={getattr(hashes, 'dtype', None)}"
            )

        n = int(hashes.shape[0])
        if n > np.iinfo(np.uint32).max:
            raise ValueError(f"Corpus size N={n} exceeds uint32 CSR entry capacity.")

        if image_ids is not None:
            if len(image_ids) != n:
                raise ValueError(
                    f"Length mismatch: len(image_ids)={len(image_ids)} != len(hashes)={n}"
                )
            ext_ids = np.asarray(image_ids, dtype=np.int64)
            is_dense = bool(n == 0 or np.array_equal(ext_ids, np.arange(n, dtype=np.int64)))
        else:
            ext_ids = None
            is_dense = True

        self._hashes = np.ascontiguousarray(hashes, dtype=np.uint64)
        self._is_dense_ids = is_dense
        self._image_ids = None if is_dense else np.ascontiguousarray(ext_ids, dtype=np.int64)

        substrings = self.extract_substrings(self._hashes)
        tables: list[MIHTableCSR] = []

        for j in range(self.m):
            keys = substrings[j]
            counts = np.bincount(keys, minlength=self._num_buckets)
            offsets = np.empty(self._num_buckets + 1, dtype=np.int64)
            offsets[0] = 0
            np.cumsum(counts, out=offsets[1:])

            # Stable argsort on uint16 uses NumPy's C radix/timsort and keeps row indices sorted per bucket
            entries = np.argsort(keys, kind="stable").astype(np.uint32)
            tables.append(
                MIHTableCSR(
                    table_idx=j,
                    bit_offset=j * self.s,
                    bit_width=self.s,
                    offsets=offsets,
                    image_ids=entries,
                )
            )

        self._tables = tables

    def query(self, query_hash: Hash64, tau_1: int) -> QueryResult:
        """Execute exact sub-linear MIH Hamming radius search for a single query hash.

        Splits `query_hash` into m = 4 chunks, probes each table within the exact
        Pigeonhole radius (`r' = floor(tau_1 / m)` on the first `(tau_1 mod m) + 1`
        tables and `r' - 1` on the remaining tables), deduplicates candidate row
        indices, and applies exact 64-bit XOR + popcount verification.

        Args:
            query_hash: 64-bit query perceptual hash `h_q` (`np.uint64`).
            tau_1: Inclusive Hamming distance threshold (0 <= tau_1 <= 64).

        Returns:
            `QueryResult` with colliding candidate set `C_1`, exact distances,
            and probe/latency telemetry.

        Invariants:
            - 100% exact recall compared to brute-force linear scan at radius `tau_1`.
        """
        if self._hashes is None or len(self._tables) != self.m:
            raise RuntimeError("MIHIndex is not built or loaded; call build() or load() first.")

        q_hash = np.uint64(query_hash)
        r_prime = self.compute_subradius(tau_1)

        t0 = time.perf_counter()

        n = self.size
        if n == 0:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return QueryResult(
                query_hash=q_hash,
                tau_1=int(tau_1),
                candidate_ids=[],
                distances=[],
                num_buckets_probed=0,
                num_candidates_verified=0,
                latency_ms=elapsed_ms,
            )

        # Short-circuit degenerate full-space radius (all N items trivially match)
        if tau_1 >= self.q:
            all_rows = np.arange(n, dtype=np.uint32)
            cand_ids, dists = self.verify_candidates(q_hash, all_rows, int(tau_1))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return QueryResult(
                query_hash=q_hash,
                tau_1=int(tau_1),
                candidate_ids=cand_ids,
                distances=dists,
                num_buckets_probed=self._num_buckets,
                num_candidates_verified=n,
                latency_ms=elapsed_ms,
            )

        # Exact Pigeonhole asymmetric schedule (Norouzi et al., TPAMI 2014):
        # First (a + 1) tables probe within r' = floor(tau_1 / m);
        # Remaining (m - a - 1) tables probe within r' - 1 (skipped if r' == 0).
        remainder = int(tau_1) % self.m
        q_int = int(q_hash)
        chunk_mask_int = (1 << self.s) - 1

        candidate_chunks: list[NDArray[np.uint32]] = []
        total_buckets_probed = 0

        for j in range(self.m):
            table_radius = r_prime if j <= remainder else (r_prime - 1)
            if table_radius < 0:
                continue

            q_chunk = (q_int >> (j * self.s)) & chunk_mask_int
            bucket_keys = self.generate_ball_keys(q_chunk, table_radius)
            total_buckets_probed += int(bucket_keys.size)

            table = self._tables[j]
            offsets = table.offsets
            entries = table.image_ids

            starts = offsets[bucket_keys]
            ends = offsets[bucket_keys.astype(np.intp) + 1]
            non_empty = np.flatnonzero(ends > starts)

            for idx in non_empty:
                candidate_chunks.append(entries[starts[idx] : ends[idx]])

        if not candidate_chunks:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return QueryResult(
                query_hash=q_hash,
                tau_1=int(tau_1),
                candidate_ids=[],
                distances=[],
                num_buckets_probed=total_buckets_probed,
                num_candidates_verified=0,
                latency_ms=elapsed_ms,
            )

        if len(candidate_chunks) == 1:
            unique_candidates = candidate_chunks[0]
        else:
            unique_candidates = np.unique(np.concatenate(candidate_chunks))

        cand_ids, dists = self.verify_candidates(q_hash, unique_candidates, int(tau_1))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return QueryResult(
            query_hash=q_hash,
            tau_1=int(tau_1),
            candidate_ids=cand_ids,
            distances=dists,
            num_buckets_probed=total_buckets_probed,
            num_candidates_verified=int(unique_candidates.size),
            latency_ms=elapsed_ms,
        )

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
        if (
            not isinstance(query_hashes, np.ndarray)
            or query_hashes.ndim != 1
            or query_hashes.dtype != np.uint64
        ):
            raise ValueError(
                f"query_hashes must be a 1-D np.ndarray with dtype=np.uint64, got "
                f"ndim={getattr(query_hashes, 'ndim', None)}, "
                f"dtype={getattr(query_hashes, 'dtype', None)}"
            )
        return [self.query(np.uint64(h), tau_1) for h in query_hashes]

    def save(self, output_dir: Path) -> None:
        """Serialize raw `uint64` hashes, image IDs, and all 4 CSR MIH tables to disk.

        Args:
            output_dir: Artifact directory (e.g., `artifacts/`).

        Invariants:
            - Writes raw `uint64` hash array, CSR table arrays, and index manifest.
        """
        if self._hashes is None or len(self._tables) != self.m:
            raise RuntimeError("Cannot save an unbuilt MIHIndex; call build() first.")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        hashes_path = out_dir / self.HASHES_FILENAME
        tables_path = out_dir / self.TABLES_FILENAME
        manifest_path = out_dir / self.MANIFEST_FILENAME

        np.save(hashes_path, self._hashes)

        npz_payload: dict[str, NDArray] = {}
        if not self._is_dense_ids and self._image_ids is not None:
            npz_payload["external_image_ids"] = self._image_ids

        for table in self._tables:
            j = table.table_idx
            npz_payload[f"t{j}_offsets"] = table.offsets
            npz_payload[f"t{j}_entries"] = table.image_ids

        # Use uncompressed savez for fastest startup load into RAM during Online Phase
        np.savez(tables_path, **npz_payload)

        manifest = {
            "index_name": self.name,
            "q": self.q,
            "m": self.m,
            "s": self.s,
            "corpus_size": self.size,
            "is_dense_ids": self._is_dense_ids,
            "storage_format": "csr",
            "hashes_file": self.HASHES_FILENAME,
            "mih_tables_file": self.TABLES_FILENAME,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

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
        in_dir = Path(input_dir)
        manifest_path = in_dir / cls.MANIFEST_FILENAME
        if not manifest_path.exists():
            raise FileNotFoundError(f"MIH manifest not found at {manifest_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        q = int(manifest["q"])
        m = int(manifest["m"])
        s = int(manifest["s"])
        expected_n = int(manifest["corpus_size"])
        is_dense = bool(manifest.get("is_dense_ids", True))

        hashes_path = in_dir / manifest.get("hashes_file", cls.HASHES_FILENAME)
        tables_path = in_dir / manifest.get("mih_tables_file", cls.TABLES_FILENAME)

        hashes = np.ascontiguousarray(np.load(hashes_path), dtype=np.uint64)
        if hashes.ndim != 1 or hashes.shape[0] != expected_n:
            raise ValueError(
                f"Corrupted hashes array at {hashes_path}: shape={hashes.shape}, expected=({expected_n},)"
            )

        index = cls(q=q, m=m, s=s)
        index._hashes = hashes
        index._is_dense_ids = is_dense

        tables: list[MIHTableCSR] = []
        with np.load(tables_path) as data:
            if not is_dense:
                if "external_image_ids" not in data:
                    raise ValueError(f"Missing external_image_ids in {tables_path}")
                ext_ids = np.ascontiguousarray(data["external_image_ids"], dtype=np.int64)
                if ext_ids.shape != (expected_n,):
                    raise ValueError(
                        f"external_image_ids shape {ext_ids.shape} != ({expected_n},)"
                    )
                index._image_ids = ext_ids
            else:
                index._image_ids = None

            expected_offsets_len = (1 << s) + 1
            for j in range(m):
                offsets = np.ascontiguousarray(data[f"t{j}_offsets"], dtype=np.int64)
                entries = np.ascontiguousarray(data[f"t{j}_entries"], dtype=np.uint32)
                if offsets.shape != (expected_offsets_len,):
                    raise ValueError(
                        f"Table {j} offsets shape {offsets.shape} != ({expected_offsets_len},)"
                    )
                if entries.shape != (expected_n,):
                    raise ValueError(
                        f"Table {j} entries shape {entries.shape} != ({expected_n},)"
                    )
                tables.append(
                    MIHTableCSR(
                        table_idx=j,
                        bit_offset=j * s,
                        bit_width=s,
                        offsets=offsets,
                        image_ids=entries,
                    )
                )

        index._tables = tables
        return index

    def memory_usage_bytes(self) -> int:
        """Calculate total RAM usage of stored `uint64` hashes, IDs, and CSR tables.

        Returns:
            Total NumPy `.nbytes` across hash array, ID array, and all 4 CSR tables.

        Invariants:
            - Return value is a non-negative integer in bytes.
        """
        total = 0
        if self._hashes is not None:
            total += int(self._hashes.nbytes)
        if self._image_ids is not None:
            total += int(self._image_ids.nbytes)
        for table in self._tables:
            total += int(table.offsets.nbytes) + int(table.image_ids.nbytes)
        return total
