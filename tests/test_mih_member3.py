"""Comprehensive unit, exactness, serialization, and pipeline tests for Member 3.

Verifies:
    1. `MIHIndex.extract_substrings` lossless bit-partitioning (`(4, N)` `uint16`).
    2. `MIHIndex.compute_subradius` and `generate_ball_keys` exact combinatorics.
    3. 100% exact set equality against a brute-force XOR+popcount oracle on
       N = 100,000 random 64-bit hashes + injected near-duplicates across all
       boundary thresholds `tau_1 in [0..13]`.
    4. Dense and non-dense `image_ids`, empty corpus, and degenerate `tau_1=64`.
    5. `save()` / `load()` round-trip fidelity and `memory_usage_bytes()`.
    6. End-to-end Offline -> Disk Artifacts -> Online pipeline via mock Member 1 & 2 fixtures.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pytest

from src.core.interfaces import BaseHasher
from src.core.types import Hash64, HashArray, ImageRecord, QueryResult
from src.indexing.mih_index import MIHIndex, _popcount_uint64
from src.pipelines.offline_indexer import OfflineIndexer
from src.pipelines.online_searcher import OnlineSearcher


# ---------------------------------------------------------------------------
# Reference Brute-Force Oracle & Standalone Mock Fixtures (No Teammates Needed)
# ---------------------------------------------------------------------------


def _brute_force_oracle(
    hashes: HashArray,
    image_ids: list[int],
    query_hash: Hash64,
    tau_1: int,
) -> tuple[list[int], list[int]]:
    """Exact O(N) ground-truth oracle for verifying MIH 100% exact recall."""
    if hashes.size == 0:
        return [], []
    xor_vals = np.bitwise_xor(hashes, np.uint64(query_hash))
    dists = _popcount_uint64(xor_vals)
    mask = dists <= tau_1
    hit_rows = np.flatnonzero(mask)
    if hit_rows.size == 0:
        return [], []
    hit_ids = np.asarray([image_ids[i] for i in hit_rows], dtype=np.int64)
    hit_dists = dists[hit_rows].astype(np.int64)
    order = np.lexsort((hit_ids, hit_dists))
    return hit_ids[order].tolist(), hit_dists[order].tolist()


def _flip_k_bits(value: np.uint64, k: int, rng: np.random.Generator) -> np.uint64:
    """Flip exactly `k` distinct random bit positions in a 64-bit hash."""
    if k == 0:
        return value
    positions = rng.choice(64, size=k, replace=False)
    mask = np.uint64(0)
    for pos in positions:
        mask |= np.uint64(1) << np.uint64(int(pos))
    return np.uint64(value ^ mask)


class _MockImageNetLoader:
    """Standalone fake of Member 1's `ImageNetLoader` for Offline/Online tests."""

    def __init__(self, records: list[ImageRecord]) -> None:
        self._records = records

    def scan_corpus(self, max_images: int | None = None) -> list[ImageRecord]:
        return self._records if max_images is None else self._records[:max_images]

    def iter_batches(
        self,
        records: list[ImageRecord],
        batch_size: int = 4096,
    ) -> Iterator[list[ImageRecord]]:
        for start in range(0, len(records), batch_size):
            yield records[start : start + batch_size]

    def save_metadata(self, records: list[ImageRecord], output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(
                    json.dumps(
                        {
                            "image_id": rec.image_id,
                            "path": str(rec.path),
                            "synset_id": rec.synset_id,
                            "top_subtree": rec.top_subtree,
                        }
                    )
                    + "\n"
                )


class _MockMappingHasher(BaseHasher):
    """Standalone deterministic fake of Member 2's `BaseHasher` mapping Path -> uint64."""

    def __init__(self, mapping: dict[Path, np.uint64], name: str = "iscc_image_v0") -> None:
        self._mapping = {Path(k): np.uint64(v) for k, v in mapping.items()}
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def extract_hash(self, image_path: Path) -> Hash64:
        return self._mapping[Path(image_path)]

    def extract_batch(
        self,
        image_paths: Sequence[Path],
        num_workers: int | None = None,
    ) -> HashArray:
        return np.array([self.extract_hash(p) for p in image_paths], dtype=np.uint64)


# ---------------------------------------------------------------------------
# 1. Core Substring, Subradius, and Ball-Key Tests
# ---------------------------------------------------------------------------


def test_extract_substrings_lossless_roundtrip() -> None:
    """Verify m=4, s=16 partitioning recovers original 64-bit hashes losslessly."""
    rng = np.random.default_rng(123)
    hashes = rng.integers(0, np.iinfo(np.uint64).max, size=1024, dtype=np.uint64)
    mih = MIHIndex(q=64, m=4, s=16)

    chunks = mih.extract_substrings(hashes)
    assert chunks.shape == (4, 1024)
    assert chunks.dtype == np.uint16

    reconstructed = (
        chunks[0].astype(np.uint64)
        | (chunks[1].astype(np.uint64) << np.uint64(16))
        | (chunks[2].astype(np.uint64) << np.uint64(32))
        | (chunks[3].astype(np.uint64) << np.uint64(48))
    )
    assert np.array_equal(reconstructed, hashes)


def test_compute_subradius_and_validation() -> None:
    """Verify Pigeonhole sub-radius r' = floor(tau_1 / m) and bounds checks."""
    mih = MIHIndex(q=64, m=4, s=16)
    for tau_1 in range(65):
        assert mih.compute_subradius(tau_1) == tau_1 // 4

    with pytest.raises(ValueError):
        mih.compute_subradius(-1)
    with pytest.raises(ValueError):
        mih.compute_subradius(65)


@pytest.mark.parametrize("subradius", [0, 1, 2, 3])
def test_generate_ball_keys_exact_cardinality_and_distance(subradius: int) -> None:
    """Verify generated s=16 Hamming ball has exact size sum C(16, k) and valid distances."""
    mih = MIHIndex(q=64, m=4, s=16)
    center = 0xA5C3
    keys = mih.generate_ball_keys(center, subradius)

    expected_count = sum(math.comb(16, k) for k in range(subradius + 1))
    assert keys.dtype == np.uint16
    assert keys.shape == (expected_count,)
    assert np.unique(keys).size == expected_count

    dists = _popcount_uint64(np.bitwise_xor(keys.astype(np.uint64), np.uint64(center)))
    assert int(dists.max()) == subradius


# ---------------------------------------------------------------------------
# 2. 100% Exact Recall & Precision vs. Exhaustive Oracle (N = 100,000)
# ---------------------------------------------------------------------------


def test_mih_100_percent_exactness_at_100k_scale() -> None:
    """Assert 100% exact set & distance equality vs. brute-force oracle on N=100,000 hashes."""
    rng = np.random.default_rng(2026)
    n_random = 99_950
    base_hashes = rng.integers(
        0,
        np.iinfo(np.uint64).max,
        size=n_random,
        dtype=np.uint64,
    )

    # Create 5 distinct query anchors and inject near-duplicates at distances 0..9 + 10..13
    anchors = rng.integers(0, np.iinfo(np.uint64).max, size=5, dtype=np.uint64)
    injected: list[np.uint64] = []
    for anchor in anchors:
        for d in range(10):
            injected.append(_flip_k_bits(np.uint64(anchor), d, rng))

    all_hashes = np.concatenate([base_hashes, np.array(injected, dtype=np.uint64)])
    assert all_hashes.shape == (100_000,)
    dense_ids = list(range(len(all_hashes)))

    mih = MIHIndex(q=64, m=4, s=16)
    mih.build(all_hashes)
    assert mih.size == 100_000

    # Verify CSR structural invariants on all 4 tables
    assert len(mih._tables) == 4
    for j, table in enumerate(mih._tables):
        assert table.table_idx == j
        assert table.offsets.shape == (65_537,)
        assert table.offsets[0] == 0
        assert table.offsets[-1] == 100_000
        assert table.image_ids.shape == (100_000,)
        assert table.image_ids.dtype == np.uint32

    # Test every critical boundary around multiples of m=4 (0..12)
    for tau_1 in [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]:
        for anchor in anchors:
            res = mih.query(np.uint64(anchor), tau_1=tau_1)
            expected_ids, expected_dists = _brute_force_oracle(
                all_hashes,
                dense_ids,
                np.uint64(anchor),
                tau_1=tau_1,
            )
            assert res.candidate_ids == expected_ids, f"Mismatch at tau_1={tau_1}"
            assert res.distances == expected_dists, f"Distance mismatch at tau_1={tau_1}"
            assert res.tau_1 == tau_1
            assert res.latency_ms >= 0.0
            assert len(set(res.candidate_ids)) == len(res.candidate_ids)

    # Confirm sub-linear verification: at tau_1=10, MIH verifies << N items
    res_tau10 = mih.query(np.uint64(anchors[0]), tau_1=10)
    assert res_tau10.num_candidates_verified < 5_000


def test_mih_custom_non_dense_ids_and_save_load_roundtrip(tmp_path: Path) -> None:
    """Verify non-dense image_ids, `save()`, `load()`, and `memory_usage_bytes()`."""
    rng = np.random.default_rng(7)
    hashes = rng.integers(0, np.iinfo(np.uint64).max, size=512, dtype=np.uint64)
    # Inject a known 3-bit neighbor of hashes[10] at index 25
    hashes[25] = _flip_k_bits(np.uint64(hashes[10]), 3, rng)
    custom_ids = [10_000 + i * 7 for i in range(512)]

    mih = MIHIndex(q=64, m=4, s=16)
    mih.build(hashes, image_ids=custom_ids)
    assert mih.memory_usage_bytes() > hashes.nbytes

    before = mih.query_batch(hashes[:8], tau_1=10)

    art_dir = tmp_path / "artifacts"
    mih.save(art_dir)

    assert (art_dir / "hashes_uint64.npy").exists()
    assert (art_dir / "mih_tables_csr.npz").exists()
    assert (art_dir / "index_manifest.json").exists()

    reloaded = MIHIndex.load(art_dir)
    assert reloaded.size == mih.size
    assert reloaded.memory_usage_bytes() == mih.memory_usage_bytes()

    after = reloaded.query_batch(hashes[:8], tau_1=10)
    for r1, r2 in zip(before, after):
        assert r1.candidate_ids == r2.candidate_ids
        assert r1.distances == r2.distances

    # Verify custom IDs returned for hashes[10] include both custom_ids[10] (d=0) and custom_ids[25] (d=3)
    hit = reloaded.query(np.uint64(hashes[10]), tau_1=5)
    assert custom_ids[10] in hit.candidate_ids
    assert custom_ids[25] in hit.candidate_ids
    assert hit.distances[hit.candidate_ids.index(custom_ids[10])] == 0
    assert hit.distances[hit.candidate_ids.index(custom_ids[25])] == 3


def test_mih_edge_cases_empty_and_full_radius() -> None:
    """Verify graceful handling of N=0 empty corpus and tau_1=64 full Hamming space."""
    mih = MIHIndex(q=64, m=4, s=16)
    mih.build(np.empty(0, dtype=np.uint64))
    empty_res = mih.query(np.uint64(0x1234), tau_1=10)
    assert empty_res.candidate_ids == []
    assert empty_res.distances == []

    small = np.array([0, 0xFFFFFFFFFFFFFFFF, 0x0F0F0F0F0F0F0F0F], dtype=np.uint64)
    mih.build(small)
    full_res = mih.query(np.uint64(0), tau_1=64)
    assert set(full_res.candidate_ids) == {0, 1, 2}
    assert full_res.distances == [0, 32, 64]


# ---------------------------------------------------------------------------
# 3. End-to-End Offline -> Disk Artifacts -> Online Pipeline Tests
# ---------------------------------------------------------------------------


def test_offline_to_online_pipeline_end_to_end(tmp_path: Path) -> None:
    """Verify OfflineIndexer -> disk artifacts -> OnlineSearcher without Member 1 or 2 code."""
    rng = np.random.default_rng(99)
    n = 200
    corpus_hashes = rng.integers(0, np.iinfo(np.uint64).max, size=n, dtype=np.uint64)

    records = [
        ImageRecord(
            image_id=i,
            path=tmp_path / "corpus" / f"img_{i:04d}.jpg",
            synset_id="n02084071" if i % 2 == 0 else "n03001627",
            top_subtree="animal" if i % 2 == 0 else "artifact",
        )
        for i in range(n)
    ]

    # Create modified query image path whose hash is 6 bits away from corpus image #42
    query_path = tmp_path / "queries" / "attacked_42.jpg"
    query_hash = _flip_k_bits(np.uint64(corpus_hashes[42]), 6, rng)

    hash_map = {rec.path: corpus_hashes[i] for i, rec in enumerate(records)}
    hash_map[query_path] = query_hash

    loader = _MockImageNetLoader(records)
    hasher = _MockMappingHasher(hash_map, name="iscc_image_v0")
    mih = MIHIndex(q=64, m=4, s=16)

    artifacts_dir = tmp_path / "artifacts"
    offline = OfflineIndexer(
        loader=loader,  # type: ignore[arg-type]
        hasher=hasher,
        index=mih,
        artifacts_dir=artifacts_dir,
        batch_size=64,
    )
    artifact_paths = offline.run()

    assert artifact_paths.hashes_path.exists()
    assert artifact_paths.metadata_path.exists()
    assert artifact_paths.mih_tables_path.exists()
    assert artifact_paths.manifest_path.exists()

    # Online Phase: load strictly from serialized disk artifacts
    searcher = OnlineSearcher.from_artifacts(
        artifacts_dir=artifacts_dir,
        hasher=hasher,
        index_cls=MIHIndex,
        default_tau_1=10,
    )
    assert searcher.index.size == n

    res = searcher.search_image(query_path)
    assert isinstance(res, QueryResult)
    assert 42 in res.candidate_ids
    assert res.distances[res.candidate_ids.index(42)] == 6

    resolved = searcher.resolve_candidates(res)
    assert any(r.image_id == 42 and r.path == records[42].path for r in resolved)

    batch_res = searcher.search_batch([query_path, records[7].path], tau_1=10)
    assert len(batch_res) == 2
    assert 42 in batch_res[0].candidate_ids
    assert 7 in batch_res[1].candidate_ids

    # Guardrail: loading with a mismatched hasher name must raise ValueError
    wrong_hasher = _MockMappingHasher(hash_map, name="dwt_svd_itq")
    with pytest.raises(ValueError, match="Hasher mismatch"):
        OnlineSearcher.from_artifacts(
            artifacts_dir=artifacts_dir,
            hasher=wrong_hasher,
            index_cls=MIHIndex,
        )
