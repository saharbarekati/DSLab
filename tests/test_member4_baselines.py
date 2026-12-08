"""Unit tests for Member 4 baseline indices on synthetic `np.uint64` corpora."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from src.baselines import BinaryHNSWIndex, HammingLSHIndex, LinearScanIndex
from src.baselines._hamming import popcount64
from src.core.interfaces import BaseHammingIndex
from src.core.types import QueryResult

U64_MAX = int(np.iinfo(np.uint64).max)


def _random_hashes(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, U64_MAX, size=n, dtype=np.uint64, endpoint=True)


def _flip_bits(value: int, positions) -> int:
    for pos in positions:
        value ^= 1 << int(pos)
    return value


def _near_duplicate_queries(
    corpus: np.ndarray,
    count: int,
    max_flips: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Queries made by flipping 1..max_flips bits of random corpus items; returns (queries, source rows)."""
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(corpus), size=count, replace=False)
    queries = [
        _flip_bits(int(corpus[r]), rng.choice(64, size=int(rng.integers(1, max_flips + 1)), replace=False))
        for r in rows
    ]
    return np.array(queries, dtype=np.uint64), rows


def _oracle(corpus: np.ndarray, query: int, tau_1: int) -> dict[int, int]:
    """Independent brute-force oracle (bit unpacking, not `popcount64`): row -> distance."""
    xored = np.bitwise_xor(corpus, np.uint64(query))
    dists = np.unpackbits(xored.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
    return {int(i): int(d) for i, d in enumerate(dists) if d <= tau_1}


def _as_map(result: QueryResult) -> dict[int, int]:
    return dict(zip(result.candidate_ids, result.distances))


# ---------------------------------------------------------------------------
# popcount helper
# ---------------------------------------------------------------------------


def test_popcount64_known_values() -> None:
    values = np.array([0, 1, 0xFF, 0xF0F0F0F0F0F0F0F0, U64_MAX], dtype=np.uint64)
    assert popcount64(values).tolist() == [0, 1, 8, 32, 64]


def test_popcount64_fallback_matches_native(monkeypatch: pytest.MonkeyPatch) -> None:
    values = _random_hashes(500, seed=1)
    native = popcount64(values)
    monkeypatch.delattr(np, "bitwise_count", raising=False)
    assert np.array_equal(popcount64(values), native)


# ---------------------------------------------------------------------------
# Shared BaseHammingIndex behavior
# ---------------------------------------------------------------------------

BASELINES = [
    pytest.param(lambda: LinearScanIndex(), id="linear_scan"),
    pytest.param(lambda: HammingLSHIndex(), id="hamming_lsh"),
    pytest.param(lambda: BinaryHNSWIndex(ef_construction=40, ef_search=40), id="binary_hnsw"),
]


@pytest.mark.parametrize("make_index", BASELINES)
def test_baseline_matches_base_contract(make_index, tmp_path: Path) -> None:
    index = make_index()
    assert isinstance(index, BaseHammingIndex)
    assert index.size == 0
    assert index.memory_usage_bytes() == 0
    assert isinstance(index.name, str) and index.name

    assert list(inspect.signature(index.build).parameters) == ["hashes", "image_ids"]
    assert list(inspect.signature(index.query).parameters) == ["query_hash", "tau_1"]
    assert list(inspect.signature(index.query_batch).parameters) == ["query_hashes", "tau_1"]
    assert list(inspect.signature(index.save).parameters) == ["output_dir"]
    assert list(inspect.signature(type(index).load).parameters) == ["input_dir"]

    with pytest.raises(RuntimeError):
        index.query(np.uint64(1), tau_1=10)
    with pytest.raises(RuntimeError):
        index.save(tmp_path / "empty")


@pytest.mark.parametrize("make_index", BASELINES)
def test_baseline_input_validation(make_index) -> None:
    index = make_index()
    with pytest.raises(ValueError):
        index.build(np.arange(8, dtype=np.int64))  # wrong dtype
    with pytest.raises(ValueError):
        index.build(np.zeros((4, 2), dtype=np.uint64))  # wrong ndim
    with pytest.raises(ValueError):
        index.build(_random_hashes(8, 0), image_ids=[1, 2, 3])  # length mismatch

    index.build(_random_hashes(32, 0))
    with pytest.raises(ValueError):
        index.query(np.uint64(0), tau_1=65)
    with pytest.raises(ValueError):
        index.query(np.uint64(0), tau_1=-1)
    with pytest.raises(ValueError):
        index.query_batch(np.zeros(3, dtype=np.int64), tau_1=5)


@pytest.mark.parametrize("make_index", BASELINES)
def test_baseline_returns_exact_distances_and_valid_candidates(make_index) -> None:
    corpus = _random_hashes(1_500, seed=3)
    queries, _ = _near_duplicate_queries(corpus, count=25, max_flips=8, seed=4)
    index = make_index()
    index.build(corpus)
    assert index.size == len(corpus)

    results = index.query_batch(queries, tau_1=10)
    assert len(results) == len(queries)
    for q, result in zip(queries, results):
        truth = _oracle(corpus, int(q), 10)
        assert isinstance(result.query_hash, np.uint64)
        assert result.tau_1 == 10
        assert len(result.candidate_ids) == len(result.distances)
        assert len(set(result.candidate_ids)) == len(result.candidate_ids)  # deduplicated
        assert result.latency_ms >= 0.0
        for cid, dist in _as_map(result).items():
            assert 0 <= dist <= 10
            assert truth[cid] == dist  # never a wrong distance or a false candidate


@pytest.mark.parametrize("make_index", BASELINES)
def test_baseline_self_query_finds_item_at_distance_zero(make_index) -> None:
    corpus = _random_hashes(800, seed=5)
    index = make_index()
    index.build(corpus)
    for row in (0, 123, 799):
        result = index.query(np.uint64(corpus[row]), tau_1=0)
        assert row in result.candidate_ids
        assert set(result.distances) == {0}


@pytest.mark.parametrize("make_index", BASELINES)
def test_baseline_custom_image_ids_are_reported(make_index) -> None:
    corpus = _random_hashes(300, seed=6)
    ids = [1_000 + 7 * i for i in range(len(corpus))]
    index = make_index()
    index.build(corpus, image_ids=ids)
    result = index.query(np.uint64(corpus[10]), tau_1=0)
    assert ids[10] in result.candidate_ids
    assert all(cid in set(ids) for cid in result.candidate_ids)


@pytest.mark.parametrize("make_index", BASELINES)
def test_baseline_save_load_roundtrip(make_index, tmp_path: Path) -> None:
    corpus = _random_hashes(600, seed=7)
    queries, _ = _near_duplicate_queries(corpus, count=15, max_flips=6, seed=8)
    index = make_index()
    index.build(corpus, image_ids=list(range(5_000, 5_000 + len(corpus))))
    before = index.query_batch(queries, tau_1=10)

    out_dir = tmp_path / "nested" / "index"
    index.save(out_dir)
    reloaded = type(index).load(out_dir)

    assert reloaded.size == index.size
    assert reloaded.name == index.name
    assert reloaded.memory_usage_bytes() == index.memory_usage_bytes()
    after = reloaded.query_batch(queries, tau_1=10)
    for a, b in zip(before, after):
        assert a.candidate_ids == b.candidate_ids
        assert a.distances == b.distances


@pytest.mark.parametrize("make_index", BASELINES)
def test_baseline_memory_covers_hash_array(make_index) -> None:
    corpus = _random_hashes(400, seed=9)
    index = make_index()
    index.build(corpus)
    assert index.memory_usage_bytes() >= corpus.nbytes


# ---------------------------------------------------------------------------
# LinearScanIndex: exact oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tau_1", [0, 4, 8, 10, 12, 16, 64])
def test_linear_scan_is_exact_on_50k(tau_1: int) -> None:
    corpus = _random_hashes(50_000, seed=10)
    queries, _ = _near_duplicate_queries(corpus, count=8, max_flips=12, seed=11)
    index = LinearScanIndex()
    index.build(corpus)
    for q in queries:
        result = index.query(np.uint64(q), tau_1)
        assert _as_map(result) == _oracle(corpus, int(q), tau_1)
        assert result.num_candidates_verified == len(corpus)


def test_linear_scan_results_sorted_by_distance_then_id() -> None:
    corpus = _random_hashes(2_000, seed=12)
    index = LinearScanIndex()
    index.build(corpus)
    result = index.query(np.uint64(corpus[0]), tau_1=40)
    keys = list(zip(result.distances, result.candidate_ids))
    assert keys == sorted(keys)


def test_linear_scan_chunk_size_does_not_change_results() -> None:
    corpus = _random_hashes(5_000, seed=13)
    query = np.uint64(corpus[42])
    small, large = LinearScanIndex(chunk_size=97), LinearScanIndex(chunk_size=1_000_000)
    small.build(corpus)
    large.build(corpus)
    a, b = small.query(query, 14), large.query(query, 14)
    assert (a.candidate_ids, a.distances) == (b.candidate_ids, b.distances)


def test_linear_scan_no_candidates_returns_empty_lists() -> None:
    index = LinearScanIndex()
    index.build(np.array([0xFFFFFFFFFFFFFFFF], dtype=np.uint64))
    result = index.query(np.uint64(0), tau_1=10)
    assert result.candidate_ids == [] and result.distances == []


def test_linear_scan_memory_is_exact_array_sizes() -> None:
    corpus = _random_hashes(1_000, seed=14)
    index = LinearScanIndex()
    index.build(corpus)
    assert index.memory_usage_bytes() == corpus.nbytes + 1_000 * 8


def test_linear_scan_rejects_bad_chunk_size() -> None:
    with pytest.raises(ValueError):
        LinearScanIndex(chunk_size=0)


# ---------------------------------------------------------------------------
# HammingLSHIndex
# ---------------------------------------------------------------------------


def test_lsh_is_deterministic_for_a_seed_and_differs_across_seeds() -> None:
    corpus = _random_hashes(500, seed=20)
    a, b, c = HammingLSHIndex(seed=1), HammingLSHIndex(seed=1), HammingLSHIndex(seed=2)
    for index in (a, b, c):
        index.build(corpus)
    assert np.array_equal(a._positions, b._positions)
    assert not np.array_equal(a._positions, c._positions)
    assert a._positions.shape == (16, 16)
    assert all(len(set(row.tolist())) == 16 for row in a._positions)  # sampled w/o replacement


def test_lsh_recall_on_close_duplicates_is_high() -> None:
    corpus = _random_hashes(20_000, seed=21)
    queries, rows = _near_duplicate_queries(corpus, count=200, max_flips=6, seed=22)
    index = HammingLSHIndex()
    index.build(corpus)
    found = sum(row in index.query(np.uint64(q), tau_1=10).candidate_ids for q, row in zip(queries, rows))
    assert found / len(queries) >= 0.97


def test_lsh_is_approximate_not_exact_with_few_narrow_tables() -> None:
    # One 24-bit table cannot collide with every close duplicate, so recall must dip below 1.
    corpus = _random_hashes(5_000, seed=23)
    queries, rows = _near_duplicate_queries(corpus, count=200, max_flips=10, seed=24)
    index = HammingLSHIndex(num_tables=1, bits_per_table=24, seed=3)
    index.build(corpus)
    found = sum(row in index.query(np.uint64(q), tau_1=10).candidate_ids for q, row in zip(queries, rows))
    assert found < len(queries)


def test_lsh_probes_one_bucket_per_table_and_verifies_unique_rows() -> None:
    corpus = _random_hashes(1_000, seed=25)
    index = HammingLSHIndex(num_tables=8, bits_per_table=12)
    index.build(corpus)
    result = index.query(np.uint64(corpus[0]), tau_1=10)
    assert result.num_buckets_probed == 8
    assert 1 <= result.num_candidates_verified <= len(corpus)


@pytest.mark.parametrize(("tables", "bits"), [(0, 16), (4, 0), (4, 65)])
def test_lsh_rejects_bad_parameters(tables: int, bits: int) -> None:
    with pytest.raises(ValueError):
        HammingLSHIndex(num_tables=tables, bits_per_table=bits)


# ---------------------------------------------------------------------------
# BinaryHNSWIndex
# ---------------------------------------------------------------------------


def test_hnsw_recall_on_close_duplicates_is_high() -> None:
    corpus = _random_hashes(1_500, seed=30)
    queries, rows = _near_duplicate_queries(corpus, count=100, max_flips=5, seed=31)
    index = BinaryHNSWIndex(m_neighbors=12, ef_construction=60, ef_search=60)
    index.build(corpus)
    found = sum(row in index.query(np.uint64(q), tau_1=10).candidate_ids for q, row in zip(queries, rows))
    assert found / len(queries) >= 0.9


def test_hnsw_build_is_deterministic_for_a_seed() -> None:
    corpus = _random_hashes(400, seed=32)
    a, b = BinaryHNSWIndex(ef_construction=30, seed=5), BinaryHNSWIndex(ef_construction=30, seed=5)
    a.build(corpus)
    b.build(corpus)
    assert np.array_equal(a._links0, b._links0)
    assert a._entry_point == b._entry_point and a._max_level == b._max_level


def test_hnsw_layer0_degree_never_exceeds_cap() -> None:
    corpus = _random_hashes(600, seed=33)
    index = BinaryHNSWIndex(m_neighbors=8, ef_construction=30)
    index.build(corpus)
    assert int(index._deg0.max()) <= 16
    assert all(len(v) <= 8 for layer in index._upper for v in layer.values())
    assert index._links0.shape == (600, 16)


def test_hnsw_handles_empty_and_single_item_corpora() -> None:
    empty = BinaryHNSWIndex()
    empty.build(np.empty(0, dtype=np.uint64))
    assert empty.size == 0
    assert empty.query(np.uint64(5), tau_1=10).candidate_ids == []

    single = BinaryHNSWIndex()
    single.build(np.array([0b1011], dtype=np.uint64), image_ids=[77])
    result = single.query(np.uint64(0b1010), tau_1=2)
    assert result.candidate_ids == [77] and result.distances == [1]


def test_hnsw_upper_layers_round_trip(tmp_path: Path) -> None:
    corpus = _random_hashes(1_200, seed=34)
    index = BinaryHNSWIndex(m_neighbors=4, ef_construction=30)  # small M -> several layers
    index.build(corpus)
    assert index._max_level >= 1
    index.save(tmp_path)
    reloaded = BinaryHNSWIndex.load(tmp_path)
    assert reloaded._upper == index._upper
    assert reloaded._entry_point == index._entry_point
    assert np.array_equal(reloaded._links0, index._links0)


@pytest.mark.parametrize(("m", "efc", "efs"), [(1, 10, 10), (8, 0, 10), (8, 10, 0)])
def test_hnsw_rejects_bad_parameters(m: int, efc: int, efs: int) -> None:
    with pytest.raises(ValueError):
        BinaryHNSWIndex(m_neighbors=m, ef_construction=efc, ef_search=efs)
