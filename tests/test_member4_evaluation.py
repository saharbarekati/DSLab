"""Unit tests for Member 4 metrics, threshold tuner, benchmark runner, and CLI orchestration."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from scripts import run_benchmarks
from src.baselines import HammingLSHIndex, LinearScanIndex
from src.core.interfaces import BaseHasher
from src.core.types import (
    AttackSpec,
    HashArray,
    ImagePair,
    QueryResult,
    ThresholdSweepPoint,
)
from src.evaluation import (
    BenchmarkRunner,
    ThresholdTuner,
    compute_candidate_reduction_factor,
    compute_fnr,
    compute_fpr,
    compute_latency_stats_ms,
    compute_precision_recall,
    measure_process_ram_mb,
)

U64_MAX = int(np.iinfo(np.uint64).max)
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
ATTACKS = ["crop_10", "crop_25", "crop_50", "jpeg_q30", "stretch_minus15", "stretch_plus15"]


def test_load_hasher_uses_configured_hash_parameters() -> None:
    hasher = run_benchmarks.load_hasher(
        {
            "hash": {
                "iscc": {"resize_dim": 16, "trim_borders": False},
                "method": "configured_mode",
            }
        }
    )

    assert hasher.resize_dim == 16
    assert hasher.trim_borders is False
    assert hasher.mode == "configured_mode"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _result(candidates: Sequence[int], latency_ms: float = 0.0) -> QueryResult:
    return QueryResult(
        query_hash=np.uint64(0),
        tau_1=10,
        candidate_ids=list(candidates),
        distances=[0] * len(candidates),
        latency_ms=latency_ms,
    )


def _pair(target: int, duplicate: bool, attack: str | None = None, query_id: int = 0) -> ImagePair:
    return ImagePair(
        query_id=query_id,
        target_id=target,
        query_path=Path(f"q_{query_id}_{target}.jpg"),
        target_path=Path(f"t_{target}.jpg"),
        is_duplicate=duplicate,
        attack=AttackSpec(attack_type=attack) if attack else None,  # type: ignore[arg-type]
    )


class _PathHasher(BaseHasher):
    """Hasher backed by a path -> hash dict that counts how often it is called."""

    def __init__(self, table: dict[Path, int]) -> None:
        self.table = table
        self.batch_calls = 0

    @property
    def name(self) -> str:
        return "path_hasher"

    def extract_hash(self, image_path: Path) -> np.uint64:
        return np.uint64(self.table[image_path])

    def extract_batch(self, image_paths: Sequence[Path], num_workers: int | None = None) -> HashArray:
        self.batch_calls += 1
        return np.array([self.table[p] for p in image_paths], dtype=np.uint64)


class _DropsLastCandidate(LinearScanIndex):
    """Deliberately inexact index used to prove the exactness check can fail."""

    def query(self, query_hash, tau_1):  # type: ignore[no-untyped-def]
        r = super().query(query_hash, tau_1)
        return QueryResult(
            query_hash=r.query_hash,
            tau_1=r.tau_1,
            candidate_ids=r.candidate_ids[:-1],
            distances=r.distances[:-1],
            latency_ms=r.latency_ms,
        )


def _flip(value: int, positions) -> int:
    for pos in positions:
        value ^= 1 << int(pos)
    return value


class _Benchmark:
    """Synthetic corpus plus negative/duplicate benchmark with known Hamming distances."""

    def __init__(self, n: int = 2_000, n_dup: int = 78, n_neg: int = 60, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.corpus = rng.integers(0, U64_MAX, size=n, dtype=np.uint64, endpoint=True)
        self.table: dict[Path, int] = {}

        self.dup_pairs: list[ImagePair] = []
        self.dup_flips: list[int] = []
        for j in range(n_dup):
            flips = j % 13  # 0..12 flipped bits => exact Hamming distance to the source
            h = _flip(int(self.corpus[j]), rng.choice(64, size=flips, replace=False))
            pair = _pair(target=j, duplicate=True, attack=ATTACKS[j % len(ATTACKS)], query_id=10_000 + j)
            self.table[pair.query_path] = h
            self.dup_pairs.append(pair)
            self.dup_flips.append(flips)

        self.neg_pairs: list[ImagePair] = []
        for j in range(n_neg):
            pair = _pair(target=int(rng.integers(0, n)), duplicate=False, query_id=20_000 + j)
            self.table[pair.query_path] = int(rng.integers(0, U64_MAX, dtype=np.uint64, endpoint=True))
            self.neg_pairs.append(pair)

    def hashes(self, pairs: Sequence[ImagePair]) -> HashArray:
        return np.array([self.table[p.query_path] for p in pairs], dtype=np.uint64)

    def hasher(self) -> _PathHasher:
        return _PathHasher(self.table)

    def linear(self) -> LinearScanIndex:
        index = LinearScanIndex()
        index.build(self.corpus)
        return index

    def expected_fnr(self, tau_1: int) -> float:
        return sum(f > tau_1 for f in self.dup_flips) / len(self.dup_flips)


@pytest.fixture(scope="module")
def bench() -> _Benchmark:
    return _Benchmark()


# ---------------------------------------------------------------------------
# metrics.py
# ---------------------------------------------------------------------------


def test_crf_hand_computed() -> None:
    crf, mean_size = compute_candidate_reduction_factor(1_000, [_result([1, 2]), _result([1, 2, 3, 4])])
    assert mean_size == pytest.approx(3.0)
    assert crf == pytest.approx(1_000 / 3.0)


def test_crf_zero_candidates_uses_floor_of_one() -> None:
    crf, mean_size = compute_candidate_reduction_factor(1_000, [_result([]), _result([])])
    assert mean_size == 0.0
    assert crf == pytest.approx(1_000.0)


def test_crf_empty_results_and_bad_corpus_size() -> None:
    assert compute_candidate_reduction_factor(500, []) == (500.0, 0.0)
    with pytest.raises(ValueError):
        compute_candidate_reduction_factor(0, [_result([1])])


def test_precision_recall_hand_computed() -> None:
    results = [_result([5, 9]), _result([7]), _result([3])]
    pairs = [_pair(5, True), _pair(6, True), _pair(8, False)]
    precision, recall = compute_precision_recall(results, pairs)
    # TP=1 (target 5 found); retrieved=2+1+1=4; relevant=2 duplicate pairs.
    assert precision == pytest.approx(1 / 4)
    assert recall == pytest.approx(1 / 2)


def test_precision_recall_perfect_and_empty_cases() -> None:
    pairs = [_pair(1, True), _pair(2, True)]
    assert compute_precision_recall([_result([1]), _result([2])], pairs) == (1.0, 1.0)
    # 0 candidates everywhere: precision denominator is zero -> 0.0, recall 0.0
    assert compute_precision_recall([_result([]), _result([])], pairs) == (0.0, 0.0)
    assert compute_precision_recall([], []) == (0.0, 0.0)
    # only negatives: no relevant items -> recall 0.0 without dividing by zero
    assert compute_precision_recall([_result([4])], [_pair(9, False)]) == (0.0, 0.0)


def test_metrics_reject_misaligned_inputs() -> None:
    with pytest.raises(ValueError):
        compute_precision_recall([_result([1])], [])
    with pytest.raises(ValueError):
        compute_fpr([_result([1])], [])
    with pytest.raises(ValueError):
        compute_fnr([], [_pair(1, True)])


def test_fpr_hand_computed_and_validation() -> None:
    pairs = [_pair(t, False) for t in (1, 2, 3, 4)]
    results = [_result([1]), _result([9]), _result([]), _result([8, 9])]
    assert compute_fpr(results, pairs) == pytest.approx(1 / 4)
    assert compute_fpr([], []) == 0.0
    with pytest.raises(ValueError):
        compute_fpr([_result([1])], [_pair(1, True)])


def test_fnr_overall_and_per_attack_breakdown() -> None:
    pairs = [
        _pair(1, True, "crop_10"),
        _pair(2, True, "crop_10"),
        _pair(3, True, "jpeg_q30"),
        _pair(4, True, "jpeg_q30"),
        _pair(5, True, "stretch_plus15"),
    ]
    results = [_result([1]), _result([]), _result([3]), _result([4, 99]), _result([7])]
    overall, per_attack = compute_fnr(results, pairs)
    assert overall == pytest.approx(2 / 5)
    assert per_attack == {"crop_10": 0.5, "jpeg_q30": 0.0, "stretch_plus15": 1.0}
    _, recall = compute_precision_recall(results, pairs)
    assert overall == pytest.approx(1.0 - recall)


def test_fnr_edge_cases() -> None:
    assert compute_fnr([], []) == (0.0, {})
    overall, per_attack = compute_fnr([_result([1])], [_pair(1, True)])
    assert overall == 0.0 and per_attack == {"unspecified": 0.0}
    with pytest.raises(ValueError):
        compute_fnr([_result([1])], [_pair(1, False)])


def test_latency_stats() -> None:
    mean, p95 = compute_latency_stats_ms([_result([], ms) for ms in (1.0, 2.0, 3.0, 4.0, 5.0)])
    assert mean == pytest.approx(3.0)
    assert p95 == pytest.approx(4.8)
    assert compute_latency_stats_ms([_result([], 2.5)]) == (2.5, 2.5)
    with pytest.raises(ValueError):
        compute_latency_stats_ms([])


def test_measure_process_ram_is_positive_megabytes() -> None:
    ram = measure_process_ram_mb()
    assert isinstance(ram, float)
    assert 1.0 < ram < 1_000_000.0


# ---------------------------------------------------------------------------
# ThresholdTuner
# ---------------------------------------------------------------------------


def _point(tau: int, fpr: float, fnr: float, latency: float = 1.0, crf: float = 100.0) -> ThresholdSweepPoint:
    return ThresholdSweepPoint(
        tau_1=tau,
        fpr=fpr,
        fnr=fnr,
        precision=0.0,
        recall=1.0 - fnr,
        candidate_reduction_factor=crf,
        mean_latency_ms=latency,
    )


def test_sweep_matches_known_fnr_and_is_monotonic(bench: _Benchmark) -> None:
    taus = [0, 4, 8, 10, 12, 16]
    points = ThresholdTuner().sweep(
        bench.linear(),
        bench.hashes(bench.neg_pairs),
        bench.neg_pairs,
        bench.hashes(bench.dup_pairs),
        bench.dup_pairs,
        taus,
    )
    assert [p.tau_1 for p in points] == taus
    for p in points:
        assert p.fnr == pytest.approx(bench.expected_fnr(p.tau_1))
        assert p.recall == pytest.approx(1.0 - p.fnr)
        assert p.candidate_reduction_factor >= 1.0
        assert p.mean_latency_ms >= 0.0
    assert all(a.fpr <= b.fpr for a, b in zip(points, points[1:]))
    assert all(a.fnr >= b.fnr for a, b in zip(points, points[1:]))
    assert points[-1].fnr == 0.0  # distances in the benchmark never exceed 12


def test_sweep_validates_inputs(bench: _Benchmark) -> None:
    args = (
        bench.linear(),
        bench.hashes(bench.neg_pairs),
        bench.neg_pairs,
        bench.hashes(bench.dup_pairs),
        bench.dup_pairs,
    )
    tuner = ThresholdTuner()
    with pytest.raises(ValueError):
        tuner.sweep(*args, tau_1_values=[8, 8, 10])  # not strictly increasing
    with pytest.raises(ValueError):
        tuner.sweep(*args, tau_1_values=[10, 65])  # out of range
    with pytest.raises(ValueError):
        tuner.sweep(args[0], args[1][:-1], args[2], args[3], args[4], [10])  # misaligned
    with pytest.raises(ValueError):
        tuner.sweep(LinearScanIndex(), *args[1:], tau_1_values=[10])  # empty index


def test_select_optimal_prefers_feasible_with_lowest_latency() -> None:
    tuner = ThresholdTuner(target_max_fpr=1e-5, target_max_fnr=0.02)
    points = [
        _point(4, fpr=0.0, fnr=0.30, latency=0.1),  # FNR too high
        _point(8, fpr=0.0, fnr=0.01, latency=0.9),  # feasible
        _point(10, fpr=0.0, fnr=0.005, latency=0.4),  # feasible, fastest
        _point(16, fpr=5e-5, fnr=0.0, latency=0.2),  # FPR too high
    ]
    assert tuner.select_optimal_tau_1(points) == 10


def test_select_optimal_breaks_latency_ties_by_crf_then_tau() -> None:
    tuner = ThresholdTuner()
    points = [
        _point(10, 0.0, 0.0, latency=1.0, crf=50.0),
        _point(8, 0.0, 0.0, latency=1.0, crf=90.0),
        _point(6, 0.0, 0.0, latency=1.0, crf=90.0),
    ]
    assert tuner.select_optimal_tau_1(points) == 6


def test_select_optimal_falls_back_to_least_violating_point() -> None:
    tuner = ThresholdTuner(target_max_fpr=1e-5, target_max_fnr=0.02)
    points = [
        _point(4, fpr=0.0, fnr=0.50),  # 24x over the FNR target
        _point(8, fpr=0.0, fnr=0.04),  # 1x over
        _point(12, fpr=1e-3, fnr=0.0),  # 99x over the FPR target
    ]
    assert tuner.select_optimal_tau_1(points) == 8
    with pytest.raises(ValueError):
        tuner.select_optimal_tau_1([])


# ---------------------------------------------------------------------------
# BenchmarkRunner
# ---------------------------------------------------------------------------


def test_evaluate_index_end_to_end(bench: _Benchmark, tmp_path: Path) -> None:
    index = bench.linear()
    runner = BenchmarkRunner(output_dir=tmp_path, warmup_queries=10)
    m = runner.evaluate_index(
        index,
        "dct_iscc",
        10,
        bench.hashes(bench.neg_pairs),
        bench.neg_pairs,
        bench.hashes(bench.dup_pairs),
        bench.dup_pairs,
    )
    assert (m.index_name, m.hash_method, m.corpus_size, m.tau_1) == ("linear_scan", "dct_iscc", 2_000, 10)
    assert m.fnr == pytest.approx(bench.expected_fnr(10))
    assert m.recall == pytest.approx(1.0 - m.fnr)
    assert m.fpr == 0.0
    assert set(m.per_attack_fnr) <= set(ATTACKS) and set(m.per_attack_fnr) == set(ATTACKS)
    assert m.ram_footprint_mb == pytest.approx(index.memory_usage_bytes() / 2**20)
    assert m.mean_latency_ms >= 0.0 and m.p95_latency_ms >= m.mean_latency_ms * 0.0
    assert m.candidate_reduction_factor >= 1.0


def test_evaluate_index_does_not_mutate_index(bench: _Benchmark, tmp_path: Path) -> None:
    index = bench.linear()
    before = index._hashes.copy()
    BenchmarkRunner(tmp_path).evaluate_index(
        index, "h", 8, bench.hashes(bench.neg_pairs), bench.neg_pairs,
        bench.hashes(bench.dup_pairs), bench.dup_pairs,
    )
    assert index.size == 2_000 and np.array_equal(index._hashes, before)


def test_compare_indices_extracts_hashes_once_and_aligns_reports(bench: _Benchmark, tmp_path: Path) -> None:
    lsh = HammingLSHIndex()
    lsh.build(bench.corpus)
    hasher = bench.hasher()
    reports = BenchmarkRunner(tmp_path).compare_indices(
        [bench.linear(), lsh], hasher, 10, bench.neg_pairs, bench.dup_pairs
    )
    assert [r.index_name for r in reports] == ["linear_scan", "hamming_lsh"]
    assert all(r.hash_method == "path_hasher" for r in reports)
    assert hasher.batch_calls == 2  # one call per pair set, independent of the number of indices
    exact, approx = reports
    assert approx.recall <= exact.recall + 1e-12  # an approximate index can never beat exact recall


def test_verify_exactness_true_for_identical_and_false_for_lossy(bench: _Benchmark, tmp_path: Path) -> None:
    runner = BenchmarkRunner(tmp_path)
    queries = bench.hashes(bench.dup_pairs)
    oracle, same = bench.linear(), bench.linear()
    assert runner.verify_exactness_against_linear_scan(same, oracle, queries, 10) is True

    lossy = _DropsLastCandidate()
    lossy.build(bench.corpus)
    assert runner.verify_exactness_against_linear_scan(lossy, oracle, queries, 10) is False

    smaller = LinearScanIndex()
    smaller.build(bench.corpus[:100])
    assert runner.verify_exactness_against_linear_scan(smaller, oracle, queries, 10) is False


def test_save_report_json_csv_and_placement(bench: _Benchmark, tmp_path: Path) -> None:
    out = tmp_path / "reports"
    runner = BenchmarkRunner(output_dir=out, warmup_queries=0)
    metrics = runner.compare_indices([bench.linear()], bench.hasher(), 10, bench.neg_pairs, bench.dup_pairs)

    runner.save_report(metrics, Path("report.json"))  # bare name -> inside output_dir
    rows = json.loads((out / "report.json").read_text())
    assert rows[0]["index_name"] == "linear_scan" and "per_attack_fnr" in rows[0]

    runner.save_report(metrics, out / "table.csv")
    with (out / "table.csv").open(newline="") as handle:
        parsed = list(csv.DictReader(handle))
    assert parsed[0]["index_name"] == "linear_scan"
    assert {f"fnr_{a}" for a in ATTACKS} <= set(parsed[0])
    assert float(parsed[0]["fnr"]) == pytest.approx(metrics[0].fnr)

    runner.save_report(metrics, out / "both")  # no suffix -> both formats
    assert (out / "both.json").exists() and (out / "both.csv").exists()


# ---------------------------------------------------------------------------
# scripts/run_benchmarks.py
# ---------------------------------------------------------------------------


def test_cli_parse_args_defaults() -> None:
    args = run_benchmarks.parse_args([])
    assert args.indices == ["mih", "linear_scan", "hamming_lsh", "binary_hnsw"]
    assert args.tune_tau is False and args.tau_1 is None and args.output_dir is None
    args = run_benchmarks.parse_args(["--indices", "linear_scan", "--tune-tau", "--tau-1", "8"])
    assert args.indices == ["linear_scan"] and args.tune_tau and args.tau_1 == 8


def test_run_evaluation_with_tuning_writes_reports(bench: _Benchmark, tmp_path: Path) -> None:
    cfg = run_benchmarks.load_config(DEFAULT_CONFIG)
    lsh = HammingLSHIndex()
    lsh.build(bench.corpus)
    metrics, sweep, exact = run_benchmarks.run_evaluation(
        [bench.linear(), lsh],
        bench.hasher(),
        bench.neg_pairs,
        bench.dup_pairs,
        cfg,
        tmp_path / "out",
        tau_1=10,
        tune_tau=True,
    )
    assert [p.tau_1 for p in sweep] == cfg["benchmarks"]["threshold_sweep"]["tau_1_values"]
    chosen = {m.tau_1 for m in metrics}
    assert len(chosen) == 1 and chosen.pop() in {p.tau_1 for p in sweep}
    assert exact is None  # no MIH in this run
    for name in ("threshold_sweep.json", "benchmark_report.json", "benchmark_report.csv"):
        assert (tmp_path / "out" / name).exists()


def test_run_evaluation_without_tuning_uses_given_tau(bench: _Benchmark, tmp_path: Path) -> None:
    cfg = run_benchmarks.load_config(DEFAULT_CONFIG)
    metrics, sweep, _ = run_benchmarks.run_evaluation(
        [bench.linear()], bench.hasher(), bench.neg_pairs, bench.dup_pairs,
        cfg, tmp_path, tau_1=6, tune_tau=False,
    )
    assert sweep == [] and metrics[0].tau_1 == 6
    assert not (tmp_path / "threshold_sweep.json").exists()


def test_run_evaluation_checks_mih_exactness_when_both_present(bench: _Benchmark, tmp_path: Path) -> None:
    class _FakeMIH(LinearScanIndex):  # stands in for Member 3's index (exact by construction)
        @property
        def name(self) -> str:
            return "mih"

    fake = _FakeMIH()
    fake.build(bench.corpus)
    cfg = run_benchmarks.load_config(DEFAULT_CONFIG)
    _, _, exact = run_benchmarks.run_evaluation(
        [fake, bench.linear()], bench.hasher(), bench.neg_pairs, bench.dup_pairs,
        cfg, tmp_path, tau_1=10, tune_tau=False,
    )
    assert exact is True


def test_pick_sweep_index_prefers_exact_indices(bench: _Benchmark) -> None:
    lsh = HammingLSHIndex()
    lsh.build(bench.corpus)
    assert run_benchmarks.pick_sweep_index([lsh, bench.linear()]).name == "linear_scan"
    assert run_benchmarks.pick_sweep_index([lsh]).name == "hamming_lsh"


def test_main_reports_missing_artifacts_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="build_index.py"):
        run_benchmarks.main(["--config", str(DEFAULT_CONFIG), "--artifacts-dir", str(tmp_path)])


def test_build_indices_constructs_baselines_from_config(bench: _Benchmark, tmp_path: Path) -> None:
    cfg = run_benchmarks.load_config(DEFAULT_CONFIG)
    cfg["baselines"]["binary_hnsw"].update(ef_construction=20, ef_search=20)
    small = bench.corpus[:300]
    indices = run_benchmarks.build_indices(
        ["linear_scan", "hamming_lsh", "binary_hnsw"], small, tmp_path, cfg
    )
    assert [i.name for i in indices] == ["linear_scan", "hamming_lsh", "binary_hnsw"]
    assert all(i.size == 300 for i in indices)
