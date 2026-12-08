"""Member 4: End-to-end empirical benchmark runner comparing MIH vs. baselines.

Evaluates `MIHIndex` alongside `LinearScanIndex`, `HammingLSHIndex`, and
`BinaryHNSWIndex` using identical `np.uint64` query hashes on:
    - True Negative Benchmark (100,000 distinct WordNet subtree pairs)
    - Synthetic Infringement Benchmark (5,000 modified duplicate pairs)

Reports CPU query latency (ms/query), RAM footprint (MB), CRF (N / |C_1|),
Precision, Recall, FPR, and FNR (overall and stratified by attack type).
"""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from src.core.interfaces import BaseHammingIndex, BaseHasher
from src.core.types import BenchmarkMetrics, HashArray, ImagePair
from src.evaluation._operating_point import check_benchmark_inputs, evaluate_operating_point

_BYTES_PER_MB = 1024 * 1024


class BenchmarkRunner:
    """Executes standardized Layer 1 benchmarks across indices and hashers."""

    def __init__(self, output_dir: Path, warmup_queries: int = 100) -> None:
        """Initialize benchmark output path and CPU warmup settings.

        Args:
            output_dir: Directory where JSON/CSV evaluation reports will be saved.
            warmup_queries: Number of unmeasured warmup queries before timing latency.
        """
        self.output_dir = output_dir
        self.warmup_queries = warmup_queries

    def evaluate_index(
        self,
        index: BaseHammingIndex,
        hash_method: str,
        tau_1: int,
        negative_hashes: HashArray,
        negative_pairs: Sequence[ImagePair],
        duplicate_hashes: HashArray,
        duplicate_pairs: Sequence[ImagePair],
    ) -> BenchmarkMetrics:
        """Benchmark a single `BaseHammingIndex` at threshold `tau_1`.

        Precision, CRF, and latency are pooled over all negative and duplicate queries;
        FPR and FNR come from their respective benchmarks. `ram_footprint_mb` is the
        index's own `memory_usage_bytes()`, so indices compared inside one process do
        not contaminate each other's numbers.

        Args:
            index: Populated/loaded `BaseHammingIndex` resident in RAM.
            hash_method: Name of the 64-bit hash extractor used to produce hashes.
            tau_1: Layer 1 Hamming distance threshold.
            negative_hashes: 1-D `np.uint64` hashes for True Negative queries.
            negative_pairs: 100k distinct-subtree negative pairs.
            duplicate_hashes: 1-D `np.uint64` hashes for Synthetic Infringement queries.
            duplicate_pairs: 5k modified duplicate pairs.

        Returns:
            Populated `BenchmarkMetrics` summarizing accuracy, CRF, latency, and RAM.

        Invariants:
            - Does not mutate `index` state during evaluation.
            - Measures wall-clock CPU latency after `self.warmup_queries` warmup calls.
        """
        check_benchmark_inputs(negative_hashes, negative_pairs, duplicate_hashes, duplicate_pairs)
        if self.warmup_queries > 0:
            pool = np.concatenate([negative_hashes, duplicate_hashes])
            if len(pool):
                index.query_batch(pool[: self.warmup_queries], tau_1)  # results discarded

        op = evaluate_operating_point(
            index,
            tau_1,
            negative_hashes,
            negative_pairs,
            duplicate_hashes,
            duplicate_pairs,
        )
        return BenchmarkMetrics(
            index_name=index.name,
            hash_method=hash_method,
            corpus_size=index.size,
            tau_1=tau_1,
            candidate_reduction_factor=op.candidate_reduction_factor,
            mean_candidate_set_size=op.mean_candidate_set_size,
            precision=op.precision,
            recall=op.recall,
            fpr=op.fpr,
            fnr=op.fnr,
            mean_latency_ms=op.mean_latency_ms,
            p95_latency_ms=op.p95_latency_ms,
            ram_footprint_mb=index.memory_usage_bytes() / _BYTES_PER_MB,
            per_attack_fnr=dict(op.per_attack_fnr),
        )

    def compare_indices(
        self,
        indices: Sequence[BaseHammingIndex],
        hasher: BaseHasher,
        tau_1: int,
        negative_pairs: Sequence[ImagePair],
        duplicate_pairs: Sequence[ImagePair],
    ) -> list[BenchmarkMetrics]:
        """Run identical benchmark queries across MIH and all baseline indices.

        Args:
            indices: Sequence of `BaseHammingIndex` instances (MIH, LinearScan, LSH, HNSW).
            hasher: 64-bit `BaseHasher` used to extract query hashes once for fair comparison.
            tau_1: Layer 1 Hamming distance threshold.
            negative_pairs: 100k distinct-subtree negative pairs.
            duplicate_pairs: 5k modified duplicate pairs.

        Returns:
            List of `BenchmarkMetrics`, one per evaluated index in `indices`.

        Invariants:
            - Query hashes are computed once and reused identically across all indices.
            - `len(reports) == len(indices)`.
        """
        negative_hashes = self._extract_query_hashes(hasher, negative_pairs)
        duplicate_hashes = self._extract_query_hashes(hasher, duplicate_pairs)
        return [
            self.evaluate_index(
                index,
                hasher.name,
                tau_1,
                negative_hashes,
                negative_pairs,
                duplicate_hashes,
                duplicate_pairs,
            )
            for index in indices
        ]

    @staticmethod
    def _extract_query_hashes(hasher: BaseHasher, pairs: Sequence[ImagePair]) -> HashArray:
        if not pairs:
            return np.empty(0, dtype=np.uint64)
        return hasher.extract_batch([pair.query_path for pair in pairs])

    def verify_exactness_against_linear_scan(
        self,
        mih_index: BaseHammingIndex,
        linear_index: BaseHammingIndex,
        query_hashes: HashArray,
        tau_1: int,
    ) -> bool:
        """Assert that `MIHIndex` achieves 100% exact set-equality with `LinearScanIndex`.

        Both the candidate ID sets and the per-candidate Hamming distances must match.

        Args:
            mih_index: Core `MIHIndex` instance under test.
            linear_index: Exhaustive `LinearScanIndex` oracle built on identical hashes.
            query_hashes: 1-D `np.uint64` array of test query hashes.
            tau_1: Inclusive Hamming distance threshold.

        Returns:
            True if every query returns the exact same set of candidate IDs as linear scan.

        Invariants:
            - Validates Pigeonhole Principle exactness (`r' = floor(tau_1 / m)`).
        """
        if mih_index.size != linear_index.size:
            return False
        mih_results = mih_index.query_batch(query_hashes, tau_1)
        linear_results = linear_index.query_batch(query_hashes, tau_1)
        if len(mih_results) != len(linear_results):
            return False
        for got, want in zip(mih_results, linear_results):
            if len(set(got.candidate_ids)) != len(got.candidate_ids):
                return False  # candidate IDs must be deduplicated
            if dict(zip(got.candidate_ids, got.distances)) != dict(
                zip(want.candidate_ids, want.distances)
            ):
                return False
        return True

    def save_report(
        self,
        metrics: Sequence[BenchmarkMetrics],
        output_path: Path,
    ) -> None:
        """Serialize evaluation results to JSON/CSV inside `self.output_dir`.

        A bare file name is placed inside `self.output_dir`; a path with a directory part
        is used as given. A `.json` or `.csv` suffix selects that single format; any other
        suffix (or none) writes both `<stem>.json` and `<stem>.csv`.

        Args:
            metrics: Sequence of `BenchmarkMetrics` produced by `compare_indices()`.
            output_path: Target report file path.
        """
        output_path = Path(output_path)
        if output_path.parent == Path("."):
            output_path = Path(self.output_dir) / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        suffix = output_path.suffix.lower()
        if suffix == ".json":
            self._write_json(metrics, output_path)
        elif suffix == ".csv":
            self._write_csv(metrics, output_path)
        else:
            self._write_json(metrics, output_path.with_suffix(".json"))
            self._write_csv(metrics, output_path.with_suffix(".csv"))

    @staticmethod
    def _write_json(metrics: Sequence[BenchmarkMetrics], path: Path) -> None:
        rows = [dataclasses.asdict(m) for m in metrics]
        path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    @staticmethod
    def _write_csv(metrics: Sequence[BenchmarkMetrics], path: Path) -> None:
        scalar_fields = [
            f.name for f in dataclasses.fields(BenchmarkMetrics) if f.name != "per_attack_fnr"
        ]
        attack_keys = sorted({key for m in metrics for key in m.per_attack_fnr})
        header = scalar_fields + [f"fnr_{key}" for key in attack_keys]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            for m in metrics:
                row = [getattr(m, name) for name in scalar_fields]
                row += [m.per_attack_fnr.get(key, "") for key in attack_keys]
                writer.writerow(row)
