"""Member 4: End-to-end empirical benchmark runner comparing MIH vs. baselines.

Evaluates `MIHIndex` alongside `LinearScanIndex`, `HammingLSHIndex`, and
`BinaryHNSWIndex` using identical `np.uint64` query hashes on:
    - True Negative Benchmark (100,000 distinct WordNet subtree pairs)
    - Synthetic Infringement Benchmark (5,000 modified duplicate pairs)

Reports CPU query latency (ms/query), RAM footprint (MB), CRF (N / |C_1|),
Precision, Recall, FPR, and FNR (overall and stratified by attack type).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from src.core.interfaces import BaseHammingIndex, BaseHasher
from src.core.types import BenchmarkMetrics, HashArray, ImagePair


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
        raise NotImplementedError("Assigned to Member 4")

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
        raise NotImplementedError("Assigned to Member 4")

    def verify_exactness_against_linear_scan(
        self,
        mih_index: BaseHammingIndex,
        linear_index: BaseHammingIndex,
        query_hashes: HashArray,
        tau_1: int,
    ) -> bool:
        """Assert that `MIHIndex` achieves 100% exact set-equality with `LinearScanIndex`.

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
        raise NotImplementedError("Assigned to Member 4")

    def save_report(
        self,
        metrics: Sequence[BenchmarkMetrics],
        output_path: Path,
    ) -> None:
        """Serialize evaluation results to JSON/CSV inside `self.output_dir`.

        Args:
            metrics: Sequence of `BenchmarkMetrics` produced by `compare_indices()`.
            output_path: Target report file path.
        """
        raise NotImplementedError("Assigned to Member 4")
