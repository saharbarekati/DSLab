"""Member 4: Layer 1 empirical evaluation metrics (Section 6).

Computes:
    - Candidate Reduction Factor (CRF = N / |C_1|)
    - Precision and Recall
    - False Positive Rate (FPR) on 100k distinct-subtree negative pairs (< 0.001% target)
    - False Negative Rate (FNR) on 5k synthetic infringement pairs (< 2% target)
    - CPU query latency summary (mean, p95 ms/query)
    - Process / index RAM footprint (MB)
"""

from __future__ import annotations

from typing import Sequence

from src.core.types import ImagePair, QueryResult


def compute_candidate_reduction_factor(
    corpus_size: int,
    results: Sequence[QueryResult],
) -> tuple[float, float]:
    """Compute Candidate Reduction Factor (N / |C_1|) and mean candidate set size.

    Args:
        corpus_size: Total indexed corpus size N (> 0).
        results: Sequence of `QueryResult` objects produced by an index.

    Returns:
        Tuple `(mean_crf, mean_candidate_size)` where `mean_crf = N / max(mean(|C_1|), 1)`.

    Invariants:
        - `mean_crf >= 1.0` whenever `mean_candidate_size <= corpus_size`.
        - Target pruning > 99.99% corresponds to `mean_crf > 10_000`.
    """
    raise NotImplementedError("Assigned to Member 4")


def compute_precision_recall(
    results: Sequence[QueryResult],
    ground_truth_pairs: Sequence[ImagePair],
) -> tuple[float, float]:
    """Compute micro-averaged Precision and Recall of retrieved candidate sets C_1.

    Args:
        results: Ordered `QueryResult` outputs aligned with `ground_truth_pairs`.
        ground_truth_pairs: Labeled `ImagePair` ground-truth entries.

    Returns:
        Tuple `(precision, recall)` with both metrics in `[0.0, 1.0]`.

    Invariants:
        - `len(results) == len(ground_truth_pairs)`.
        - Returns `0.0` gracefully if denominator is zero.
    """
    raise NotImplementedError("Assigned to Member 4")


def compute_fpr(
    negative_results: Sequence[QueryResult],
    negative_pairs: Sequence[ImagePair],
) -> float:
    """Compute False Positive Rate on the True Negative Benchmark (100k pairs).

    A false positive occurs when a distinct-subtree negative `pair.target_id`
    falsely collides inside `result.candidate_ids` (d_H <= tau_1).

    Args:
        negative_results: `QueryResult` list for the negative benchmark queries.
        negative_pairs: Corresponding `ImagePair` list (`is_duplicate=False`).

    Returns:
        FPR scalar in `[0.0, 1.0]` (paper target: `< 1e-5`, i.e., `< 0.001%`).

    Invariants:
        - `len(negative_results) == len(negative_pairs)`.
        - Every pair in `negative_pairs` has `is_duplicate is False`.
    """
    raise NotImplementedError("Assigned to Member 4")


def compute_fnr(
    duplicate_results: Sequence[QueryResult],
    duplicate_pairs: Sequence[ImagePair],
) -> tuple[float, dict[str, float]]:
    """Compute overall and per-attack False Negative Rate on Synthetic Infringement pairs.

    A false negative occurs when the ground-truth source `pair.target_id` is
    missed (absent from `result.candidate_ids`).

    Args:
        duplicate_results: `QueryResult` list for the 5k synthetic duplicate queries.
        duplicate_pairs: Corresponding `ImagePair` list (`is_duplicate=True`).

    Returns:
        Tuple `(overall_fnr, per_attack_fnr)` where `overall_fnr` is in `[0.0, 1.0]`
        (paper target: `< 0.02`, i.e., `< 2%`) and `per_attack_fnr` maps each
        `AttackType` string to its stratified FNR.

    Invariants:
        - `len(duplicate_results) == len(duplicate_pairs)`.
        - `overall_fnr == 1.0 - recall` on single-target duplicate pairs.
    """
    raise NotImplementedError("Assigned to Member 4")


def compute_latency_stats_ms(results: Sequence[QueryResult]) -> tuple[float, float]:
    """Summarize per-query CPU latency in milliseconds.

    Args:
        results: Non-empty sequence of `QueryResult` entries carrying `latency_ms`.

    Returns:
        Tuple `(mean_latency_ms, p95_latency_ms)` in milliseconds/query.

    Invariants:
        - `0.0 <= mean_latency_ms` and `0.0 <= p95_latency_ms`.
    """
    raise NotImplementedError("Assigned to Member 4")


def measure_process_ram_mb() -> float:
    """Measure current process Resident Set Size (RSS) RAM footprint via `psutil`.

    Returns:
        Resident memory usage in megabytes (MB).

    Invariants:
        - Return value is strictly positive (`> 0.0`).
    """
    raise NotImplementedError("Assigned to Member 4")
