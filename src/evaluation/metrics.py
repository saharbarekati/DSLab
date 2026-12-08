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

from collections import defaultdict
from typing import Sequence

import numpy as np
import psutil

from src.core.types import ImagePair, QueryResult

_BYTES_PER_MB = 1024 * 1024


def _check_aligned(results: Sequence[QueryResult], pairs: Sequence[ImagePair]) -> None:
    if len(results) != len(pairs):
        raise ValueError(
            f"results and pairs must be aligned: got {len(results)} results "
            f"for {len(pairs)} pairs"
        )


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
    if corpus_size <= 0:
        raise ValueError("corpus_size must be positive")
    if len(results) == 0:
        return float(corpus_size), 0.0
    mean_size = float(np.mean([len(r.candidate_ids) for r in results]))
    return float(corpus_size) / max(mean_size, 1.0), mean_size


def compute_precision_recall(
    results: Sequence[QueryResult],
    ground_truth_pairs: Sequence[ImagePair],
) -> tuple[float, float]:
    """Compute micro-averaged Precision and Recall of retrieved candidate sets C_1.

    Each pair carries a single ground-truth target: for duplicate pairs the
    relevant item is `pair.target_id`; for negative pairs nothing is relevant.

    Args:
        results: Ordered `QueryResult` outputs aligned with `ground_truth_pairs`.
        ground_truth_pairs: Labeled `ImagePair` ground-truth entries.

    Returns:
        Tuple `(precision, recall)` with both metrics in `[0.0, 1.0]`.

    Invariants:
        - `len(results) == len(ground_truth_pairs)`.
        - Returns `0.0` gracefully if denominator is zero.
    """
    _check_aligned(results, ground_truth_pairs)
    true_positives = 0
    retrieved = 0
    relevant = 0
    for result, pair in zip(results, ground_truth_pairs):
        retrieved += len(result.candidate_ids)
        if pair.is_duplicate:
            relevant += 1
            if pair.target_id in set(result.candidate_ids):
                true_positives += 1
    precision = true_positives / retrieved if retrieved else 0.0
    recall = true_positives / relevant if relevant else 0.0
    return precision, recall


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
    _check_aligned(negative_results, negative_pairs)
    if any(pair.is_duplicate for pair in negative_pairs):
        raise ValueError("negative_pairs must all have is_duplicate=False")
    if not negative_pairs:
        return 0.0
    false_positives = sum(
        1
        for result, pair in zip(negative_results, negative_pairs)
        if pair.target_id in set(result.candidate_ids)
    )
    return false_positives / len(negative_pairs)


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
    _check_aligned(duplicate_results, duplicate_pairs)
    if not all(pair.is_duplicate for pair in duplicate_pairs):
        raise ValueError("duplicate_pairs must all have is_duplicate=True")
    if not duplicate_pairs:
        return 0.0, {}

    totals: dict[str, int] = defaultdict(int)
    misses: dict[str, int] = defaultdict(int)
    for result, pair in zip(duplicate_results, duplicate_pairs):
        key = pair.attack.attack_type if pair.attack is not None else "unspecified"
        totals[key] += 1
        if pair.target_id not in set(result.candidate_ids):
            misses[key] += 1

    overall = sum(misses.values()) / len(duplicate_pairs)
    per_attack = {key: misses[key] / totals[key] for key in sorted(totals)}
    return overall, per_attack


def compute_latency_stats_ms(results: Sequence[QueryResult]) -> tuple[float, float]:
    """Summarize per-query CPU latency in milliseconds.

    Args:
        results: Non-empty sequence of `QueryResult` entries carrying `latency_ms`.

    Returns:
        Tuple `(mean_latency_ms, p95_latency_ms)` in milliseconds/query.

    Invariants:
        - `0.0 <= mean_latency_ms` and `0.0 <= p95_latency_ms`.
    """
    if len(results) == 0:
        raise ValueError("results must be non-empty to compute latency statistics")
    latencies = np.asarray([r.latency_ms for r in results], dtype=np.float64)
    return float(latencies.mean()), float(np.percentile(latencies, 95))


def measure_process_ram_mb() -> float:
    """Measure current process Resident Set Size (RSS) RAM footprint via `psutil`.

    Returns:
        Resident memory usage in megabytes (MB).

    Invariants:
        - Return value is strictly positive (`> 0.0`).
    """
    return float(psutil.Process().memory_info().rss) / _BYTES_PER_MB
