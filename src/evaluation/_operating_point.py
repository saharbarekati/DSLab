"""Internal helper: evaluate one `(index, tau_1)` operating point on both benchmarks.

Shared by `ThresholdTuner.sweep` and `BenchmarkRunner.evaluate_index` so both report
identical numbers for the same index and threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from src.core.interfaces import BaseHammingIndex
from src.core.types import HashArray, ImagePair, QueryResult
from src.evaluation.metrics import (
    compute_candidate_reduction_factor,
    compute_fnr,
    compute_fpr,
    compute_latency_stats_ms,
    compute_precision_recall,
)


@dataclass(frozen=True, slots=True)
class OperatingPoint:
    """Accuracy, pruning, and latency of one index at one `tau_1`."""

    fpr: float
    fnr: float
    per_attack_fnr: dict[str, float] = field(default_factory=dict)
    precision: float = 0.0
    recall: float = 0.0
    candidate_reduction_factor: float = 1.0
    mean_candidate_set_size: float = 0.0
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0


def check_benchmark_inputs(
    negative_hashes: HashArray,
    negative_pairs: Sequence[ImagePair],
    duplicate_hashes: HashArray,
    duplicate_pairs: Sequence[ImagePair],
) -> None:
    """Validate dtype/shape of query hashes and their alignment with the labeled pairs."""
    for label, hashes, pairs in (
        ("negative", negative_hashes, negative_pairs),
        ("duplicate", duplicate_hashes, duplicate_pairs),
    ):
        if not isinstance(hashes, np.ndarray) or hashes.ndim != 1 or hashes.dtype != np.uint64:
            raise ValueError(f"{label}_hashes must be a 1-D np.ndarray with dtype=np.uint64")
        if len(hashes) != len(pairs):
            raise ValueError(
                f"{label}_hashes and {label}_pairs must align: "
                f"{len(hashes)} hashes vs {len(pairs)} pairs"
            )


def _query(index: BaseHammingIndex, hashes: HashArray, tau_1: int) -> list[QueryResult]:
    return index.query_batch(hashes, tau_1) if len(hashes) else []


def evaluate_operating_point(
    index: BaseHammingIndex,
    tau_1: int,
    negative_hashes: HashArray,
    negative_pairs: Sequence[ImagePair],
    duplicate_hashes: HashArray,
    duplicate_pairs: Sequence[ImagePair],
) -> OperatingPoint:
    """Run both benchmarks against `index` at `tau_1` and summarize the results.

    FPR comes from the negative queries, FNR (overall and per attack) from the duplicate
    queries. Precision, CRF, and latency are pooled over all queries (negatives and
    duplicates), so they describe the full benchmark workload; recall only involves
    duplicate pairs.
    """
    check_benchmark_inputs(negative_hashes, negative_pairs, duplicate_hashes, duplicate_pairs)
    if index.size <= 0:
        raise ValueError("index is empty: build() or load() it before evaluation")

    negative_results = _query(index, negative_hashes, tau_1)
    duplicate_results = _query(index, duplicate_hashes, tau_1)
    all_results = negative_results + duplicate_results
    all_pairs = list(negative_pairs) + list(duplicate_pairs)

    fpr = compute_fpr(negative_results, negative_pairs)
    fnr, per_attack = compute_fnr(duplicate_results, duplicate_pairs)
    precision, recall = compute_precision_recall(all_results, all_pairs)
    crf, mean_size = compute_candidate_reduction_factor(index.size, all_results)
    if all_results:
        mean_latency, p95_latency = compute_latency_stats_ms(all_results)
    else:
        mean_latency = p95_latency = 0.0

    return OperatingPoint(
        fpr=fpr,
        fnr=fnr,
        per_attack_fnr=per_attack,
        precision=precision,
        recall=recall,
        candidate_reduction_factor=crf,
        mean_candidate_set_size=mean_size,
        mean_latency_ms=mean_latency,
        p95_latency_ms=p95_latency,
    )
