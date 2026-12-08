"""Member 4: Hamming threshold tau_1 calibration suite (Sections 5 & 6).

Sweeps candidate Hamming thresholds tau_1 (e.g., [4, 6, 8, 10, 12, 14, 16]) to
identify the operating point that simultaneously satisfies:
    - FPR < 0.001% on 100k distinct WordNet subtree pairs
    - FNR < 2.0% on 5k synthetic infringement pairs
    - Candidate Reduction Factor > 10,000 (>99.99% corpus pruning)
"""

from __future__ import annotations

from typing import Sequence

from src.core.interfaces import BaseHammingIndex
from src.core.types import HashArray, ImagePair, ThresholdSweepPoint
from src.evaluation._operating_point import evaluate_operating_point

_EPS = 1e-12


class ThresholdTuner:
    """Calibrates Layer 1 Hamming threshold tau_1 across FPR/FNR/latency trade-offs."""

    def __init__(
        self,
        target_max_fpr: float = 1e-5,
        target_max_fnr: float = 0.02,
    ) -> None:
        """Configure target FPR and FNR bounds from the paper.

        Args:
            target_max_fpr: Upper bound on False Positive Rate (default: 0.001% = 1e-5).
            target_max_fnr: Upper bound on False Negative Rate (default: 2% = 0.02).
        """
        self.target_max_fpr = target_max_fpr
        self.target_max_fnr = target_max_fnr

    def sweep(
        self,
        index: BaseHammingIndex,
        negative_hashes: HashArray,
        negative_pairs: Sequence[ImagePair],
        duplicate_hashes: HashArray,
        duplicate_pairs: Sequence[ImagePair],
        tau_1_values: Sequence[int],
    ) -> list[ThresholdSweepPoint]:
        """Evaluate FPR, FNR, Precision, Recall, CRF, and latency across `tau_1_values`.

        FPR and FNR come from the negative and duplicate benchmarks respectively;
        precision, CRF, and mean latency are pooled over all queries.

        Args:
            index: Built/loaded `BaseHammingIndex` (typically `MIHIndex`).
            negative_hashes: 1-D `np.uint64` query hashes for the 100k negative pairs.
            negative_pairs: Ground-truth distinct-subtree negative pairs.
            duplicate_hashes: 1-D `np.uint64` query hashes for the 5k duplicate pairs.
            duplicate_pairs: Ground-truth synthetic infringement pairs.
            tau_1_values: Monotonic sequence of integer thresholds in `[0, 64]`.

        Returns:
            Ordered list of `ThresholdSweepPoint` entries, one per `tau_1` value.

        Invariants:
            - `len(points) == len(tau_1_values)`.
            - As `tau_1` increases, `fpr` is non-decreasing and `fnr` is non-increasing
              for exact indices (`MIHIndex`, `LinearScanIndex`).
        """
        taus = [int(t) for t in tau_1_values]
        if any(not 0 <= t <= 64 for t in taus):
            raise ValueError("every tau_1 must be in [0, 64]")
        if any(b <= a for a, b in zip(taus, taus[1:])):
            raise ValueError("tau_1_values must be strictly increasing")

        points: list[ThresholdSweepPoint] = []
        for tau_1 in taus:
            op = evaluate_operating_point(
                index,
                tau_1,
                negative_hashes,
                negative_pairs,
                duplicate_hashes,
                duplicate_pairs,
            )
            points.append(
                ThresholdSweepPoint(
                    tau_1=tau_1,
                    fpr=op.fpr,
                    fnr=op.fnr,
                    precision=op.precision,
                    recall=op.recall,
                    candidate_reduction_factor=op.candidate_reduction_factor,
                    mean_latency_ms=op.mean_latency_ms,
                )
            )
        return points

    def _violation(self, point: ThresholdSweepPoint) -> float:
        """Worst relative overshoot of either target (0.0 when both are met)."""
        fpr_over = max(0.0, point.fpr - self.target_max_fpr) / max(self.target_max_fpr, _EPS)
        fnr_over = max(0.0, point.fnr - self.target_max_fnr) / max(self.target_max_fnr, _EPS)
        return max(fpr_over, fnr_over)

    def select_optimal_tau_1(self, sweep_points: Sequence[ThresholdSweepPoint]) -> int:
        """Select the calibrated tau_1 meeting target FPR/FNR constraints with lowest latency.

        Among feasible points, picks the lowest mean latency (ties: higher CRF, then
        smaller tau_1). If no point is feasible, falls back to the point with the
        smallest worst-case relative violation of either target.

        Args:
            sweep_points: Operating points returned by `sweep()`.

        Returns:
            Selected integer threshold `tau_1`.

        Invariants:
            - Prefers feasible points with `fpr <= target_max_fpr` and `fnr <= target_max_fnr`.
        """
        if len(sweep_points) == 0:
            raise ValueError("sweep_points must be non-empty")
        feasible = [
            p
            for p in sweep_points
            if p.fpr <= self.target_max_fpr and p.fnr <= self.target_max_fnr
        ]
        if feasible:
            best = min(
                feasible,
                key=lambda p: (p.mean_latency_ms, -p.candidate_reduction_factor, p.tau_1),
            )
        else:
            best = min(
                sweep_points,
                key=lambda p: (self._violation(p), p.mean_latency_ms, p.tau_1),
            )
        return int(best.tau_1)
