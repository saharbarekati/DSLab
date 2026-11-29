"""Member 4: Empirical evaluation metrics, tau_1 calibration, and benchmark runner."""

from src.evaluation.benchmark_runner import BenchmarkRunner
from src.evaluation.metrics import (
    compute_candidate_reduction_factor,
    compute_fnr,
    compute_fpr,
    compute_latency_stats_ms,
    compute_precision_recall,
    measure_process_ram_mb,
)
from src.evaluation.threshold_tuner import ThresholdTuner

__all__ = [
    "BenchmarkRunner",
    "ThresholdTuner",
    "compute_candidate_reduction_factor",
    "compute_fnr",
    "compute_fpr",
    "compute_latency_stats_ms",
    "compute_precision_recall",
    "measure_process_ram_mb",
]
