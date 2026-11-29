"""Thin CLI entrypoint for Empirical Evaluation & Baseline Comparison (Member 4).

Usage:
    python scripts/run_benchmarks.py --config configs/default.yaml
    python scripts/run_benchmarks.py --config configs/default.yaml --tune-tau

Evaluates MIH against Linear Scan, Hamming LSH, and Binary HNSW on:
    - True Negative Benchmark (100,000 distinct WordNet subtree pairs; FPR < 0.001%)
    - Synthetic Infringement Benchmark (5,000 modified duplicates; FNR < 2%)
Reporting CRF (N / |C_1|), Precision, Recall, FPR, FNR, CPU latency, and RAM.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the empirical evaluation suite.

    Args:
        argv: Optional argument list (defaults to `sys.argv[1:]`).

    Returns:
        Parsed `argparse.Namespace` with config and benchmark execution flags.
    """
    parser = argparse.ArgumentParser(
        description="Layer 1 Empirical Evaluation: MIH vs. Linear Scan, LSH, and Binary HNSW.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Optional override for serialized offline artifacts directory.",
    )
    parser.add_argument(
        "--indices",
        nargs="+",
        default=["mih", "linear_scan", "hamming_lsh", "binary_hnsw"],
        choices=["mih", "linear_scan", "hamming_lsh", "binary_hnsw"],
        help="Subset of Layer 1 indices to benchmark.",
    )
    parser.add_argument(
        "--tune-tau",
        action="store_true",
        help="Run tau_1 threshold calibration sweep prior to baseline comparison.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Orchestrate benchmark data loading, threshold tuning, and multi-index evaluation.

    Args:
        argv: Optional CLI argument list.

    Invariants:
        - Evaluates all selected indices on identical `np.uint64` query hashes.
    """
    _ = parse_args(argv)
    raise NotImplementedError("Assigned to Member 4")


if __name__ == "__main__":
    main()
