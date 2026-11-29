"""Thin CLI entrypoint for the Online Query Phase (Member 3).

Usage:
    python scripts/run_query.py --config configs/default.yaml --query-image path/to/query.jpg
    python scripts/run_query.py --config configs/default.yaml --query-image query.jpg --tau-1 10

Loads serialized MIH tables and raw `uint64` hashes from `artifacts/` into RAM
once at startup, hashes the query image I_q to h_q (`np.uint64`), executes
exact sub-linear MIH Hamming radius search (r' = floor(tau_1 / m)), and prints
the colliding candidate set C_1 (|C_1| << N).
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Online Query Phase.

    Args:
        argv: Optional argument list (defaults to `sys.argv[1:]`).

    Returns:
        Parsed `argparse.Namespace` with query image path and threshold parameters.
    """
    parser = argparse.ArgumentParser(
        description="Layer 1 Online Query Phase: retrieve Hamming-space candidates C_1.",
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
        help="Optional override for serialized artifact directory produced offline.",
    )
    parser.add_argument(
        "--query-image",
        type=Path,
        required=True,
        help="Path to query image I_q (e.g., modified copy).",
    )
    parser.add_argument(
        "--tau-1",
        type=int,
        default=None,
        help="Optional Hamming distance threshold override (defaults to config tau_1).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load `OnlineSearcher.from_artifacts(...)` into RAM and execute query I_q.

    Args:
        argv: Optional CLI argument list.

    Invariants:
        - Never rebuilds the index; strictly loads prebuilt disk artifacts from `artifacts/`.
    """
    _ = parse_args(argv)
    raise NotImplementedError("Assigned to Member 3")


if __name__ == "__main__":
    main()
