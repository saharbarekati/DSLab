"""Thin CLI entrypoint for the Offline Indexing Phase (Member 3).

Usage:
    python scripts/build_index.py --config configs/default.yaml
    python scripts/build_index.py --config configs/default.yaml --max-images 10000

Reads corpus D (ImageNet), computes 64-bit `np.uint64` perceptual hashes,
builds the m=4, s=16 Multi-Index Hashing (MIH) CSR tables, and serializes
all artifacts to `artifacts/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Offline Indexing Phase.

    Args:
        argv: Optional argument list (defaults to `sys.argv[1:]`).

    Returns:
        Parsed `argparse.Namespace` with config path and optional overrides.
    """
    parser = argparse.ArgumentParser(
        description="Layer 1 Offline Indexing Phase: build and serialize MIH artifacts.",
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
        help="Optional override for serialized artifact output directory.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on number of corpus images for development smoke runs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load YAML config, instantiate `OfflineIndexer`, and serialize index artifacts.

    Args:
        argv: Optional CLI argument list.

    Invariants:
        - Writes raw `uint64` hash array, `ImageRecord` metadata, and 4 MIH CSR tables
          into `artifacts/` for consumption by `scripts/run_query.py`.
    """
    _ = parse_args(argv)
    raise NotImplementedError("Assigned to Member 3")


if __name__ == "__main__":
    main()
