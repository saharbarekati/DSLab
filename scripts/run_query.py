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
import sys
import time
from pathlib import Path
from typing import Any

# Allow running directly as `python scripts/run_query.py` without PYTHONPATH=.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.core.interfaces import BaseHasher
from src.hashing import DctIsccHasher, DwtSvdHasher, RadonItqHasher
from src.indexing.mih_index import MIHIndex
from src.pipelines.online_searcher import OnlineSearcher


def _load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration dictionary from disk."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load configs/default.yaml. Install via: pip install -r requirements.txt"
        ) from exc

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    return dict(yaml.safe_load(config_path.read_text(encoding="utf-8")))


def _build_hasher(hash_cfg: dict[str, Any]) -> BaseHasher:
    """Instantiate the configured 64-bit Layer 1 hasher."""
    method = str(hash_cfg.get("method", "iscc_image_v0"))
    if method in ("iscc_image_v0", "dct_iscc"):
        iscc_cfg = hash_cfg.get("iscc", {}) or {}
        return DctIsccHasher(
            resize_dim=int(iscc_cfg.get("resize_dim", 32)),
            trim_borders=bool(iscc_cfg.get("trim_borders", True)),
            mode=method,
        )
    if method == "dwt_svd_itq":
        return DwtSvdHasher()
    if method == "radon_itq":
        return RadonItqHasher()
    raise ValueError(f"Unsupported hash.method in config: {method!r}")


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
    parser.add_argument(
        "--max-display",
        type=int,
        default=20,
        help="Maximum number of colliding candidates to print (default: 20).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load `OnlineSearcher.from_artifacts(...)` into RAM and execute query I_q.

    Args:
        argv: Optional CLI argument list.

    Invariants:
        - Never rebuilds the index; strictly loads prebuilt disk artifacts from `artifacts/`.
    """
    args = parse_args(argv)
    cfg = _load_yaml_config(args.config)

    hash_cfg = cfg["hash"]
    mih_cfg = cfg["mih"]
    paths_cfg = cfg["paths"]

    artifacts_dir = (
        args.artifacts_dir
        if args.artifacts_dir is not None
        else Path(paths_cfg["artifacts_dir"])
    )
    tau_1 = args.tau_1 if args.tau_1 is not None else int(mih_cfg["tau_1"])
    hasher = _build_hasher(hash_cfg)

    t_load = time.perf_counter()
    searcher = OnlineSearcher.from_artifacts(
        artifacts_dir=artifacts_dir,
        hasher=hasher,
        index_cls=MIHIndex,
        default_tau_1=tau_1,
    )
    load_ms = (time.perf_counter() - t_load) * 1000.0
    ram_mb = searcher.index.memory_usage_bytes() / (1024.0 * 1024.0)

    result = searcher.search_image(args.query_image, tau_1=tau_1)
    matched_records = searcher.resolve_candidates(result)

    n = searcher.index.size
    c1_size = len(result.candidate_ids)
    crf = n / max(c1_size, 1)

    print(f"[Online Query Result] query={args.query_image}")
    print(f"  Startup load time      : {load_ms:.2f} ms (N={n:,}, RAM={ram_mb:.2f} MB)")
    print(f"  Query hash (h_q)       : 0x{int(result.query_hash):016x}")
    print(f"  Threshold (tau_1)      : {result.tau_1}")
    print(f"  MIH query latency      : {result.latency_ms:.3f} ms")
    print(f"  Buckets probed         : {result.num_buckets_probed:,}")
    print(f"  Candidates verified    : {result.num_candidates_verified:,} / {n:,}")
    print(f"  Candidate set |C_1|    : {c1_size:,} (CRF = {crf:,.1f}x)")

    if matched_records:
        print(f"  Top colliding candidates (showing up to {args.max_display}):")
        for rec, dist in zip(
            matched_records[: args.max_display],
            result.distances[: args.max_display],
        ):
            print(f"    d_H={dist:2d} | id={rec.image_id} | synset={rec.synset_id} | {rec.path}")
    else:
        print("  No colliding candidates found within tau_1.")


if __name__ == "__main__":
    main()
