"""Thin CLI entrypoint for the Offline Indexing Phase (Member 3).

Usage:
    python scripts/build_index.py --config configs/default.yaml
    python scripts/build_index.py --config configs/default.yaml --max-images 10000

Reads corpus D (ImageNet), computes 64-bit ISCC `np.uint64` perceptual hashes,
builds the m=4, s=16 Multi-Index Hashing (MIH) CSR tables, and serializes
all artifacts to `artifacts/`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

# Allow running directly as `python scripts/build_index.py` without PYTHONPATH=.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.core.interfaces import BaseHasher
from src.data.imagenet_loader import ImageNetLoader
from src.hashing import DctIsccHasher, DwtSvdHasher, RadonItqHasher
from src.indexing.mih_index import MIHIndex
from src.pipelines.offline_indexer import OfflineIndexer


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

    loader = ImageNetLoader(
        imagenet_root=Path(paths_cfg["imagenet_root"]),
        wordnet_hierarchy_path=Path(paths_cfg["wordnet_hierarchy"]),
    )
    hasher = _build_hasher(hash_cfg)
    index = MIHIndex(
        q=int(hash_cfg["q"]),
        m=int(mih_cfg["m"]),
        s=int(mih_cfg["s"]),
    )

    indexer = OfflineIndexer(
        loader=loader,
        hasher=hasher,
        index=index,
        artifacts_dir=artifacts_dir,
        batch_size=int(hash_cfg.get("batch_size", 4096)),
        num_workers=hash_cfg.get("num_workers"),
    )

    t0 = time.perf_counter()
    artifact_paths = indexer.run(max_images=args.max_images)
    elapsed_s = time.perf_counter() - t0
    ram_mb = index.memory_usage_bytes() / (1024.0 * 1024.0)

    print(f"[Offline Indexing Complete] N={index.size:,} | hash={hasher.name} | m={index.m}, s={index.s}")
    print(f"  Build + serialize time : {elapsed_s:.2f} s")
    print(f"  In-RAM index footprint : {ram_mb:.2f} MB")
    print(f"  Artifacts directory    : {artifact_paths.artifacts_dir}")
    print(f"    - Hashes (uint64)    : {artifact_paths.hashes_path.name}")
    print(f"    - MIH CSR tables     : {artifact_paths.mih_tables_path.name}")
    print(f"    - Corpus metadata    : {artifact_paths.metadata_path.name}")
    print(f"    - Manifest           : {artifact_paths.manifest_path.name}")


if __name__ == "__main__":
    main()
