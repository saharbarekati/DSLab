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
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.baselines import BinaryHNSWIndex, HammingLSHIndex, LinearScanIndex
from src.core.interfaces import BaseHammingIndex, BaseHasher
from src.core.types import BenchmarkMetrics, HashArray, ImagePair, ThresholdSweepPoint
from src.evaluation import BenchmarkRunner, ThresholdTuner

ALL_INDICES = ["mih", "linear_scan", "hamming_lsh", "binary_hnsw"]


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
        default=list(ALL_INDICES),
        choices=ALL_INDICES,
        help="Subset of Layer 1 indices to benchmark.",
    )
    parser.add_argument(
        "--tune-tau",
        action="store_true",
        help="Run tau_1 threshold calibration sweep prior to baseline comparison.",
    )
    parser.add_argument(
        "--tau-1",
        type=int,
        default=None,
        help="Hamming threshold tau_1 to evaluate (default: mih.tau_1 from the config, "
        "or the calibrated value with --tune-tau).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for JSON/CSV reports (default: paths.benchmarks_dir from the config).",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Data / index loading (depends on Member 1-3 artifacts; kept out of `run_evaluation`)
# ---------------------------------------------------------------------------


def load_config(path: Path) -> dict[str, Any]:
    """Load the YAML configuration file."""
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_corpus_hashes(artifacts_dir: Path, cfg: dict[str, Any]) -> HashArray:
    """Load the offline `hashes_uint64.npy` corpus hash array written by Member 3."""
    hashes_path = artifacts_dir / cfg["paths"]["hashes_file"]
    if not hashes_path.exists():
        raise FileNotFoundError(
            f"{hashes_path} not found. Run scripts/build_index.py first to create the artifacts."
        )
    hashes = np.load(hashes_path)
    if hashes.ndim != 1 or hashes.dtype != np.uint64:
        raise ValueError(f"{hashes_path} must hold a 1-D np.uint64 array")
    return hashes


def build_indices(
    names: Sequence[str],
    hashes: HashArray,
    artifacts_dir: Path,
    cfg: dict[str, Any],
) -> list[BaseHammingIndex]:
    """Create the requested indices in the order given; baselines are built from `hashes`."""
    base_cfg = cfg.get("baselines", {})
    indices: list[BaseHammingIndex] = []
    for name in names:
        index: BaseHammingIndex
        if name == "mih":
            from src.indexing import MIHIndex  # Member 3

            index = MIHIndex.load(artifacts_dir)
        elif name == "linear_scan":
            index = LinearScanIndex(**base_cfg.get("linear_scan", {}))
            index.build(hashes)
        elif name == "hamming_lsh":
            index = HammingLSHIndex(**base_cfg.get("hamming_lsh", {}))
            index.build(hashes)
        elif name == "binary_hnsw":
            index = BinaryHNSWIndex(**base_cfg.get("binary_hnsw", {}))
            index.build(hashes)
        else:  # pragma: no cover - argparse restricts choices
            raise ValueError(f"unknown index: {name}")
        indices.append(index)
    return indices


def load_benchmark_pairs(
    artifacts_dir: Path,
    benchmarks_dir: Path,
    cfg: dict[str, Any],
) -> tuple[list[ImagePair], list[ImagePair]]:
    """Obtain the True Negative and Synthetic Infringement pairs via Member 1's modules.

    Negatives are loaded from `<benchmarks_dir>/negative_pairs.jsonl` when present, otherwise
    sampled (seeded) and saved there. Duplicates are regenerated deterministically from the
    configured seed on every run.
    """
    from src.data import ImageNetLoader, NegativeSampler, SyntheticAttackGenerator  # Member 1

    bench = cfg["benchmarks"]
    seed = int(bench["random_seed"])
    records_path = artifacts_dir / cfg["paths"]["metadata_file"]
    if not records_path.exists():
        raise FileNotFoundError(
            f"{records_path} not found. Run scripts/build_index.py first to create the artifacts."
        )
    records = ImageNetLoader.load_metadata(records_path)

    sampler = NegativeSampler(random_seed=seed)
    negatives_path = benchmarks_dir / "negative_pairs.jsonl"
    if negatives_path.exists():
        negative_pairs = sampler.load_pairs(negatives_path)
    else:
        negative_pairs = sampler.sample_distinct_subtree_pairs(
            records, num_pairs=int(bench["true_negatives"]["num_pairs"])
        )
        benchmarks_dir.mkdir(parents=True, exist_ok=True)
        sampler.save_pairs(negative_pairs, negatives_path)

    attacks = bench["synthetic_infringement"]["attacks"]
    generator = SyntheticAttackGenerator(
        output_dir=benchmarks_dir / "synthetic",
        crop_fractions=attacks["crop_fractions"],
        jpeg_quality=attacks["jpeg_quality"],
        aspect_stretch_ratios=attacks["aspect_stretch_ratios"],
        random_seed=seed,
    )
    duplicate_pairs = generator.generate_benchmark(
        records, num_pairs=int(bench["synthetic_infringement"]["num_pairs"])
    )
    return negative_pairs, duplicate_pairs


def load_hasher(cfg: dict[str, Any]) -> BaseHasher:
    """Instantiate the configured 64-bit hasher (Member 2)."""
    from src.hashing import DctIsccHasher

    hash_cfg = cfg["hash"]
    iscc_cfg = hash_cfg["iscc"]
    return DctIsccHasher(
        resize_dim=iscc_cfg["resize_dim"],
        trim_borders=iscc_cfg["trim_borders"],
        mode=hash_cfg["method"],
    )


# ---------------------------------------------------------------------------
# Evaluation orchestration
# ---------------------------------------------------------------------------


def pick_sweep_index(indices: Sequence[BaseHammingIndex]) -> BaseHammingIndex:
    """Prefer an exact index for calibration: MIH, then linear scan, then the first index."""
    by_name = {index.name: index for index in indices}
    for preferred in ("mih", "linear_scan"):
        if preferred in by_name:
            return by_name[preferred]
    return indices[0]


def run_evaluation(
    indices: Sequence[BaseHammingIndex],
    hasher: BaseHasher,
    negative_pairs: Sequence[ImagePair],
    duplicate_pairs: Sequence[ImagePair],
    cfg: dict[str, Any],
    output_dir: Path,
    tau_1: int,
    tune_tau: bool,
) -> tuple[list[BenchmarkMetrics], list[ThresholdSweepPoint], bool | None]:
    """Optionally calibrate tau_1, compare all indices on identical hashes, write reports.

    Returns:
        `(metrics, sweep_points, exact)` where `sweep_points` is empty unless `tune_tau`,
        and `exact` is the MIH-vs-linear-scan verdict (None if both are not evaluated).
    """
    bench = cfg["benchmarks"]
    runner = BenchmarkRunner(output_dir=output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    negative_hashes = runner._extract_query_hashes(hasher, negative_pairs)
    duplicate_hashes = runner._extract_query_hashes(hasher, duplicate_pairs)

    sweep_points: list[ThresholdSweepPoint] = []
    if tune_tau:
        tuner = ThresholdTuner(
            target_max_fpr=float(bench["true_negatives"]["target_max_fpr"]),
            target_max_fnr=float(bench["synthetic_infringement"]["target_max_fnr"]),
        )
        sweep_points = tuner.sweep(
            pick_sweep_index(indices),
            negative_hashes,
            negative_pairs,
            duplicate_hashes,
            duplicate_pairs,
            bench["threshold_sweep"]["tau_1_values"],
        )
        tau_1 = tuner.select_optimal_tau_1(sweep_points)
        (output_dir / "threshold_sweep.json").write_text(
            json.dumps([dataclasses.asdict(p) for p in sweep_points], indent=2),
            encoding="utf-8",
        )

    metrics = [
        runner.evaluate_index(
            index,
            hasher.name,
            tau_1,
            negative_hashes,
            negative_pairs,
            duplicate_hashes,
            duplicate_pairs,
        )
        for index in indices
    ]
    runner.save_report(metrics, output_dir / "benchmark_report")

    by_name = {index.name: index for index in indices}
    exact: bool | None = None
    if "mih" in by_name and "linear_scan" in by_name:
        exact = runner.verify_exactness_against_linear_scan(
            by_name["mih"],
            by_name["linear_scan"],
            np.concatenate([negative_hashes, duplicate_hashes]),
            tau_1,
        )
    return metrics, sweep_points, exact


def _print_summary(
    metrics: Sequence[BenchmarkMetrics],
    sweep_points: Sequence[ThresholdSweepPoint],
    tau_1: int,
    exact: bool | None,
) -> None:
    if sweep_points:
        print("tau_1 sweep (index used for calibration):")
        for p in sweep_points:
            print(
                f"  tau_1={p.tau_1:>2}  FPR={p.fpr:.3e}  FNR={p.fnr:.3%}  "
                f"CRF={p.candidate_reduction_factor:,.0f}  latency={p.mean_latency_ms:.3f} ms"
            )
    print(f"Comparison at tau_1={tau_1}:")
    for m in metrics:
        print(
            f"  {m.index_name:<12} N={m.corpus_size:,}  CRF={m.candidate_reduction_factor:,.0f}  "
            f"P={m.precision:.3f}  R={m.recall:.3f}  FPR={m.fpr:.3e}  FNR={m.fnr:.3%}  "
            f"lat={m.mean_latency_ms:.3f}/{m.p95_latency_ms:.3f} ms  RAM={m.ram_footprint_mb:.1f} MB"
        )
    if exact is not None:
        print(f"MIH exactness vs linear scan: {'PASS' if exact else 'FAIL'}")


def main(argv: list[str] | None = None) -> None:
    """Orchestrate benchmark data loading, threshold tuning, and multi-index evaluation.

    Args:
        argv: Optional CLI argument list.

    Invariants:
        - Evaluates all selected indices on identical `np.uint64` query hashes.
    """
    args = parse_args(argv)
    cfg = load_config(args.config)
    artifacts_dir = args.artifacts_dir or Path(cfg["paths"]["artifacts_dir"])
    output_dir = args.output_dir or Path(cfg["paths"]["benchmarks_dir"])

    hashes = load_corpus_hashes(artifacts_dir, cfg)
    indices = build_indices(args.indices, hashes, artifacts_dir, cfg)
    negative_pairs, duplicate_pairs = load_benchmark_pairs(artifacts_dir, output_dir, cfg)
    hasher = load_hasher(cfg)

    tau_1 = args.tau_1 if args.tau_1 is not None else int(cfg["mih"]["tau_1"])
    metrics, sweep_points, exact = run_evaluation(
        indices,
        hasher,
        negative_pairs,
        duplicate_pairs,
        cfg,
        output_dir,
        tau_1,
        args.tune_tau,
    )
    if sweep_points:
        tau_1 = metrics[0].tau_1
    _print_summary(metrics, sweep_points, tau_1, exact)
    if exact is False:
        sys.exit(1)


if __name__ == "__main__":
    main()
