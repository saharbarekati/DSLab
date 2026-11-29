"""Shared data contracts and strict type definitions for Layer 1 MIH.

Owned jointly by all 4 team members. Treat changes to this module as breaking
contract changes and coordinate across the team before modifying fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Strict Numeric Type Aliases
# ---------------------------------------------------------------------------

#: Scalar 64-bit perceptual hash code (q = 64 bits).
Hash64: TypeAlias = np.uint64

#: Contiguous 1-D array of N 64-bit perceptual hash codes, shape (N,), dtype=np.uint64.
HashArray: TypeAlias = NDArray[np.uint64]

#: Contiguous 1-D array of internal integer image IDs, shape (N,), dtype=np.int64.
IdArray: TypeAlias = NDArray[np.int64]

#: Supported synthetic infringement attack categories (Section 5).
AttackType: TypeAlias = Literal[
    "crop_10",
    "crop_25",
    "crop_50",
    "jpeg_q30",
    "stretch_minus15",
    "stretch_plus15",
]


# ---------------------------------------------------------------------------
# Corpus & Benchmark Records (Member 1 -> Members 2, 3, 4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ImageRecord:
    """Metadata record for a single image in corpus D (N > 10^6).

    Invariants:
        - `image_id` is a dense, unique non-negative integer in [0, N - 1]
          matching the row index in the serialized `HashArray`.
        - `synset_id` is a valid WordNet synset offset (e.g., 'n02084071').
        - `top_subtree` identifies the high-level WordNet subtree used to
          guarantee semantic disjointness in the True Negative Benchmark.
    """

    image_id: int
    path: Path
    synset_id: str
    top_subtree: str


@dataclass(frozen=True, slots=True)
class AttackSpec:
    """Specification of a single synthetic infringement transformation.

    Attributes:
        attack_type: Canonical attack identifier (crop, JPEG Q=30, stretch ±15%).
        crop_fraction: Area/border fraction cropped in (0.0, 1.0), if applicable.
        jpeg_quality: JPEG compression quality factor (e.g., 30), if applicable.
        stretch_ratio: Aspect-ratio scale multiplier (e.g., 0.85 or 1.15), if applicable.
    """

    attack_type: AttackType
    crop_fraction: float | None = None
    jpeg_quality: int | None = None
    stretch_ratio: float | None = None


@dataclass(frozen=True, slots=True)
class ImagePair:
    """Labeled image pair for True Negative (FPR) or Synthetic Duplicate (FNR) tests.

    Attributes:
        query_id: Integer ID of the query image (or source image for synthetic pairs).
        target_id: Integer ID of the reference image in corpus D.
        query_path: Filesystem path to the query image (e.g., attacked copy).
        target_path: Filesystem path to the original corpus image.
        is_duplicate: True for synthetic infringement pairs; False for distinct-subtree negatives.
        attack: Applied `AttackSpec` when `is_duplicate` is True; None otherwise.
    """

    query_id: int
    target_id: int
    query_path: Path
    target_path: Path
    is_duplicate: bool
    attack: AttackSpec | None = None


# ---------------------------------------------------------------------------
# MIH Storage & Query Contracts (Member 3 -> Member 4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MIHTableCSR:
    """Flat Compressed Sparse Row (CSR) direct-address table for one MIH substring.

    Designed for zero Python-object overhead at N > 10^6:
        - For substring width s = 16, there are B = 2^16 = 65,536 buckets.
        - Bucket `b` contains `image_ids[offsets[b] : offsets[b + 1]]`.

    Invariants:
        - `table_idx` in [0, m - 1].
        - `offsets.shape == (2**s + 1,)` and `offsets.dtype in (np.uint32, np.int64)`.
        - `offsets[0] == 0` and `offsets[-1] == len(image_ids)`.
        - `image_ids.ndim == 1` and `image_ids.dtype in (np.uint32, np.int64)`.
    """

    table_idx: int
    bit_offset: int
    bit_width: int
    offsets: NDArray[np.int64]
    image_ids: NDArray[np.uint32]


@dataclass(frozen=True, slots=True)
class IndexArtifactPaths:
    """Canonical disk artifact paths bridging the Offline and Online phases."""

    artifacts_dir: Path
    hashes_path: Path
    metadata_path: Path
    mih_tables_path: Path
    manifest_path: Path


@dataclass(frozen=True, slots=True)
class QueryResult:
    """Output of a single Layer 1 Hamming radius search for query image I_q.

    Attributes:
        query_hash: Computed 64-bit perceptual hash h_q (`np.uint64`).
        tau_1: Hamming distance threshold used for exact verification.
        candidate_ids: Colliding candidate image IDs C_1 with d_H(h_q, h_i) <= tau_1.
        distances: Corresponding exact 64-bit Hamming distances for each ID in `candidate_ids`.
        num_buckets_probed: Total MIH buckets visited across all m tables.
        num_candidates_verified: Number of deduplicated candidates verified via XOR+popcount.
        latency_ms: Wall-clock CPU query latency in milliseconds.
    """

    query_hash: Hash64
    tau_1: int
    candidate_ids: list[int]
    distances: list[int]
    num_buckets_probed: int = 0
    num_candidates_verified: int = 0
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Evaluation & Threshold Calibration Metrics (Member 4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BenchmarkMetrics:
    """Empirical evaluation metrics reported in Section 6 of the paper.

    Attributes:
        index_name: Identifier of the evaluated index (e.g., 'mih', 'linear_scan', 'lsh', 'hnsw').
        hash_method: Identifier of the 64-bit hash extractor (e.g., 'dct_iscc').
        corpus_size: Total indexed corpus size N.
        tau_1: Hamming distance threshold evaluated.
        candidate_reduction_factor: Mean CRF = N / max(|C_1|, 1) (target: prune >99.99%).
        mean_candidate_set_size: Average |C_1| returned per query.
        precision: Fraction of returned candidates that are true duplicates.
        recall: Fraction of true duplicates retrieved in C_1.
        fpr: False Positive Rate on 100k distinct-subtree negative pairs (target < 0.001%).
        fnr: False Negative Rate on 5k synthetic infringement pairs (target < 2%).
        mean_latency_ms: Mean CPU query latency in ms/query.
        p95_latency_ms: 95th-percentile CPU query latency in ms/query.
        ram_footprint_mb: Resident RAM footprint of the loaded index in megabytes.
        per_attack_fnr: Breakdown of FNR by synthetic attack type.
    """

    index_name: str
    hash_method: str
    corpus_size: int
    tau_1: int
    candidate_reduction_factor: float
    mean_candidate_set_size: float
    precision: float
    recall: float
    fpr: float
    fnr: float
    mean_latency_ms: float
    p95_latency_ms: float
    ram_footprint_mb: float
    per_attack_fnr: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ThresholdSweepPoint:
    """Single operating point recorded during tau_1 threshold calibration."""

    tau_1: int
    fpr: float
    fnr: float
    precision: float
    recall: float
    candidate_reduction_factor: float
    mean_latency_ms: float
