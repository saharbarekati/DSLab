"""Member 3: Online Query Phase pipeline (Figure 1, Bottom Half).

Loads the serialized MIH tables, raw `uint64` hash array, and image ID metadata
from `artifacts/` into RAM once at startup. For each query image I_q (e.g., a
modified copy), computes h_q (`np.uint64`), executes exact sub-linear MIH
Hamming radius search at threshold tau_1, and returns the small colliding
candidate set C_1 (|C_1| << N, pruning >99.99% of corpus D).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from src.core.interfaces import BaseHammingIndex, BaseHasher
from src.core.types import ImageRecord, QueryResult


class OnlineSearcher:
    """Loads Layer 1 index artifacts once into RAM and serves Hamming queries."""

    def __init__(
        self,
        hasher: BaseHasher,
        index: BaseHammingIndex,
        records: list[ImageRecord],
        default_tau_1: int = 10,
    ) -> None:
        """Initialize an in-memory online searcher from loaded components.

        Args:
            hasher: Same 64-bit `BaseHasher` used during the Offline Indexing Phase.
            index: Pre-loaded `BaseHammingIndex` (e.g., `MIHIndex`) resident in RAM.
            records: Corpus `ImageRecord` metadata aligned with `image_id`.
            default_tau_1: Default Hamming distance threshold `tau_1` (paper default: 10).
        """
        self.hasher = hasher
        self.index = index
        self.records = records
        self.default_tau_1 = default_tau_1

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: Path,
        hasher: BaseHasher,
        index_cls: type[BaseHammingIndex],
        default_tau_1: int = 10,
    ) -> OnlineSearcher:
        """Load serialized MIH tables, `uint64` hashes, and metadata from disk once.

        Args:
            artifacts_dir: Directory written by `OfflineIndexer.run()`.
            hasher: 64-bit perceptual hasher matching the offline index manifest.
            index_cls: Concrete `BaseHammingIndex` class (e.g., `MIHIndex`) to load.
            default_tau_1: Default Layer 1 Hamming threshold `tau_1`.

        Returns:
            Initialized `OnlineSearcher` with all index tables resident in RAM.

        Invariants:
            - Validates `len(records) == index.size`.
            - Disk I/O occurs strictly here at startup, never during `search_image()`.
        """
        raise NotImplementedError("Assigned to Member 3")

    def search_image(
        self,
        query_image_path: Path,
        tau_1: int | None = None,
    ) -> QueryResult:
        """Hash a single query image I_q and retrieve candidate set C_1.

        Args:
            query_image_path: Path to query image I_q on disk.
            tau_1: Optional override for Hamming threshold (defaults to `self.default_tau_1`).

        Returns:
            `QueryResult` holding `query_hash`, colliding `candidate_ids` (C_1),
            exact Hamming `distances`, and latency telemetry.

        Invariants:
            - All returned candidates satisfy `d_H(h_q, h_i) <= tau_1`.
        """
        raise NotImplementedError("Assigned to Member 3")

    def search_batch(
        self,
        query_image_paths: Sequence[Path],
        tau_1: int | None = None,
    ) -> list[QueryResult]:
        """Hash and retrieve Layer 1 candidate sets C_1 for a batch of Q query images.

        Args:
            query_image_paths: Sequence of Q query image paths.
            tau_1: Optional override for Hamming threshold.

        Returns:
            List of Q `QueryResult` objects aligned with `query_image_paths`.

        Invariants:
            - `len(results) == len(query_image_paths)`.
        """
        raise NotImplementedError("Assigned to Member 3")

    def resolve_candidates(self, result: QueryResult) -> list[ImageRecord]:
        """Map `result.candidate_ids` back to their corpus `ImageRecord` metadata.

        Args:
            result: `QueryResult` returned by `search_image()`.

        Returns:
            Ordered list of `ImageRecord` objects corresponding to `result.candidate_ids`.

        Invariants:
            - `len(resolved) == len(result.candidate_ids)`.
        """
        raise NotImplementedError("Assigned to Member 3")
