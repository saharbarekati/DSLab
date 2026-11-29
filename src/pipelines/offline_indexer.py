"""Member 3: End-to-end Offline Indexing Phase pipeline (Figure 1, Top Half).

Orchestrates:
    1. Corpus ingestion D (N > 10^6 images) via `ImageNetLoader` (Member 1).
    2. 64-bit perceptual hash extraction (`np.uint64`) via `BaseHasher` (Member 2).
    3. Multi-Index Hashing table construction (m=4, s=16 CSR) via `MIHIndex` (Member 3).
    4. Serialization of raw `uint64` hashes, image metadata, and MIH tables to `artifacts/`.
"""

from __future__ import annotations

from pathlib import Path

from src.core.interfaces import BaseHammingIndex, BaseHasher
from src.core.types import IndexArtifactPaths
from src.data.imagenet_loader import ImageNetLoader


class OfflineIndexer:
    """Builds and serializes Layer 1 offline artifacts to disk."""

    def __init__(
        self,
        loader: ImageNetLoader,
        hasher: BaseHasher,
        index: BaseHammingIndex,
        artifacts_dir: Path,
        batch_size: int = 4096,
        num_workers: int | None = None,
    ) -> None:
        """Bind offline phase components and artifact output directory.

        Args:
            loader: Corpus loader yielding `ImageRecord` entries.
            hasher: 64-bit perceptual hash extractor implementing `BaseHasher`.
            index: Layer 1 Hamming index (typically `MIHIndex`) implementing `BaseHammingIndex`.
            artifacts_dir: Target directory for serialized disk artifacts (`artifacts/`).
            batch_size: Batch size for streaming hash extraction.
            num_workers: Parallel worker count for hash extraction.
        """
        self.loader = loader
        self.hasher = hasher
        self.index = index
        self.artifacts_dir = artifacts_dir
        self.batch_size = batch_size
        self.num_workers = num_workers

    def run(self, max_images: int | None = None) -> IndexArtifactPaths:
        """Execute the full Offline Indexing Phase and persist artifacts to disk.

        Args:
            max_images: Optional image cap for small-scale smoke runs; None indexes all N images.

        Returns:
            `IndexArtifactPaths` referencing the written hash array, metadata,
            MIH CSR tables, and index manifest in `self.artifacts_dir`.

        Invariants:
            - Produces contiguous `uint64` hash array aligned with saved `ImageRecord` metadata.
            - Serializes all 4 MIH tables so the Online Phase needs zero re-indexing.
        """
        raise NotImplementedError("Assigned to Member 3")
