"""Member 1: ImageNet corpus ingestion and WordNet synset/subtree lookup.

Responsible for scanning the ImageNet directory hierarchy (N > 10^6 images),
assigning dense integer IDs [0, N - 1], and mapping each synset to its
high-level WordNet subtree for disjoint negative sampling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from src.core.types import ImageRecord


class ImageNetLoader:
    """Ingests the ImageNet image corpus and resolves WordNet taxonomy metadata."""

    def __init__(self, imagenet_root: Path, wordnet_hierarchy_path: Path) -> None:
        """Store corpus root and WordNet hierarchy paths.

        Args:
            imagenet_root: Root directory containing synset subdirectories.
            wordnet_hierarchy_path: Path to WordNet is-a / synset taxonomy file.
        """
        self.imagenet_root = imagenet_root
        self.wordnet_hierarchy_path = wordnet_hierarchy_path

    def load_wordnet_subtrees(self) -> dict[str, str]:
        """Parse the WordNet hierarchy and map each synset ID to a top-level subtree.

        Returns:
            Dictionary mapping `synset_id` (e.g., 'n02084071') to its disjoint
            high-level `top_subtree` label.

        Invariants:
            - Every synset present in the corpus maps to exactly one `top_subtree`.
            - Distinct `top_subtree` labels share no semantic ancestor beneath root.
        """
        raise NotImplementedError("Assigned to Member 1")

    def scan_corpus(self, max_images: int | None = None) -> list[ImageRecord]:
        """Discover image files under `imagenet_root` and build `ImageRecord` entries.

        Args:
            max_images: Optional cap for development/smoke runs; None loads full corpus.

        Returns:
            Deterministic list of N `ImageRecord` objects sorted by canonical path.

        Invariants:
            - `records[i].image_id == i` for all `i in range(len(records))`.
            - All paths point to existing readable image files.
        """
        raise NotImplementedError("Assigned to Member 1")

    def iter_batches(
        self,
        records: list[ImageRecord],
        batch_size: int = 4096,
    ) -> Iterator[list[ImageRecord]]:
        """Yield fixed-size chunks of `ImageRecord` objects for offline ingestion.

        Args:
            records: Ordered corpus records.
            batch_size: Maximum number of records per yielded batch (> 0).

        Yields:
            Consecutive slices of `records` preserving original `image_id` order.

        Invariants:
            - Concatenation of yielded batches equals `records` exactly.
        """
        raise NotImplementedError("Assigned to Member 1")

    def save_metadata(self, records: list[ImageRecord], output_path: Path) -> None:
        """Serialize corpus `ImageRecord` metadata to disk (e.g., JSONL).

        Args:
            records: Ordered list of corpus records.
            output_path: Destination file path inside `artifacts/`.

        Invariants:
            - Row `i` in the serialized file corresponds to `image_id == i`.
        """
        raise NotImplementedError("Assigned to Member 1")

    @staticmethod
    def load_metadata(input_path: Path) -> list[ImageRecord]:
        """Load serialized `ImageRecord` metadata from disk.

        Args:
            input_path: Path to previously written metadata file.

        Returns:
            List of `ImageRecord` objects in dense `image_id` order.

        Invariants:
            - Round-trip `load_metadata(save_metadata(records)) == records`.
        """
        raise NotImplementedError("Assigned to Member 1")
