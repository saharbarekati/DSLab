"""Member 3: End-to-end Offline Indexing Phase pipeline (Figure 1, Top Half).

Orchestrates:
    1. Corpus ingestion D (N > 10^6 images) via `ImageNetLoader` (Member 1).
    2. 64-bit ISCC perceptual hash extraction (`np.uint64`) via `BaseHasher` (Member 2).
    3. Multi-Index Hashing table construction (m=4, s=16 CSR) via `MIHIndex` (Member 3).
    4. Serialization of raw `uint64` hashes, image metadata, and MIH tables to `artifacts/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.core.interfaces import BaseHammingIndex, BaseHasher
from src.core.types import ImageRecord, IndexArtifactPaths
from src.data.imagenet_loader import ImageNetLoader
from src.indexing.mih_index import MIHIndex


def _write_records_jsonl(records: list[ImageRecord], output_path: Path) -> None:
    """Fallback JSONL writer matching the canonical `ImageRecord` schema."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            payload = {
                "image_id": int(rec.image_id),
                "path": str(rec.path),
                "synset_id": rec.synset_id,
                "top_subtree": rec.top_subtree,
            }
            fh.write(json.dumps(payload) + "\n")


class OfflineIndexer:
    """Builds and serializes Layer 1 offline artifacts to disk."""

    METADATA_FILENAME = "image_records.jsonl"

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
            batch_size: Batch size for streaming hash extraction (> 0).
            num_workers: Parallel worker count for hash extraction.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.loader = loader
        self.hasher = hasher
        self.index = index
        self.artifacts_dir = Path(artifacts_dir)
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
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        # 1. Ingest corpus metadata (Member 1)
        records = self.loader.scan_corpus(max_images=max_images)
        n = len(records)

        # 2. Extract 64-bit perceptual hashes in streaming batches (Member 2)
        hashes = np.empty(n, dtype=np.uint64)
        offset = 0
        if n > 0:
            for batch in self.loader.iter_batches(records, batch_size=self.batch_size):
                batch_paths = [rec.path for rec in batch]
                batch_hashes = self.hasher.extract_batch(
                    batch_paths,
                    num_workers=self.num_workers,
                )
                if (
                    not isinstance(batch_hashes, np.ndarray)
                    or batch_hashes.ndim != 1
                    or batch_hashes.dtype != np.uint64
                    or batch_hashes.shape[0] != len(batch)
                ):
                    raise ValueError(
                        f"Hasher {self.hasher.name!r} violated contract: expected 1-D uint64 "
                        f"array of length {len(batch)}, got shape={getattr(batch_hashes, 'shape', None)}, "
                        f"dtype={getattr(batch_hashes, 'dtype', None)}"
                    )
                end = offset + len(batch)
                hashes[offset:end] = batch_hashes
                offset = end

        if offset != n:
            raise RuntimeError(
                f"Batch iteration yielded {offset} records, expected {n}."
            )

        # 3. Build Layer 1 Hamming index (Member 3)
        image_ids = [rec.image_id for rec in records]
        self.index.build(hashes, image_ids=image_ids)

        # 4. Serialize index tables, raw uint64 hashes, metadata, and manifest
        self.index.save(self.artifacts_dir)

        hashes_path = self.artifacts_dir / MIHIndex.HASHES_FILENAME
        tables_path = self.artifacts_dir / MIHIndex.TABLES_FILENAME
        metadata_path = self.artifacts_dir / self.METADATA_FILENAME
        manifest_path = self.artifacts_dir / MIHIndex.MANIFEST_FILENAME

        # Ensure raw uint64 hash array is always present even for non-MIH BaseHammingIndex backends
        if not hashes_path.exists():
            np.save(hashes_path, hashes)

        try:
            self.loader.save_metadata(records, metadata_path)
        except NotImplementedError:
            _write_records_jsonl(records, metadata_path)

        # Merge pipeline-level metadata into index_manifest.json
        manifest: dict[str, object] = {}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        manifest.update(
            {
                "index_name": self.index.name,
                "hash_method": self.hasher.name,
                "q": self.hasher.num_bits,
                "corpus_size": n,
                "hashes_file": hashes_path.name,
                "metadata_file": metadata_path.name,
                "mih_tables_file": tables_path.name,
            }
        )
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return IndexArtifactPaths(
            artifacts_dir=self.artifacts_dir,
            hashes_path=hashes_path,
            metadata_path=metadata_path,
            mih_tables_path=tables_path,
            manifest_path=manifest_path,
        )
