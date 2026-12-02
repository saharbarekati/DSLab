"""Member 3: Online Query Phase pipeline (Figure 1, Bottom Half).

Loads the serialized MIH tables, raw `uint64` hash array, and image ID metadata
from `artifacts/` into RAM once at startup. For each query image I_q (e.g., a
modified copy), computes h_q (`np.uint64`), executes exact sub-linear MIH
Hamming radius search at threshold tau_1, and returns the small colliding
candidate set C_1 (|C_1| << N, pruning >99.99% of corpus D).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from src.core.interfaces import BaseHammingIndex, BaseHasher
from src.core.types import ImageRecord, QueryResult
from src.data.imagenet_loader import ImageNetLoader
from src.indexing.mih_index import MIHIndex


def _read_records_jsonl(input_path: Path) -> list[ImageRecord]:
    """Fallback JSONL reader matching the canonical `ImageRecord` schema."""
    records: list[ImageRecord] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            records.append(
                ImageRecord(
                    image_id=int(row["image_id"]),
                    path=Path(row["path"]),
                    synset_id=str(row["synset_id"]),
                    top_subtree=str(row["top_subtree"]),
                )
            )
    return records


class OnlineSearcher:
    """Loads Layer 1 index artifacts once into RAM and serves Hamming queries."""

    DEFAULT_METADATA_FILENAME = "image_records.jsonl"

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

        # O(1) candidate ID resolution without scanning records linearly
        self._is_dense_records = all(rec.image_id == i for i, rec in enumerate(records))
        self._record_by_id: dict[int, ImageRecord] = (
            {} if self._is_dense_records else {rec.image_id: rec for rec in records}
        )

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
        art_dir = Path(artifacts_dir)
        if not art_dir.exists():
            raise FileNotFoundError(f"Artifacts directory does not exist: {art_dir}")

        manifest_path = art_dir / MIHIndex.MANIFEST_FILENAME
        metadata_filename = cls.DEFAULT_METADATA_FILENAME
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            metadata_filename = str(manifest.get("metadata_file", metadata_filename))
            manifest_hash_method = manifest.get("hash_method")
            if manifest_hash_method is not None and manifest_hash_method != hasher.name:
                raise ValueError(
                    f"Hasher mismatch: artifacts were indexed with {manifest_hash_method!r}, "
                    f"but OnlineSearcher received hasher {hasher.name!r}."
                )

        # Load index tables + raw uint64 hashes into RAM once
        index = index_cls.load(art_dir)

        # Load ImageRecord metadata into RAM once
        metadata_path = art_dir / metadata_filename
        if not metadata_path.exists():
            raise FileNotFoundError(f"Corpus metadata file not found: {metadata_path}")

        try:
            records = ImageNetLoader.load_metadata(metadata_path)
        except NotImplementedError:
            records = _read_records_jsonl(metadata_path)

        if len(records) != index.size:
            raise ValueError(
                f"Artifact mismatch: loaded {len(records)} ImageRecords from {metadata_path}, "
                f"but index contains {index.size} hashes."
            )

        return cls(
            hasher=hasher,
            index=index,
            records=records,
            default_tau_1=default_tau_1,
        )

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
        threshold = self.default_tau_1 if tau_1 is None else tau_1
        query_hash = np.uint64(self.hasher.extract_hash(Path(query_image_path)))
        return self.index.query(query_hash, threshold)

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
        threshold = self.default_tau_1 if tau_1 is None else tau_1
        paths = [Path(p) for p in query_image_paths]
        if not paths:
            return []
        query_hashes = self.hasher.extract_batch(paths)
        return self.index.query_batch(query_hashes, threshold)

    def resolve_candidates(self, result: QueryResult) -> list[ImageRecord]:
        """Map `result.candidate_ids` back to their corpus `ImageRecord` metadata.

        Args:
            result: `QueryResult` returned by `search_image()`.

        Returns:
            Ordered list of `ImageRecord` objects corresponding to `result.candidate_ids`.

        Invariants:
            - `len(resolved) == len(result.candidate_ids)`.
        """
        resolved: list[ImageRecord] = []
        if self._is_dense_records:
            n = len(self.records)
            for cid in result.candidate_ids:
                if cid < 0 or cid >= n:
                    raise KeyError(f"Candidate image_id {cid} out of bounds [0, {n - 1}].")
                resolved.append(self.records[cid])
        else:
            for cid in result.candidate_ids:
                if cid not in self._record_by_id:
                    raise KeyError(f"Candidate image_id {cid} not found in loaded metadata.")
                resolved.append(self._record_by_id[cid])
        return resolved
