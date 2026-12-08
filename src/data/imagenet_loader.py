"""Member 1: ImageNet corpus ingestion and WordNet synset/subtree lookup.

Responsible for scanning the ImageNet directory hierarchy (N > 10^6 images),
assigning dense integer IDs [0, N - 1], and mapping each synset to its
high-level WordNet subtree for disjoint negative sampling.
"""

from __future__ import annotations

import json
import re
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
        """Parse the WordNet hierarchy and map each synset ID to a top-level subtree."""
        if not self.wordnet_hierarchy_path.exists():
            raise FileNotFoundError(f"WordNet hierarchy not found: {self.wordnet_hierarchy_path}")

        direct: dict[str, str] = {}
        children: dict[str, set[str]] = {}
        parents: dict[str, set[str]] = {}

        synset_re = re.compile(r"n\d{8}")
        for raw_line in self.wordnet_hierarchy_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            if ":" in line:
                left, right = line.split(":", 1)
                synsets = synset_re.findall(left)
                if synsets:
                    label = right.strip().split()[0] if right.strip() else ""
                    if label:
                        direct[synsets[0]] = label
                    continue

            tokens = line.replace("\t", " ").replace("->", " ").split()
            synsets = [token for token in tokens if synset_re.fullmatch(token)]
            if len(synsets) >= 2:
                child, parent = synsets[0], synsets[1]
                children.setdefault(parent, set()).add(child)
                parents.setdefault(child, set()).add(parent)
            elif len(synsets) == 1:
                remaining = [token for token in tokens if not synset_re.fullmatch(token)]
                if remaining:
                    direct[synsets[0]] = remaining[0]

        # Edges imply top-level roots. Propagate each root downward.
        mapped = dict(direct)
        all_nodes = set(parents)
        all_nodes.update(children)
        all_nodes.update({node for node in parents.values() for node in node})
        all_nodes.update({node for node in children.values() for node in node})

        roots = [node for node in all_nodes if node not in parents]
        for root in roots:
            stack = [(root, root)]
            while stack:
                node, label = stack.pop()
                mapped.setdefault(node, direct.get(node, label))
                for child in children.get(node, ()):
                    stack.append((child, direct.get(node, label)))

        # Explicit direct labels are authoritative.
        mapped.update(direct)
        return mapped

    def scan_corpus(self, max_images: int | None = None) -> list[ImageRecord]:
        """Discover images deterministically and assign dense corpus IDs."""
        if max_images is not None and max_images < 0:
            raise ValueError("max_images must be >= 0")
        if not self.imagenet_root.exists():
            raise FileNotFoundError(f"ImageNet corpus not found: {self.imagenet_root}")

        subtrees = self.load_wordnet_subtrees() if self.wordnet_hierarchy_path.exists() else {}
        image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
        paths = sorted(
            (
                path for path in self.imagenet_root.rglob("*")
                if path.is_file() and path.suffix.lower() in image_suffixes
            ),
            key=lambda path: str(path).replace("\\", "/"),
        )
        if max_images is not None:
            paths = paths[:max_images]

        records: list[ImageRecord] = []
        for image_id, path in enumerate(paths):
            synset_id = path.parent.name
            top_subtree = subtrees.get(synset_id, synset_id)
            records.append(ImageRecord(
                image_id=image_id,
                path=path,
                synset_id=synset_id,
                top_subtree=top_subtree,
            ))
        return records

    def iter_batches(
        self,
        records: list[ImageRecord],
        batch_size: int = 4096,
    ) -> Iterator[list[ImageRecord]]:
        """Yield contiguous record batches in exact original order."""
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        for start in range(0, len(records), batch_size):
            yield records[start:start + batch_size]

    def save_metadata(self, records: list[ImageRecord], output_path: Path) -> None:
        """Write canonical four-key JSONL corpus metadata."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        for expected_id, record in enumerate(records):
            if record.image_id != expected_id:
                raise ValueError("records must have dense image_id values starting at 0")
            if not isinstance(record.path, Path):
                raise TypeError("record.path must be a pathlib.Path")

        with output_path.open("w", encoding="utf-8") as handle:
            for record in records:
                row = {
                    "image_id": int(record.image_id),
                    "path": str(record.path),
                    "synset_id": str(record.synset_id),
                    "top_subtree": str(record.top_subtree),
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    @staticmethod
    def load_metadata(input_path: Path) -> list[ImageRecord]:
        """Load canonical JSONL metadata in dense image_id order."""
        if not input_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {input_path}")

        rows: list[dict[str, object]] = []
        with input_path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                if not raw_line.strip():
                    continue
                try:
                    row = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {input_path}:{line_number}") from exc
                rows.append(row)

        rows.sort(key=lambda row: int(row["image_id"]))
        records: list[ImageRecord] = []
        for expected_id, row in enumerate(rows):
            image_id = int(row["image_id"])
            if image_id != expected_id:
                raise ValueError("metadata image_id values must be dense and start at 0")
            records.append(ImageRecord(
                image_id=image_id,
                path=Path(str(row["path"])),
                synset_id=str(row["synset_id"]),
                top_subtree=str(row["top_subtree"]),
            ))
        return records
