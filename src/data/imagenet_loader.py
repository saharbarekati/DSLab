"""Member 1: ImageNet corpus scan + WordNet subtree lookup."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Iterator

from src.core.types import ImageRecord

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})

# High-level WordNet branches used as top_subtree buckets, mapped to the
# readable labels the JSONL contract shows ("animal", "artifact", ...).
# A fixed depth below the root does not work: that node is "physical entity",
# which every ImageNet class is, collapsing the corpus into one bucket.
DEFAULT_SUBTREE_ROOTS: dict[str, str] = {
    "n00015388": "animal",
    "n00017222": "plant",
    "n00021939": "artifact",
    "n00021265": "food",
    "n07555863": "food",  # food.n.02: vegetables, mushroom
    "n00033020": "communication",  # street_sign, traffic_light
    "n00024264": "attribute",  # bubble
    "n00007846": "person",
    "n00019128": "natural_object",
    "n12992868": "fungus",
    "n09287968": "geological_formation",
    "n00523513": "sport",
    "n05220461": "body_part",
    "n00019613": "substance",
    "n00020090": "material",
    "n11408559": "natural_phenomenon",
    "n00027167": "location",
}

GENERIC_SUBTREE = "__generic__"


class ImageNetLoader:
    """Scans the corpus and resolves each synset to one WordNet subtree."""

    def __init__(self, imagenet_root, wordnet_hierarchy_path, subtree_roots=None) -> None:
        """Store the corpus root, the taxonomy file and the subtree buckets to use."""
        self.imagenet_root = Path(imagenet_root)
        self.wordnet_hierarchy_path = Path(wordnet_hierarchy_path)
        roots = subtree_roots if subtree_roots is not None else DEFAULT_SUBTREE_ROOTS
        # A plain set of synset IDs is allowed; each then labels its own bucket.
        self.subtree_roots: dict[str, str] = (
            dict(roots) if isinstance(roots, Mapping) else {r: r for r in roots}
        )
        self._root_ids = frozenset(self.subtree_roots)

    def load_wordnet_subtrees(self) -> dict[str, str]:
        """Map every synset to its nearest ancestor in `subtree_roots`."""
        if not self.wordnet_hierarchy_path.is_file():
            raise FileNotFoundError(f"WordNet hierarchy file not found: {self.wordnet_hierarchy_path}")

        parents: dict[str, list[str]] = {}
        synsets: set[str] = set()
        for line in self.wordnet_hierarchy_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                parents.setdefault(parts[1], []).append(parts[0])
                synsets.update(parts[:2])
        for kids in parents.values():
            kids.sort()

        spine = self._spine(parents)
        return {s: self._subtree_of(s, parents, spine) for s in sorted(synsets)}

    def _spine(self, parents: dict[str, list[str]]) -> frozenset[str]:
        """Every ancestor of every curated branch: too generic to be a bucket."""
        spine: set[str] = set()
        for root in self._root_ids:
            level = [root]
            while level:
                up = [p for n in level for p in parents.get(n, ()) if p not in spine]
                spine.update(up)
                level = up
        return frozenset(spine)

    def _subtree_of(self, synset: str, parents: dict[str, list[str]],
                    spine: frozenset[str]) -> str:
        """Label of the nearest curated branch above `synset`, else a non-generic ancestor."""
        if synset in self._root_ids:
            return self.subtree_roots[synset]

        level, seen = [synset], {synset}
        while level:
            up = [p for n in level for p in parents.get(n, ()) if p not in seen]
            seen.update(up)
            hits = self._root_ids.intersection(up)
            if hits:
                return self.subtree_roots[min(hits)]
            level = up

        # No curated branch above it: take the highest ancestor that is still
        # specific enough to be its own bucket, never one off the generic spine.
        best = None if synset in spine else synset
        node, guard = synset, {synset}
        while parents.get(node) and parents[node][0] not in guard:
            node = parents[node][0]
            guard.add(node)
            if node not in spine:
                best = node
        return best if best is not None else GENERIC_SUBTREE

    def scan_corpus(self, max_images: int | None = None) -> list[ImageRecord]:
        """Find images, sorted by relative path so image_id == list index."""
        if not self.imagenet_root.is_dir():
            raise FileNotFoundError(f"ImageNet root directory not found: {self.imagenet_root}")
        if max_images is not None and max_images <= 0:
            raise ValueError(f"max_images must be positive, got {max_images}")

        subtrees = self.load_wordnet_subtrees() if self.wordnet_hierarchy_path.is_file() else {}
        paths = sorted(
            (p for p in self.imagenet_root.rglob("*")
             if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file()),
            key=lambda p: p.relative_to(self.imagenet_root).as_posix(),
        )[:max_images]

        return [
            ImageRecord(
                image_id=i,
                path=p,
                synset_id=p.parent.name,
                top_subtree=subtrees.get(p.parent.name, p.parent.name),
            )
            for i, p in enumerate(paths)
        ]

    def iter_batches(self, records, batch_size: int = 4096) -> Iterator[list[ImageRecord]]:
        """Yield records in chunks; the chunks concatenate back to `records`."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        for i in range(0, len(records), batch_size):
            yield records[i : i + batch_size]

    def save_metadata(self, records, output_path) -> None:
        """Write one JSON object per record, in image_id order."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps({
                    "image_id": int(r.image_id),
                    "path": Path(r.path).as_posix(),
                    "synset_id": r.synset_id,
                    "top_subtree": r.top_subtree,
                }) + "\n")

    @staticmethod
    def load_metadata(input_path) -> list[ImageRecord]:
        """Read back exactly what save_metadata wrote."""
        input_path = Path(input_path)
        if not input_path.is_file():
            raise FileNotFoundError(f"Metadata file not found: {input_path}")
        return [
            ImageRecord(
                image_id=int(d["image_id"]),
                path=Path(d["path"]),
                synset_id=d["synset_id"],
                top_subtree=d["top_subtree"],
            )
            for d in (json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip())
        ]