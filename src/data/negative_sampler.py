"""Member 1: True Negative Benchmark - 100k pairs from distinct WordNet subtrees."""

from __future__ import annotations

import json
import random
from pathlib import Path

from src.core.types import ImagePair, ImageRecord


class NegativeSampler:
    """Samples guaranteed non-duplicate pairs for the FPR benchmark."""

    def __init__(self, random_seed: int = 42) -> None:
        """Fix the RNG seed so the sampled manifest is reproducible."""
        self.random_seed = random_seed

    def sample_distinct_subtree_pairs(self, records, num_pairs: int = 100_000) -> list[ImagePair]:
        """Pairs whose two images come from different top_subtree buckets."""
        if num_pairs <= 0:
            raise ValueError(f"num_pairs must be positive, got {num_pairs}")

        groups: dict[str, list[ImageRecord]] = {}
        for r in records:
            groups.setdefault(r.top_subtree, []).append(r)
        if len(groups) < 2:
            raise ValueError(
                "At least two distinct top_subtree groups are required for "
                f"negative sampling, found {len(groups)}"
            )

        names = sorted(groups)
        sizes = [len(groups[n]) for n in names]
        total = sum(sizes)
        capacity = (total * (total - 1) - sum(n * (n - 1) for n in sizes)) // 2
        if num_pairs > capacity:
            raise ValueError(
                f"Requested {num_pairs} distinct-subtree pairs but the corpus only "
                f"admits {capacity} unique cross-subtree pairs"
            )

        rng = random.Random(self.random_seed)
        seen: set[tuple[int, int]] = set()
        pairs: list[ImagePair] = []
        budget = max(100_000, num_pairs * 100)

        while len(pairs) < num_pairs:
            budget -= 1
            if budget < 0:
                raise ValueError(
                    f"Ran out of sampling attempts after {len(pairs)}/{num_pairs} pairs"
                )
            a, b = rng.choices(names, weights=sizes, k=2)
            if a == b:
                continue
            u, v = rng.choice(groups[a]), rng.choice(groups[b])
            lo, hi = (u, v) if u.image_id < v.image_id else (v, u)
            if (lo.image_id, hi.image_id) in seen:
                continue
            seen.add((lo.image_id, hi.image_id))
            pairs.append(ImagePair(
                query_id=lo.image_id,
                target_id=hi.image_id,
                query_path=lo.path,
                target_path=hi.path,
                is_duplicate=False,
                attack=None,
            ))
        return pairs

    def save_pairs(self, pairs, output_path) -> None:
        """Write the manifest, one JSON object per pair, order preserved."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            for p in pairs:
                fh.write(json.dumps({
                    "query_id": int(p.query_id),
                    "target_id": int(p.target_id),
                    "query_path": Path(p.query_path).as_posix(),
                    "target_path": Path(p.target_path).as_posix(),
                    "is_duplicate": bool(p.is_duplicate),
                    "attack": None,
                }) + "\n")

    @staticmethod
    def load_pairs(input_path) -> list[ImagePair]:
        """Read back the manifest; refuses anything labelled as a duplicate."""
        input_path = Path(input_path)
        if not input_path.is_file():
            raise FileNotFoundError(f"Negative pairs manifest not found: {input_path}")

        pairs: list[ImagePair] = []
        for i, line in enumerate(input_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("is_duplicate"):
                raise ValueError(
                    f"{input_path}:{i} is labelled is_duplicate=True; "
                    "the true-negative manifest must contain negatives only"
                )
            pairs.append(ImagePair(
                query_id=int(d["query_id"]),
                target_id=int(d["target_id"]),
                query_path=Path(d["query_path"]),
                target_path=Path(d["target_path"]),
                is_duplicate=False,
                attack=None,
            ))
        return pairs
