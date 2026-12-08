"""Member 1: True Negative Benchmark sampler (100,000 distinct WordNet subtree pairs).

Generates guaranteed non-duplicate image pairs drawn from completely distinct
WordNet subtrees to measure Layer 1 False Positive Rate (FPR target < 0.001%).
"""

from __future__ import annotations

from pathlib import Path

from src.core.types import ImagePair, ImageRecord


class NegativeSampler:
    """Samples semantically disjoint image pairs for FPR evaluation."""

    def __init__(self, random_seed: int = 42) -> None:
        """Configure deterministic RNG seed for reproducible pair sampling.

        Args:
            random_seed: Seed for pseudo-random pair generation.
        """
        self.random_seed = random_seed

    def sample_distinct_subtree_pairs(
        self,
        records: list[ImageRecord],
        num_pairs: int = 100_000,
    ) -> list[ImagePair]:
        """Sample unique pairs whose endpoints have distinct top-level subtrees."""
        if num_pairs < 0:
            raise ValueError("num_pairs must be >= 0")
        if num_pairs == 0:
            return []

        by_subtree: dict[str, list[ImageRecord]] = {}
        for record in records:
            by_subtree.setdefault(record.top_subtree, []).append(record)

        subtrees = sorted(by_subtree)
        candidates: list[tuple[ImageRecord, ImageRecord]] = []
        seen: set[frozenset[int]] = set()
        for left_index, left_subtree in enumerate(subtrees):
            for right_subtree in subtrees[left_index + 1:]:
                for left in by_subtree[left_subtree]:
                    for right in by_subtree[right_subtree]:
                        key = frozenset((left.image_id, right.image_id))
                        if left.image_id == right.image_id or key in seen:
                            continue
                        seen.add(key)
                        candidates.append((left, right))
                        if len(candidates) >= num_pairs:
                            break
                    if len(candidates) >= num_pairs:
                        break
                if len(candidates) >= num_pairs:
                    break

        if len(candidates) < num_pairs:
            raise ValueError(
                f"Cannot sample {num_pairs} distinct-subtree pairs from {len(records)} records"
            )

        rng = random.Random(self.random_seed)
        rng.shuffle(candidates)

        pairs: list[ImagePair] = []
        for query, target in candidates:
            pairs.append(ImagePair(
                query_id=query.image_id,
                target_id=target.image_id,
                query_path=query.path,
                target_path=target.path,
                is_duplicate=False,
                attack=None,
            ))
        return pairs

    def save_pairs(self, pairs: list[ImagePair], output_path: Path) -> None:
        """Serialize pairs as JSONL with the frozen ImagePair fields."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for pair in pairs:
                if pair.is_duplicate:
                    raise ValueError("NegativeSampler can only save negative pairs")
                if pair.attack is not None:
                    raise ValueError("Negative pair attack must be None")
                row = {
                    "query_id": int(pair.query_id),
                    "target_id": int(pair.target_id),
                    "query_path": str(pair.query_path),
                    "target_path": str(pair.target_path),
                    "is_duplicate": False,
                    "attack": None,
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    @staticmethod
    def load_pairs(input_path: Path) -> list[ImagePair]:
        """Load negative pairs and enforce duplicate/attack invariants."""
        if not input_path.exists():
            raise FileNotFoundError(f"Negative pairs file not found: {input_path}")

        pairs: list[ImagePair] = []
        with input_path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                if not raw_line.strip():
                    continue
                try:
                    row = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {input_path}:{line_number}") from exc

                if bool(row.get("is_duplicate")):
                    raise ValueError("Loaded pair must be a negative pair")
                if row.get("attack") is not None:
                    raise ValueError("Negative pair attack must be None")

                pairs.append(ImagePair(
                    query_id=int(row["query_id"]),
                    target_id=int(row["target_id"]),
                    query_path=Path(str(row["query_path"])),
                    target_path=Path(str(row["target_path"])),
                    is_duplicate=False,
                    attack=None,
                ))
        return pairs

import itertools
import json
import random
