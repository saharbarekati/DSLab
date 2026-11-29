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
        """Sample `num_pairs` pairs whose endpoints belong to distinct WordNet subtrees.

        Args:
            records: Full list of indexed corpus `ImageRecord` entries.
            num_pairs: Number of negative pairs to generate (default: 100,000).

        Returns:
            List of `ImagePair` instances with `is_duplicate=False` and `attack=None`.

        Invariants:
            - `len(pairs) == num_pairs`.
            - For every pair `(u, v)`, `u.image_id != v.image_id` and
              `u.top_subtree != v.top_subtree`.
            - No duplicate unordered pair `{u.image_id, v.image_id}` is emitted.
        """
        raise NotImplementedError("Assigned to Member 1")

    def save_pairs(self, pairs: list[ImagePair], output_path: Path) -> None:
        """Persist sampled negative pairs manifest to disk for repeatable evaluation.

        Args:
            pairs: List of negative `ImagePair` objects.
            output_path: Destination manifest file path.

        Invariants:
            - Serialized manifest preserves exact `(query_id, target_id)` ordering.
        """
        raise NotImplementedError("Assigned to Member 1")

    @staticmethod
    def load_pairs(input_path: Path) -> list[ImagePair]:
        """Load a previously serialized negative pairs manifest from disk.

        Args:
            input_path: Path to saved negative pairs manifest.

        Returns:
            List of `ImagePair` entries with `is_duplicate=False`.

        Invariants:
            - Every loaded pair has `is_duplicate is False` and `attack is None`.
        """
        raise NotImplementedError("Assigned to Member 1")
