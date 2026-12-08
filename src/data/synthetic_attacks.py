"""Member 1: Synthetic Infringement Benchmark generator (5,000 modified duplicates).

Applies realistic visual distortions to sampled ImageNet originals:
    - Bounding-box crops: 10%, 25%, 50%
    - Lossy JPEG compression: Q = 30
    - Aspect-ratio stretching: -15% (0.85x) and +15% (1.15x)

Used to measure Layer 1 False Negative Rate (FNR target < 2%).
"""

from __future__ import annotations

from pathlib import Path

from src.core.types import AttackSpec, ImagePair, ImageRecord


class SyntheticAttackGenerator:
    """Generates modified duplicate query images for FNR and recall benchmarks."""

    def __init__(
        self,
        output_dir: Path,
        crop_fractions: list[float] | None = None,
        jpeg_quality: int = 30,
        aspect_stretch_ratios: list[float] | None = None,
        random_seed: int = 42,
    ) -> None:
        """Configure synthetic distortion parameters and output directory.

        Args:
            output_dir: Directory where distorted query images will be saved.
            crop_fractions: Bounding-box crop fractions (default: [0.10, 0.25, 0.50]).
            jpeg_quality: JPEG compression quality factor (default: 30).
            aspect_stretch_ratios: Aspect-ratio multipliers (default: [0.85, 1.15]).
            random_seed: Seed for deterministic image sampling and attack selection.
        """
        self.output_dir = output_dir
        self.crop_fractions = crop_fractions if crop_fractions is not None else [0.10, 0.25, 0.50]
        self.jpeg_quality = jpeg_quality
        self.aspect_stretch_ratios = (
            aspect_stretch_ratios if aspect_stretch_ratios is not None else [0.85, 1.15]
        )
        self.random_seed = random_seed

    def apply_crop(self, image_path: Path, crop_fraction: float, output_path: Path) -> Path:
        """Apply a bounding-box crop removing `crop_fraction` (10%, 25%, or 50%).

        Args:
            image_path: Path to source corpus image.
            crop_fraction: Fraction to crop in (0.0, 1.0).
            output_path: Destination file path for the cropped image.

        Returns:
            Path to the written cropped image file.

        Invariants:
            - Output image is non-empty and strictly smaller than input dimensions.
        """
        raise NotImplementedError("Assigned to Member 1")

    def apply_jpeg_compression(
        self,
        image_path: Path,
        quality: int,
        output_path: Path,
    ) -> Path:
        """Re-encode `image_path` as lossy JPEG at the specified quality (e.g., Q=30).

        Args:
            image_path: Path to source corpus image.
            quality: JPEG quality integer in [1, 95] (paper benchmark uses 30).
            output_path: Destination file path for the compressed JPEG image.

        Returns:
            Path to the written JPEG image file.

        Invariants:
            - Output image preserves original `(width, height)` pixel dimensions.
        """
        raise NotImplementedError("Assigned to Member 1")

    def apply_aspect_stretch(
        self,
        image_path: Path,
        stretch_ratio: float,
        output_path: Path,
    ) -> Path:
        """Stretch the image aspect ratio by `stretch_ratio` (e.g., 0.85 or 1.15 for ±15%).

        Args:
            image_path: Path to source corpus image.
            stretch_ratio: Horizontal aspect-ratio multiplier (> 0.0).
            output_path: Destination file path for the stretched image.

        Returns:
            Path to the written stretched image file.

        Invariants:
            - Resulting aspect ratio equals `original_aspect * stretch_ratio` within 1 px rounding.
        """
        raise NotImplementedError("Assigned to Member 1")

    def apply_attack(self, image_path: Path, attack: AttackSpec, output_path: Path) -> Path:
        """Dispatch a single `AttackSpec` transformation and write the modified image.

        Args:
            image_path: Source corpus image path.
            attack: Specification of the distortion to apply.
            output_path: Destination file path.

        Returns:
            Path to the generated modified duplicate image.

        Invariants:
            - Supports all `AttackType` variants defined in `src.core.types`.
        """
        raise NotImplementedError("Assigned to Member 1")

    def generate_benchmark(
        self,
        records: list[ImageRecord],
        num_pairs: int = 5_000,
    ) -> list[ImagePair]:
        """Generate `num_pairs` synthetic infringement duplicate pairs stratified across attacks.

        Args:
            records: Corpus `ImageRecord` entries to sample originals from.
            num_pairs: Total number of modified duplicate pairs (default: 5,000).

        Returns:
            List of `ImagePair` objects with `is_duplicate=True` and populated `attack`.

        Invariants:
            - `len(pairs) == num_pairs`.
            - All attack categories (crops 10/25/50%, JPEG Q=30, stretch ±15%) are represented.
            - Every `pair.query_path` exists on disk after generation.
        """
        raise NotImplementedError("Assigned to Member 1")
