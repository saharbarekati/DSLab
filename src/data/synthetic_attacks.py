"""Member 1: Synthetic Infringement Benchmark generator (5,000 modified duplicates).

Applies realistic visual distortions to sampled ImageNet originals:
    - Bounding-box crops: 10%, 25%, 50%
    - Lossy JPEG compression: Q = 30
    - Aspect-ratio stretching: -15% (0.85x) and +15% (1.15x)

Used to measure Layer 1 False Negative Rate (FNR target < 2%).
"""

from __future__ import annotations

import math
import random
from pathlib import Path

from PIL import Image, ImageOps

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
        """Apply a center crop that removes the requested fraction of border area."""
        if not 0.0 < crop_fraction < 1.0:
            raise ValueError("crop_fraction must be in (0.0, 1.0)")
        if not image_path.exists():
            raise FileNotFoundError(f"Source image not found: {image_path}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(image_path) as source:
            source = ImageOps.exif_transpose(source).convert("RGB")
            scale = math.sqrt(1.0 - crop_fraction)
            width = max(1, int(source.width * scale))
            height = max(1, int(source.height * scale))
            if width >= source.width and height >= source.height:
                width = max(1, source.width - 1)
                height = max(1, source.height - 1)
            left = (source.width - width) // 2
            top = (source.height - height) // 2
            cropped = source.crop((left, top, left + width, top + height))
            cropped.save(output_path)
        return output_path

    def apply_jpeg_compression(
        self,
        image_path: Path,
        quality: int,
        output_path: Path,
    ) -> Path:
        """Re-encode an image as lossy JPEG while preserving dimensions."""
        if not 1 <= quality <= 95:
            raise ValueError("JPEG quality must be in [1, 95]")
        if not image_path.exists():
            raise FileNotFoundError(f"Source image not found: {image_path}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(image_path) as source:
            source = ImageOps.exif_transpose(source).convert("RGB")
            source.save(output_path, format="JPEG", quality=quality, optimize=False)
        return output_path

    def apply_aspect_stretch(
        self,
        image_path: Path,
        stretch_ratio: float,
        output_path: Path,
    ) -> Path:
        """Resize horizontally by stretch_ratio while preserving height."""
        if stretch_ratio <= 0.0:
            raise ValueError("stretch_ratio must be > 0")
        if not image_path.exists():
            raise FileNotFoundError(f"Source image not found: {image_path}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(image_path) as source:
            source = ImageOps.exif_transpose(source).convert("RGB")
            new_width = max(1, int(round(source.width * stretch_ratio)))
            stretched = source.resize((new_width, source.height), Image.Resampling.LANCZOS)
            stretched.save(output_path)
        return output_path

    def apply_attack(self, image_path: Path, attack: AttackSpec, output_path: Path) -> Path:
        """Dispatch one canonical attack specification."""
        if attack.attack_type == "crop_10":
            fraction = attack.crop_fraction if attack.crop_fraction is not None else 0.10
            return self.apply_crop(image_path, fraction, output_path)
        if attack.attack_type == "crop_25":
            fraction = attack.crop_fraction if attack.crop_fraction is not None else 0.25
            return self.apply_crop(image_path, fraction, output_path)
        if attack.attack_type == "crop_50":
            fraction = attack.crop_fraction if attack.crop_fraction is not None else 0.50
            return self.apply_crop(image_path, fraction, output_path)
        if attack.attack_type == "jpeg_q30":
            quality = attack.jpeg_quality if attack.jpeg_quality is not None else self.jpeg_quality
            return self.apply_jpeg_compression(image_path, quality, output_path)
        if attack.attack_type == "stretch_minus15":
            ratio = attack.stretch_ratio if attack.stretch_ratio is not None else 0.85
            return self.apply_aspect_stretch(image_path, ratio, output_path)
        if attack.attack_type == "stretch_plus15":
            ratio = attack.stretch_ratio if attack.stretch_ratio is not None else 1.15
            return self.apply_aspect_stretch(image_path, ratio, output_path)
        raise ValueError(f"Unsupported attack type: {attack.attack_type}")

    def generate_benchmark(
        self,
        records: list[ImageRecord],
        num_pairs: int = 5_000,
    ) -> list[ImagePair]:
        """Generate deterministic, stratified synthetic duplicate pairs."""
        if num_pairs < 0:
            raise ValueError("num_pairs must be >= 0")
        if num_pairs == 0:
            return []
        if not records:
            raise ValueError("Cannot generate benchmark pairs without corpus records")

        attack_types = (
            "crop_10",
            "crop_25",
            "crop_50",
            "jpeg_q30",
            "stretch_minus15",
            "stretch_plus15",
        )
        rng = random.Random(self.random_seed)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        pairs: list[ImagePair] = []
        for index in range(num_pairs):
            attack_type = attack_types[index % len(attack_types)]
            source = records[rng.randrange(len(records))]

            if attack_type == "crop_10":
                fraction = 0.10
                attack = AttackSpec(attack_type=attack_type, crop_fraction=fraction)
            elif attack_type == "crop_25":
                fraction = 0.25
                attack = AttackSpec(attack_type=attack_type, crop_fraction=fraction)
            elif attack_type == "crop_50":
                fraction = 0.50
                attack = AttackSpec(attack_type=attack_type, crop_fraction=fraction)
            elif attack_type == "jpeg_q30":
                attack = AttackSpec(attack_type=attack_type, jpeg_quality=self.jpeg_quality)
            elif attack_type == "stretch_minus15":
                attack = AttackSpec(attack_type=attack_type, stretch_ratio=0.85)
            else:
                attack = AttackSpec(attack_type=attack_type, stretch_ratio=1.15)

            category_dir = self.output_dir / attack_type
            category_dir.mkdir(parents=True, exist_ok=True)
            suffix = source.path.suffix.lower() or ".jpg"
            output_path = category_dir / f"pair_{index:06d}{suffix if suffix in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'} else '.jpg'}"
            query_path = self.apply_attack(source.path, attack, output_path)

            pairs.append(ImagePair(
                query_id=source.image_id,
                target_id=source.image_id,
                query_path=query_path,
                target_path=source.path,
                is_duplicate=True,
                attack=attack,
            ))
        return pairs
