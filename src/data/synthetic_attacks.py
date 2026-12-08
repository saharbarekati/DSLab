"""Member 1: Synthetic Infringement Benchmark - crops, JPEG Q30, aspect stretch."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from PIL import Image

from src.core.types import AttackSpec, ImagePair, ImageRecord


class SyntheticAttackGenerator:
    """Makes distorted copies of corpus images to measure Layer 1 FNR."""

    def __init__(self, output_dir, crop_fractions=None, jpeg_quality: int = 30,
                 aspect_stretch_ratios=None, random_seed: int = 42) -> None:
        """Set the output folder and the crop, JPEG and stretch parameters."""
        self.output_dir = Path(output_dir)
        self.crop_fractions = crop_fractions if crop_fractions is not None else [0.10, 0.25, 0.50]
        self.jpeg_quality = jpeg_quality
        self.aspect_stretch_ratios = (
            aspect_stretch_ratios if aspect_stretch_ratios is not None else [0.85, 1.15]
        )
        self.random_seed = random_seed

    def apply_crop(self, image_path, crop_fraction: float, output_path) -> Path:
        """Centred crop removing `crop_fraction` of the AREA: sides x sqrt(1-f)."""
        if not 0.0 < crop_fraction < 1.0:
            raise ValueError(f"crop_fraction must be in (0.0, 1.0), got {crop_fraction}")
        with self._open(image_path) as im:
            w, h = im.size
            k = math.sqrt(1.0 - crop_fraction)
            nw = min(w - 1, max(1, round(w * k)))
            nh = min(h - 1, max(1, round(h * k)))
            left, top = (w - nw) // 2, (h - nh) // 2
            return self._save(im.crop((left, top, left + nw, top + nh)), output_path)

    def apply_jpeg_compression(self, image_path, quality: int, output_path) -> Path:
        """Re-encode as JPEG at `quality`; pixel dimensions are unchanged."""
        if not 1 <= quality <= 95:
            raise ValueError(f"JPEG quality must be in [1, 95], got {quality}")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with self._open(image_path) as im:
            im.convert("RGB").save(output_path, format="JPEG", quality=quality, subsampling=2)
        return output_path

    def apply_aspect_stretch(self, image_path, stretch_ratio: float, output_path) -> Path:
        """Scale width only, so the aspect ratio becomes original x ratio."""
        if stretch_ratio <= 0.0:
            raise ValueError(f"stretch_ratio must be positive, got {stretch_ratio}")
        with self._open(image_path) as im:
            w, h = im.size
            resized = im.resize((max(1, round(w * stretch_ratio)), h), Image.Resampling.LANCZOS)
            return self._save(resized, output_path)

    def apply_attack(self, image_path, attack: AttackSpec, output_path) -> Path:
        """Run whichever distortion `attack.attack_type` names."""
        kind = attack.attack_type
        if kind.startswith("crop_"):
            if attack.crop_fraction is None:
                raise ValueError(f"{kind} requires crop_fraction to be set")
            return self.apply_crop(image_path, attack.crop_fraction, output_path)
        if kind.startswith("jpeg_"):
            q = attack.jpeg_quality if attack.jpeg_quality is not None else self.jpeg_quality
            return self.apply_jpeg_compression(image_path, q, output_path)
        if kind.startswith("stretch_"):
            if attack.stretch_ratio is None:
                raise ValueError(f"{kind} requires stretch_ratio to be set")
            return self.apply_aspect_stretch(image_path, attack.stretch_ratio, output_path)
        raise ValueError(f"Unsupported attack_type: {kind!r}")

    def build_attack_specs(self) -> list[AttackSpec]:
        """One AttackSpec per configured attack category."""
        specs = [
            AttackSpec(attack_type=f"crop_{round(f * 100)}", crop_fraction=f)
            for f in self.crop_fractions
        ]
        specs.append(AttackSpec(attack_type="jpeg_q30", jpeg_quality=self.jpeg_quality))
        specs += [
            AttackSpec(
                attack_type="stretch_minus15" if r < 1.0 else "stretch_plus15",
                stretch_ratio=r,
            )
            for r in self.aspect_stretch_ratios
        ]
        return specs

    def generate_benchmark(self, records, num_pairs: int = 5_000) -> list[ImagePair]:
        """Spread `num_pairs` distorted copies evenly over every attack category."""
        if not records:
            raise ValueError("records must be non-empty to generate a synthetic benchmark")
        specs = self.build_attack_specs()
        if num_pairs < len(specs):
            raise ValueError(
                f"num_pairs must be at least {len(specs)} so every attack category is "
                f"represented, got {num_pairs}"
            )

        base, extra = divmod(num_pairs, len(specs))
        rng = random.Random(self.random_seed)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        pairs: list[ImagePair] = []
        for i, spec in enumerate(specs):
            count = base + (1 if i < extra else 0)
            chosen = (rng.sample(records, count) if count <= len(records)
                      else [rng.choice(records) for _ in range(count)])
            ext = ".jpg" if spec.attack_type.startswith("jpeg_") else ".png"
            for j, rec in enumerate(chosen):
                out = self.output_dir / spec.attack_type / f"{j:06d}_{rec.image_id:08d}{ext}"
                pairs.append(ImagePair(
                    query_id=rec.image_id,
                    target_id=rec.image_id,
                    query_path=self.apply_attack(rec.path, spec, out),
                    target_path=rec.path,
                    is_duplicate=True,
                    attack=spec,
                ))
        return pairs

    def save_pairs(self, pairs, output_path) -> None:
        """Write the manifest, keeping the full AttackSpec on every pair."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            for p in pairs:
                a = p.attack
                fh.write(json.dumps({
                    "query_id": int(p.query_id),
                    "target_id": int(p.target_id),
                    "query_path": Path(p.query_path).as_posix(),
                    "target_path": Path(p.target_path).as_posix(),
                    "is_duplicate": bool(p.is_duplicate),
                    "attack": None if a is None else {
                        "attack_type": a.attack_type,
                        "crop_fraction": a.crop_fraction,
                        "jpeg_quality": a.jpeg_quality,
                        "stretch_ratio": a.stretch_ratio,
                    },
                }) + "\n")

    @staticmethod
    def load_pairs(input_path) -> list[ImagePair]:
        """Read back exactly what save_pairs wrote."""
        input_path = Path(input_path)
        if not input_path.is_file():
            raise FileNotFoundError(f"Synthetic pairs manifest not found: {input_path}")

        pairs: list[ImagePair] = []
        for line in input_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            a = d.get("attack")
            pairs.append(ImagePair(
                query_id=int(d["query_id"]),
                target_id=int(d["target_id"]),
                query_path=Path(d["query_path"]),
                target_path=Path(d["target_path"]),
                is_duplicate=bool(d["is_duplicate"]),
                attack=None if a is None else AttackSpec(
                    attack_type=a["attack_type"],
                    crop_fraction=a.get("crop_fraction"),
                    jpeg_quality=a.get("jpeg_quality"),
                    stretch_ratio=a.get("stretch_ratio"),
                ),
            ))
        return pairs

    @staticmethod
    def _open(image_path) -> Image.Image:
        """Open and fully read an image, with a clear error if the path is missing."""
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Source image not found: {image_path}")
        im = Image.open(image_path)
        im.load()
        return im

    @staticmethod
    def _save(image: Image.Image, output_path) -> Path:
        """PNG, so the attack is the only distortion in the output."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        to_write = image if image.mode in {"RGB", "RGBA", "L"} else image.convert("RGB")
        to_write.save(output_path, format="PNG")
        return output_path
