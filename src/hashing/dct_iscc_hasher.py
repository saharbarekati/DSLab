"""Member 2: 64-bit ISCC Image-Code (ISO 24138) perceptual hash extractor (`np.uint64`).

Implements the primary Layer 1 perceptual hash based on the International Standard
Content Code (ISCC — ISO 24138) Image Content-Code (`soft_hash_image_v0`):
    1. ISO 24138 Image Normalization:
       EXIF orientation transpose -> composite alpha onto white -> uniform border
       trimming -> grayscale conversion -> 32x32 resize -> 1,024 normalized pixels.
    2. 2D-DCT Soft-Hash (`soft_hash_image_v0`):
       Computes the 64-bit (8-byte) similarity-preserving DCT digest and packs it
       losslessly into a single `np.uint64` (big-endian) for direct Layer 1 MIH indexing.
    3. Multiprocessing batch helper for high-throughput offline ingestion (N > 10^6).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from src.core.interfaces import BaseHasher
from src.core.types import Hash64, HashArray
from PIL import Image
from iscc_sdk import image_normalize
from iscc_core import soft_hash_image_v0
from concurrent.futures import ProcessPoolExecutor


class DctIsccHasher(BaseHasher):
    """Primary Layer 1 perceptual hasher producing 64-bit ISCC Image-Code digests (`np.uint64`)."""

    def __init__(
        self,
        resize_dim: int = 32,
        trim_borders: bool = True,
        mode: str = "iscc_image_v0",
        exif_transpose: bool = True,
        image_fill_transparency: bool = True,
        trim_tolerant: bool = False,
    ) -> None:
        """Initialize ISO 24138 ISCC Image-Code extraction parameters.

        Args:
            exif_transpose: Whether to apply EXIF orientation transpose.
            image_fill_transparency: Whether to composite alpha onto white background.
            trim_borders: Whether to crop uniform/empty borders per ISO 24138 normalization.
            trim_tolerant: Whether to trim borders with a tolerance threshold (default: False).
            mode: Canonical ISCC variant identifier (default: 'iscc_image_v0').
        """
        self.resize_dim = resize_dim
        self.exif_transpose = exif_transpose
        self.image_fill_transparency = image_fill_transparency
        self.trim_borders = trim_borders
        self.trim_tolerant = trim_tolerant
        self.mode = mode

    @property
    def name(self) -> str:
        """Return canonical hasher name."""
        return self.mode

    def normalize_image(self, image_path: Path) -> NDArray[np.uint8]:
        """Apply ISO 24138 ISCC image normalization before `soft_hash_image_v0`.

        Steps: EXIF orientation transpose, alpha compositing onto white background,
        optional uniform border trimming, grayscale conversion, and 32x32 resize.

        Args:
            image_path: Path to an input image file on disk.

        Returns:
            Contiguous 1-D `np.ndarray` of shape `(1024,)` and `dtype=np.uint8`
            holding flattened row-major grayscale pixel values.

        Invariants:
            - Output length equals 1,024.
            - Output `dtype == np.uint8` with values in `[0, 255]`.
        """

        with Image.open(image_path) as image:
            options = {"image_exif_transpose": self.exif_transpose,
                       "image_fill_transparency": self.image_fill_transparency,
                       "image_trim_border": self.trim_borders,
                       "image_trim_tolerant": self.trim_tolerant
                       }
            pixels = image_normalize(image, **options)
            return np.ascontiguousarray(pixels, dtype=np.uint8)

    def compute_iscc_digest(self, normalized_pixels: NDArray[np.uint8]) -> Hash64:
        """Compute the 64-bit ISCC `soft_hash_image_v0` DCT digest and pack into `np.uint64`.

        Args:
            normalized_pixels: Flattened 1,024-element `np.uint8` pixel array from `normalize_image()`.

        Returns:
            64-bit ISCC Image-Code digest packed as big-endian `np.uint64`.

        Invariants:
            - Matches `iscc_core.soft_hash_image_v0(pixels)` (8 bytes -> `np.uint64`).
            - Return type is strictly `np.uint64`.
        """
        # Convert uint8 array to Python int list to avoid uint8 scalar overflow in iscc_core.alg_dct
        hash_digest = soft_hash_image_v0(normalized_pixels.tolist())
        hash_val = np.uint64(int.from_bytes(hash_digest, byteorder='big', signed=False))
        return hash_val

    def encode_iscc_code(self, hash_value: Hash64) -> str:
        """Encode a raw 64-bit `np.uint64` digest into a canonical ISO 24138 `ISCC:...` string.

        Useful for human-readable reporting, debugging, and interoperability; Layer 1
        MIH indexing operates directly on the raw `np.uint64` digest.

        Args:
            hash_value: 64-bit ISCC Image-Code digest (`np.uint64`).

        Returns:
            Canonical ISCC Content-Code Image string (e.g., `'ISCC:EEA...'`).

        Invariants:
            - Decoding the returned ISCC component recovers the exact same 64 bits.
        """
        raise NotImplementedError("Assigned to Member 2")

    def extract_hash(self, image_path: Path) -> Hash64:
        """Extract a single 64-bit ISCC Image-Code digest (`np.uint64`) from `image_path`.

        Args:
            image_path: Path to input image file.

        Returns:
            64-bit ISCC perceptual hash (`np.uint64`).

        Invariants:
            - Deterministic across repeated calls on the same image.
            - Return type is strictly `np.uint64`.
        """
        normalized_pixels = self.normalize_image(image_path)
        hash_val = self.compute_iscc_digest(normalized_pixels)
        return hash_val

    def extract_batch(
        self,
        image_paths: Sequence[Path],
        num_workers: int | None = None,
    ) -> HashArray:
        """Extract 64-bit ISCC Image-Code digests for N images using multiprocessing workers.

        Args:
            image_paths: Ordered sequence of N image paths.
            num_workers: Number of worker processes (defaults to available CPU cores if None).

        Returns:
            1-D `np.ndarray` of shape `(len(image_paths),)` and `dtype=np.uint64`.

        Invariants:
            - Preserves exact input ordering (`hashes[i]` corresponds to `image_paths[i]`).
            - `hashes.dtype == np.uint64` and `hashes.shape == (len(image_paths),)`.
        """

        paths = [Path(path) for path in image_paths]
        hashes: list[Hash64] = []

        if len(paths) == 0:
            return np.empty((0,), dtype=np.uint64)

        if num_workers is None or num_workers <= 0:
            num_workers = os.cpu_count() if os.cpu_count() is not None else 1

        num_workers = min(num_workers, len(paths))

        if num_workers == 1:
            hashes = [self.extract_hash(path) for path in paths]
        else:
            chunksize = max(1, len(paths) // (num_workers * 4))

            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                hashes = list(executor.map(self.extract_hash,
                                           paths,
                                           chunksize=chunksize,
                                           )
                              )

        return np.ascontiguousarray(hashes, dtype=np.uint64)

#: Alias emphasizing ISO 24138 ISCC Image-Code as the primary Layer 1 hasher.
IsccImageHasher = DctIsccHasher
