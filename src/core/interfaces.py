"""Abstract base classes defining the strict module boundaries for Layer 1.

All perceptual hash extractors (Member 2) MUST implement `BaseHasher`.
The core MIH index (Member 3) and all baseline indices (Member 4) MUST
implement `BaseHammingIndex` so evaluation code can swap indices transparently.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

from src.core.types import Hash64, HashArray, QueryResult


class BaseHasher(ABC):
    """Abstract interface for 64-bit perceptual hash extractors.

    Invariants:
        - Output hash bit-length is strictly `q == 64`.
        - Single-image extraction returns `np.uint64`.
        - Batch extraction returns a 1-D `np.ndarray` of shape `(len(image_paths),)`
          with `dtype == np.uint64`.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical identifier for this hasher (e.g., 'dct_iscc', 'dwt_svd_itq')."""

    @property
    def num_bits(self) -> int:
        """Hash code bit-length q (fixed at 64 for Layer 1)."""
        return 64

    @abstractmethod
    def extract_hash(self, image_path: Path) -> Hash64:
        """Compute a single 64-bit perceptual hash for an image file.

        Args:
            image_path: Path to an input RGB/grayscale image on disk.

        Returns:
            64-bit perceptual hash as `np.uint64`.

        Invariants:
            - Deterministic for identical pixel inputs.
            - Return type is strictly `np.uint64`.
        """

    @abstractmethod
    def extract_batch(
        self,
        image_paths: Sequence[Path],
        num_workers: int | None = None,
    ) -> HashArray:
        """Compute 64-bit perceptual hashes for a sequence of images.

        Args:
            image_paths: Ordered sequence of N image paths.
            num_workers: Optional worker process count for parallel extraction.

        Returns:
            Contiguous 1-D `np.ndarray` of shape `(len(image_paths),)` and
            `dtype=np.uint64`, aligned index-for-index with `image_paths`.

        Invariants:
            - `result.shape == (len(image_paths),)`
            - `result.dtype == np.uint64`
        """


class BaseHammingIndex(ABC):
    """Abstract interface for Layer 1 Hamming-space candidate filtering indices.

    Implemented by:
        - `MIHIndex` (Member 3: exact sub-linear Multi-Index Hashing)
        - `LinearScanIndex` (Member 4: exact brute-force baseline)
        - `HammingLSHIndex` (Member 4: approximate LSH baseline)
        - `BinaryHNSWIndex` (Member 4: approximate graph baseline)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical identifier for this index (e.g., 'mih', 'linear_scan')."""

    @property
    @abstractmethod
    def size(self) -> int:
        """Number of indexed 64-bit hash codes N currently held in the index."""

    @abstractmethod
    def build(
        self,
        hashes: HashArray,
        image_ids: list[int] | None = None,
    ) -> None:
        """Build the in-memory index over N 64-bit perceptual hashes.

        Args:
            hashes: 1-D `np.ndarray` of shape `(N,)` and `dtype=np.uint64`.
            image_ids: Optional list of N integer image IDs. If None, defaults
                to dense IDs `[0, 1, ..., N - 1]`.

        Invariants:
            - `hashes.ndim == 1` and `hashes.dtype == np.uint64`.
            - If provided, `len(image_ids) == len(hashes)`.
            - After `build`, `self.size == len(hashes)`.
        """

    @abstractmethod
    def query(self, query_hash: Hash64, tau_1: int) -> QueryResult:
        """Execute a Hamming radius search returning candidate set C_1.

        Args:
            query_hash: 64-bit perceptual hash `h_q` (`np.uint64`).
            tau_1: Inclusive Hamming distance threshold (0 <= tau_1 <= 64).

        Returns:
            `QueryResult` containing colliding `candidate_ids` (C_1) and their
            Hamming distances `d_H(h_q, h_i) <= tau_1`.

        Invariants:
            - Every returned `(cid, dist)` satisfies `0 <= dist <= tau_1`.
            - `len(result.candidate_ids) == len(result.distances)`.
            - Candidate IDs in `result.candidate_ids` are deduplicated.
        """

    @abstractmethod
    def query_batch(
        self,
        query_hashes: HashArray,
        tau_1: int,
    ) -> list[QueryResult]:
        """Execute Hamming radius searches for a batch of Q query hashes.

        Args:
            query_hashes: 1-D `np.ndarray` of shape `(Q,)` and `dtype=np.uint64`.
            tau_1: Inclusive Hamming distance threshold (0 <= tau_1 <= 64).

        Returns:
            List of Q `QueryResult` objects aligned with `query_hashes`.

        Invariants:
            - `len(results) == len(query_hashes)`.
        """

    @abstractmethod
    def save(self, output_dir: Path) -> None:
        """Serialize the index structure and hash array to `output_dir`.

        Args:
            output_dir: Directory where index artifact files will be written.

        Invariants:
            - Creates `output_dir` if it does not exist.
            - Written artifacts are self-contained for `load(output_dir)`.
        """

    @classmethod
    @abstractmethod
    def load(cls, input_dir: Path) -> BaseHammingIndex:
        """Load a previously serialized index from `input_dir` into RAM.

        Args:
            input_dir: Directory containing serialized index artifacts.

        Returns:
            Initialized index instance ready for `query()` / `query_batch()`.

        Invariants:
            - Loaded index reproduces identical query outputs as pre-save state.
        """

    @abstractmethod
    def memory_usage_bytes(self) -> int:
        """Report the approximate in-memory footprint of index structures in bytes.

        Returns:
            Non-negative integer byte count covering hash arrays and lookup tables.
        """
