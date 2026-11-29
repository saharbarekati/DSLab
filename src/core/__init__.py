"""Shared data contracts, type aliases, and abstract interfaces for Layer 1."""

from src.core.interfaces import BaseHammingIndex, BaseHasher
from src.core.types import (
    AttackSpec,
    BenchmarkMetrics,
    Hash64,
    HashArray,
    ImagePair,
    ImageRecord,
    IndexArtifactPaths,
    MIHTableCSR,
    QueryResult,
    ThresholdSweepPoint,
)

__all__ = [
    "AttackSpec",
    "BaseHammingIndex",
    "BaseHasher",
    "BenchmarkMetrics",
    "Hash64",
    "HashArray",
    "ImagePair",
    "ImageRecord",
    "IndexArtifactPaths",
    "MIHTableCSR",
    "QueryResult",
    "ThresholdSweepPoint",
]
