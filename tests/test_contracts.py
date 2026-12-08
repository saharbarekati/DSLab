"""Contract tests verifying shared schemas, ABCs, dtypes, shapes, and signatures.

Runs out-of-the-box on the scaffolded repository before core algorithms are
implemented, using dummy `np.uint64` arrays to validate:
    1. Configuration invariants in `configs/default.yaml` (q=64, m=4, s=16, tau_1=10).
    2. Shared dataclasses in `src/core/types.py`.
    3. ABC contracts (`BaseHasher`, `BaseHammingIndex`) via dummy reference fixtures
       checking shapes, `np.uint64` dtypes, and `save(Path)` / `load(Path)` signatures.
    4. Exact method signatures and `NotImplementedError("Assigned to Member X")` stubs
       across all 4 team members' modules and CLI entrypoints.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
import yaml
from iscc_core import soft_hash_image_v0

from src.baselines import BinaryHNSWIndex, HammingLSHIndex, LinearScanIndex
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
from src.data import ImageNetLoader, NegativeSampler, SyntheticAttackGenerator
from src.evaluation import (
    BenchmarkRunner,
    ThresholdTuner,
    compute_candidate_reduction_factor,
    compute_fnr,
    compute_fpr,
    compute_latency_stats_ms,
    compute_precision_recall,
    measure_process_ram_mb,
)
from src.hashing import DctIsccHasher, DwtSvdHasher, PcaItqBinarizer, RadonItqHasher
from src.indexing import MIHIndex
from src.pipelines import OfflineIndexer, OnlineSearcher

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


# ---------------------------------------------------------------------------
# Dummy Reference Implementations for Contract Verification
# ---------------------------------------------------------------------------


class _DummyHasher(BaseHasher):
    """Minimal deterministic dummy hasher to exercise the `BaseHasher` contract."""

    @property
    def name(self) -> str:
        return "dummy_hasher"

    def extract_hash(self, image_path: Path) -> Hash64:
        return np.uint64(abs(hash(str(image_path))) & 0xFFFFFFFFFFFFFFFF)

    def extract_batch(
        self,
        image_paths: Sequence[Path],
        num_workers: int | None = None,
    ) -> HashArray:
        return np.array(
            [self.extract_hash(p) for p in image_paths],
            dtype=np.uint64,
        )


class _DummyHammingIndex(BaseHammingIndex):
    """Minimal in-memory dummy index to exercise the `BaseHammingIndex` contract."""

    def __init__(self) -> None:
        self._hashes: HashArray = np.empty(0, dtype=np.uint64)
        self._image_ids: list[int] = []

    @property
    def name(self) -> str:
        return "dummy_index"

    @property
    def size(self) -> int:
        return int(self._hashes.shape[0])

    def build(
        self,
        hashes: HashArray,
        image_ids: list[int] | None = None,
    ) -> None:
        assert hashes.ndim == 1 and hashes.dtype == np.uint64
        self._hashes = np.ascontiguousarray(hashes, dtype=np.uint64)
        self._image_ids = (
            list(range(len(hashes))) if image_ids is None else list(image_ids)
        )
        assert len(self._image_ids) == len(self._hashes)

    def query(self, query_hash: Hash64, tau_1: int) -> QueryResult:
        assert isinstance(query_hash, np.uint64)
        return QueryResult(
            query_hash=query_hash,
            tau_1=tau_1,
            candidate_ids=[],
            distances=[],
            num_buckets_probed=0,
            num_candidates_verified=0,
            latency_ms=0.0,
        )

    def query_batch(
        self,
        query_hashes: HashArray,
        tau_1: int,
    ) -> list[QueryResult]:
        assert query_hashes.ndim == 1 and query_hashes.dtype == np.uint64
        return [self.query(np.uint64(h), tau_1) for h in query_hashes]

    def save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "hashes.npy", self._hashes)
        np.save(output_dir / "ids.npy", np.asarray(self._image_ids, dtype=np.int64))

    @classmethod
    def load(cls, input_dir: Path) -> _DummyHammingIndex:
        inst = cls()
        hashes = np.load(input_dir / "hashes.npy")
        ids = np.load(input_dir / "ids.npy").tolist()
        inst.build(hashes, ids)
        return inst

    def memory_usage_bytes(self) -> int:
        return int(self._hashes.nbytes)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def dummy_hashes() -> HashArray:
    """Deterministic dummy `np.uint64` corpus hash array of shape (64,)."""
    rng = np.random.default_rng(seed=42)
    return rng.integers(
        low=0,
        high=np.iinfo(np.uint64).max,
        size=64,
        dtype=np.uint64,
    )


@pytest.fixture()
def dummy_records(tmp_path: Path) -> list[ImageRecord]:
    """Small list of dummy `ImageRecord` entries across two disjoint WordNet subtrees."""
    return [
        ImageRecord(
            image_id=i,
            path=tmp_path / f"img_{i:04d}.jpg",
            synset_id="n02084071" if i % 2 == 0 else "n03001627",
            top_subtree="animal" if i % 2 == 0 else "artifact",
        )
        for i in range(8)
    ]


@pytest.fixture()
def dummy_pairs(dummy_records: list[ImageRecord]) -> tuple[list[ImagePair], list[ImagePair]]:
    """Dummy negative and synthetic duplicate `ImagePair` lists."""
    neg = [
        ImagePair(
            query_id=dummy_records[0].image_id,
            target_id=dummy_records[1].image_id,
            query_path=dummy_records[0].path,
            target_path=dummy_records[1].path,
            is_duplicate=False,
            attack=None,
        )
    ]
    dup = [
        ImagePair(
            query_id=dummy_records[0].image_id,
            target_id=dummy_records[0].image_id,
            query_path=dummy_records[0].path,
            target_path=dummy_records[0].path,
            is_duplicate=True,
            attack=AttackSpec(attack_type="jpeg_q30", jpeg_quality=30),
        )
    ]
    return neg, dup


# ---------------------------------------------------------------------------
# 1. Configuration & Architecture Invariant Tests
# ---------------------------------------------------------------------------


def test_default_config_invariants() -> None:
    """Verify `configs/default.yaml` strictly matches Layer 1 paper hyperparameters."""
    assert DEFAULT_CONFIG_PATH.exists(), "configs/default.yaml must exist"
    cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))

    assert cfg["hash"]["q"] == 64
    assert cfg["hash"]["method"] == "iscc_image_v0"
    assert cfg["mih"]["m"] == 4
    assert cfg["mih"]["s"] == 16
    assert cfg["hash"]["q"] == cfg["mih"]["m"] * cfg["mih"]["s"]
    assert cfg["mih"]["tau_1"] == 10

    bench = cfg["benchmarks"]
    assert bench["true_negatives"]["num_pairs"] == 100_000
    assert bench["true_negatives"]["target_max_fpr"] == pytest.approx(1e-5)
    assert bench["synthetic_infringement"]["num_pairs"] == 5_000
    assert bench["synthetic_infringement"]["target_max_fnr"] == pytest.approx(0.02)
    assert bench["synthetic_infringement"]["attacks"]["crop_fractions"] == [0.10, 0.25, 0.50]
    assert bench["synthetic_infringement"]["attacks"]["jpeg_quality"] == 30
    assert bench["synthetic_infringement"]["attacks"]["aspect_stretch_ratios"] == [0.85, 1.15]


# ---------------------------------------------------------------------------
# 2. Core Data Contracts & ABC Contract Tests
# ---------------------------------------------------------------------------


def test_core_dataclasses_and_types(tmp_path: Path) -> None:
    """Verify all shared dataclasses construct cleanly with strict dtypes."""
    rec = ImageRecord(
        image_id=0,
        path=tmp_path / "sample.jpg",
        synset_id="n02084071",
        top_subtree="animal",
    )
    assert isinstance(rec.path, Path)

    offsets = np.zeros(2**16 + 1, dtype=np.int64)
    image_ids = np.arange(10, dtype=np.uint32)
    offsets[-1] = 10
    table = MIHTableCSR(
        table_idx=0,
        bit_offset=0,
        bit_width=16,
        offsets=offsets,
        image_ids=image_ids,
    )
    assert table.offsets.shape == (65_537,)
    assert table.image_ids.dtype == np.uint32

    qr = QueryResult(
        query_hash=np.uint64(0xDEADBEEFCAFEBABE),
        tau_1=10,
        candidate_ids=[1, 2],
        distances=[3, 7],
    )
    assert isinstance(qr.query_hash, np.uint64)
    assert len(qr.candidate_ids) == len(qr.distances)

    metrics = BenchmarkMetrics(
        index_name="mih",
        hash_method="dct_iscc",
        corpus_size=1_200_000,
        tau_1=10,
        candidate_reduction_factor=50_000.0,
        mean_candidate_set_size=24.0,
        precision=0.95,
        recall=0.99,
        fpr=0.0,
        fnr=0.01,
        mean_latency_ms=1.2,
        p95_latency_ms=2.4,
        ram_footprint_mb=512.0,
        per_attack_fnr={"jpeg_q30": 0.005},
    )
    assert metrics.corpus_size == 1_200_000

    point = ThresholdSweepPoint(
        tau_1=10,
        fpr=0.0,
        fnr=0.01,
        precision=0.95,
        recall=0.99,
        candidate_reduction_factor=50_000.0,
        mean_latency_ms=1.2,
    )
    assert point.tau_1 == 10

    artifact_paths = IndexArtifactPaths(
        artifacts_dir=tmp_path,
        hashes_path=tmp_path / "hashes_uint64.npy",
        metadata_path=tmp_path / "image_records.jsonl",
        mih_tables_path=tmp_path / "mih_tables_csr.npz",
        manifest_path=tmp_path / "index_manifest.json",
    )
    assert artifact_paths.artifacts_dir == tmp_path


def test_abcs_cannot_be_instantiated_directly() -> None:
    """Verify `BaseHasher` and `BaseHammingIndex` enforce abstract methods."""
    with pytest.raises(TypeError):
        BaseHasher()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        BaseHammingIndex()  # type: ignore[abstract]


def test_dummy_hasher_and_index_contracts(dummy_hashes: HashArray, tmp_path: Path) -> None:
    """Verify shapes, `np.uint64` dtypes, and `save`/`load` round-trip via dummy fixtures."""
    hasher = _DummyHasher()
    paths = [tmp_path / f"im_{i}.jpg" for i in range(5)]

    single = hasher.extract_hash(paths[0])
    assert isinstance(single, np.uint64)
    assert hasher.num_bits == 64

    batch = hasher.extract_batch(paths)
    assert isinstance(batch, np.ndarray)
    assert batch.shape == (5,)
    assert batch.dtype == np.uint64

    index = _DummyHammingIndex()
    index.build(dummy_hashes)
    assert index.size == len(dummy_hashes)

    res = index.query(np.uint64(dummy_hashes[0]), tau_1=10)
    assert isinstance(res, QueryResult)
    assert isinstance(res.query_hash, np.uint64)

    batch_res = index.query_batch(dummy_hashes[:4], tau_1=10)
    assert len(batch_res) == 4

    index.save(tmp_path / "idx")
    reloaded = _DummyHammingIndex.load(tmp_path / "idx")
    assert reloaded.size == index.size
    assert reloaded.memory_usage_bytes() == dummy_hashes.nbytes


# ---------------------------------------------------------------------------
# 3. Signature & Stub Verification Across All 4 Team Members
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hasher_cls", [DctIsccHasher, DwtSvdHasher, RadonItqHasher])
def test_member2_hasher_interface_and_signatures(hasher_cls: type[BaseHasher], tmp_path: Path) -> None:
    """Verify all Member 2 hashers inherit `BaseHasher` with matching signatures."""
    assert issubclass(hasher_cls, BaseHasher)
    instance = hasher_cls()
    assert instance.num_bits == 64
    assert isinstance(instance.name, str) and len(instance.name) > 0

    assert list(inspect.signature(instance.extract_hash).parameters) == ["image_path"]
    assert list(inspect.signature(instance.extract_batch).parameters) == [
        "image_paths",
        "num_workers",
    ]


def test_member2_iscc_helper_stubs(tmp_path: Path) -> None:
    """Verify Member 2 ISO 24138 ISCC Image-Code helper signatures."""
    hasher = DctIsccHasher()
    assert hasher.name == "iscc_image_v0"

    # normalize_image()
    image_path = tmp_path / "sample.png"
    from PIL import Image
    Image.new("RGB", (64, 64), "white").save(image_path)

    normalized_pixels = hasher.normalize_image(tmp_path / "sample.png")
    assert normalized_pixels.shape == (1024,)
    assert normalized_pixels.dtype == np.uint8
    assert normalized_pixels.flags.c_contiguous
    assert np.array_equal(normalized_pixels, hasher.normalize_image(image_path))

    # compute_iscc_digest()
    hash_val = hasher.compute_iscc_digest(normalized_pixels)
    hash_val_copy = hasher.compute_iscc_digest(normalized_pixels.copy())
    hash_digest = soft_hash_image_v0(normalized_pixels)
    expected = np.uint64(int.from_bytes(hash_digest, byteorder="big", signed=False))

    assert isinstance(hash_val, Hash64)
    assert hash_val == hasher.compute_iscc_digest(normalized_pixels)
    assert hash_val == expected
    assert hash_val == hash_val_copy

    # extract_hash()
    Image.new("RGB", (64, 64), "blue").save(image_path)

    hasher = DctIsccHasher()

    first = hasher.extract_hash(image_path)
    normalized_pixels = hasher.normalize_image(image_path)
    second = hasher.compute_iscc_digest(normalized_pixels)

    assert isinstance(first, np.uint64)
    assert first == second

    # extract_batch()
    hasher = DctIsccHasher()
    paths = []

    for index, color in enumerate(["red", "green", "blue"]):
        path = tmp_path / f"image_{index}.png"
        Image.new("RGB", (64, 64), color).save(path)
        paths.append(path)

    batch_empty = hasher.extract_batch([])
    batch_multiprocessing = hasher.extract_batch(paths, num_workers=2)
    batch_computed = np.ascontiguousarray([hasher.extract_hash(path) for path in paths], dtype=np.uint64)

    assert batch_empty.shape == (0,)
    assert batch_empty.dtype == np.uint64
    assert batch_empty.flags.c_contiguous

    assert batch_multiprocessing.shape == (len(paths),)
    assert batch_multiprocessing.dtype == np.uint64
    assert batch_multiprocessing.flags.c_contiguous

    assert np.array_equal(batch_multiprocessing, batch_computed)

    with pytest.raises(NotImplementedError, match="Member 2"):
        hasher.encode_iscc_code(np.uint64(0x0123456789ABCDEF))


def test_member2_pca_itq_stub(tmp_path: Path) -> None:
    """Verify Member 2 optional `PcaItqBinarizer` stub signatures."""
    binarizer = PcaItqBinarizer(num_bits=64)
    dummy_desc = np.zeros((16, 128), dtype=np.float32)

    with pytest.raises(NotImplementedError, match="Member 2"):
        binarizer.fit(dummy_desc)
    with pytest.raises(NotImplementedError, match="Member 2"):
        binarizer.transform(dummy_desc)
    with pytest.raises(NotImplementedError, match="Member 2"):
        binarizer.save(tmp_path / "itq.npz")
    with pytest.raises(NotImplementedError, match="Member 2"):
        PcaItqBinarizer.load(tmp_path / "itq.npz")


@pytest.mark.parametrize(
    ("index_cls", "expected_member"),
    [
        # Member 4 baselines are implemented; their behavior is covered by
        # tests/test_member4_baselines.py. Only still-stubbed indices remain here.
        (MIHIndex, "Member 3"),
    ],
)
def test_all_hamming_indices_match_base_contract(
    index_cls: type[BaseHammingIndex],
    expected_member: str,
    dummy_hashes: HashArray,
    tmp_path: Path,
) -> None:
    """Verify the still-stubbed MIH index (Member 3) shares exact `BaseHammingIndex` signatures."""
    assert issubclass(index_cls, BaseHammingIndex)
    idx = index_cls()
    assert idx.size == 0
    assert isinstance(idx.name, str) and len(idx.name) > 0

    assert list(inspect.signature(idx.build).parameters) == ["hashes", "image_ids"]
    assert list(inspect.signature(idx.query).parameters) == ["query_hash", "tau_1"]
    assert list(inspect.signature(idx.query_batch).parameters) == ["query_hashes", "tau_1"]
    assert list(inspect.signature(idx.save).parameters) == ["output_dir"]
    assert list(inspect.signature(index_cls.load).parameters) == ["input_dir"]

    with pytest.raises(NotImplementedError, match=expected_member):
        idx.build(dummy_hashes)
    with pytest.raises(NotImplementedError, match=expected_member):
        idx.query(np.uint64(dummy_hashes[0]), tau_1=10)
    with pytest.raises(NotImplementedError, match=expected_member):
        idx.query_batch(dummy_hashes[:4], tau_1=10)
    with pytest.raises(NotImplementedError, match=expected_member):
        idx.save(tmp_path)
    with pytest.raises(NotImplementedError, match=expected_member):
        index_cls.load(tmp_path)
    with pytest.raises(NotImplementedError, match=expected_member):
        idx.memory_usage_bytes()


def test_member1_data_module_contract(dummy_records: list[ImageRecord], tmp_path: Path) -> None:
    """Verify Member 1 loader, negative sampler, and synthetic attack generator contracts."""
    import json

    # Missing inputs must fail loudly rather than return empty results.
    loader = ImageNetLoader(tmp_path / "imagenet", tmp_path / "wordnet.txt")
    with pytest.raises(FileNotFoundError):
        loader.load_wordnet_subtrees()
    with pytest.raises(FileNotFoundError):
        loader.scan_corpus(max_images=10)
    with pytest.raises(FileNotFoundError):
        ImageNetLoader.load_metadata(tmp_path / "records.jsonl")

    # Section 3 artifact schema: exactly 4 keys, row i == image_id i, exact round-trip.
    metadata_path = tmp_path / "records.jsonl"
    loader.save_metadata(dummy_records, metadata_path)
    lines = metadata_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(dummy_records)
    for i, line in enumerate(lines):
        row = json.loads(line)
        assert set(row) == {"image_id", "path", "synset_id", "top_subtree"}
        assert row["image_id"] == i
    restored = ImageNetLoader.load_metadata(metadata_path)
    assert restored == dummy_records
    assert all(isinstance(r.path, Path) for r in restored)
    assert all(isinstance(r.image_id, int) for r in restored)

    # Negative pairs: distinct subtrees, distinct ids, labelled as non-duplicates.
    sampler = NegativeSampler(random_seed=42)
    negatives = sampler.sample_distinct_subtree_pairs(dummy_records, num_pairs=4)
    by_id = {r.image_id: r for r in dummy_records}
    assert len(negatives) == 4
    assert len({frozenset((p.query_id, p.target_id)) for p in negatives}) == 4
    for pair in negatives:
        assert pair.query_id != pair.target_id
        assert by_id[pair.query_id].top_subtree != by_id[pair.target_id].top_subtree
        assert pair.is_duplicate is False and pair.attack is None

    # All six canonical AttackType values are produced, and sources are validated.
    attacker = SyntheticAttackGenerator(output_dir=tmp_path / "attacks")
    assert [spec.attack_type for spec in attacker.build_attack_specs()] == [
        "crop_10", "crop_25", "crop_50", "jpeg_q30", "stretch_minus15", "stretch_plus15",
    ]
    with pytest.raises(FileNotFoundError):
        attacker.apply_crop(dummy_records[0].path, 0.25, tmp_path / "crop.png")
    with pytest.raises(FileNotFoundError):
        attacker.apply_jpeg_compression(dummy_records[0].path, 30, tmp_path / "q30.jpg")
    with pytest.raises(FileNotFoundError):
        attacker.apply_aspect_stretch(dummy_records[0].path, 1.15, tmp_path / "stretch.png")


def test_member3_mih_helpers_and_pipelines(
    dummy_hashes: HashArray,
    dummy_records: list[ImageRecord],
    tmp_path: Path,
) -> None:
    """Verify Member 3 MIH internal helper signatures and Offline/Online pipeline stubs."""
    mih = MIHIndex(q=64, m=4, s=16)
    with pytest.raises(NotImplementedError, match="Member 3"):
        mih.extract_substrings(dummy_hashes)
    with pytest.raises(NotImplementedError, match="Member 3"):
        mih.compute_subradius(tau_1=10)
    with pytest.raises(NotImplementedError, match="Member 3"):
        mih.generate_ball_keys(substring_key=0x1234, subradius=2)
    with pytest.raises(NotImplementedError, match="Member 3"):
        mih.verify_candidates(
            np.uint64(dummy_hashes[0]),
            np.array([0, 1], dtype=np.uint32),
            tau_1=10,
        )

    loader = ImageNetLoader(tmp_path / "imagenet", tmp_path / "wordnet.txt")
    offline = OfflineIndexer(
        loader=loader,
        hasher=_DummyHasher(),
        index=_DummyHammingIndex(),
        artifacts_dir=tmp_path / "artifacts",
    )
    with pytest.raises(NotImplementedError, match="Member 3"):
        offline.run(max_images=8)

    online = OnlineSearcher(
        hasher=_DummyHasher(),
        index=_DummyHammingIndex(),
        records=dummy_records,
        default_tau_1=10,
    )
    with pytest.raises(NotImplementedError, match="Member 3"):
        OnlineSearcher.from_artifacts(
            artifacts_dir=tmp_path / "artifacts",
            hasher=_DummyHasher(),
            index_cls=MIHIndex,
        )
    with pytest.raises(NotImplementedError, match="Member 3"):
        online.search_image(dummy_records[0].path)
    with pytest.raises(NotImplementedError, match="Member 3"):
        online.search_batch([dummy_records[0].path])


def test_member4_evaluation_suite_with_dummy_fixtures(
    dummy_hashes: HashArray,
    dummy_pairs: tuple[list[ImagePair], list[ImagePair]],
    tmp_path: Path,
) -> None:
    """Exercise Member 4's tuner and runner end-to-end on the contract dummies.

    The dummy index never returns candidates, so FPR is 0, FNR is 1, and the
    runner/tuner must handle that degenerate-but-valid case without errors.
    """
    neg_pairs, dup_pairs = dummy_pairs
    index = _DummyHammingIndex()
    index.build(dummy_hashes)

    tuner = ThresholdTuner(target_max_fpr=1e-5, target_max_fnr=0.02)
    points = tuner.sweep(
        index=index,
        negative_hashes=dummy_hashes[:1],
        negative_pairs=neg_pairs,
        duplicate_hashes=dummy_hashes[:1],
        duplicate_pairs=dup_pairs,
        tau_1_values=[8, 10, 12],
    )
    assert [p.tau_1 for p in points] == [8, 10, 12]
    assert all(p.fpr == 0.0 and p.fnr == 1.0 for p in points)
    assert tuner.select_optimal_tau_1(points) in {8, 10, 12}  # infeasible -> fallback

    runner = BenchmarkRunner(output_dir=tmp_path / "reports")
    metrics = runner.evaluate_index(
        index=index,
        hash_method="dct_iscc",
        tau_1=10,
        negative_hashes=dummy_hashes[:1],
        negative_pairs=neg_pairs,
        duplicate_hashes=dummy_hashes[:1],
        duplicate_pairs=dup_pairs,
    )
    assert metrics.index_name == "dummy_index"
    assert metrics.corpus_size == len(dummy_hashes)
    assert metrics.fnr == 1.0

    assert runner.verify_exactness_against_linear_scan(
        mih_index=index,
        linear_index=index,
        query_hashes=dummy_hashes[:4],
        tau_1=10,
    )


def test_cli_entrypoint_stubs(tmp_path: Path) -> None:
    """Verify thin CLI entrypoints in `scripts/` parse args and raise expected stubs."""
    import scripts.build_index as build_index
    import scripts.run_benchmarks as run_benchmarks
    import scripts.run_query as run_query

    with pytest.raises(NotImplementedError, match="Member 3"):
        build_index.main(["--config", str(DEFAULT_CONFIG_PATH), "--max-images", "10"])

    with pytest.raises(NotImplementedError, match="Member 3"):
        run_query.main(
            [
                "--config",
                str(DEFAULT_CONFIG_PATH),
                "--query-image",
                str(tmp_path / "query.jpg"),
                "--tau-1",
                "10",
            ]
        )

    # Member 4's CLI is implemented: with no offline artifacts it must fail with an
    # actionable message instead of a stub error.
    with pytest.raises(FileNotFoundError, match="build_index.py"):
        run_benchmarks.main(
            [
                "--config",
                str(DEFAULT_CONFIG_PATH),
                "--artifacts-dir",
                str(tmp_path),
                "--tune-tau",
            ]
        )

