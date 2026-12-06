"""Member 1 tests: corpus scan, negative sampling, synthetic attacks.

Builds a tiny corpus on disk (20 JPEGs in 2 synsets under 2 WordNet branches)
so nothing here depends on the real ImageNet download or on another member.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from PIL import Image

from src.core.types import AttackSpec, ImageRecord
from src.data.imagenet_loader import ImageNetLoader
from src.data.negative_sampler import NegativeSampler
from src.data.synthetic_attacks import SyntheticAttackGenerator

ANIMAL_ID, ARTIFACT_ID = "n00015388", "n00021939"  # two curated branches
ANIMAL, ARTIFACT = "animal", "artifact"  # the labels they map to
FISH, CHURCH = "n01440764", "n03028079"  # one real synset under each
ALL_ATTACKS = ("crop_10", "crop_25", "crop_50", "jpeg_q30",
               "stretch_minus15", "stretch_plus15")


def write_hierarchy(path: Path, lines: list[str]) -> Path:
    """Write an ImageNet-style 'parent child' hierarchy file."""
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture()
def hierarchy(tmp_path: Path) -> Path:
    """Real WordNet spine down to animal and artifact, plus one synset each."""
    return write_hierarchy(tmp_path / "is_a.txt", [
        "n00001740 n00001930",  # entity        -> physical entity
        "n00001930 n00002684",  # physical ent. -> object
        "n00002684 n00003553",  # object        -> whole
        "n00003553 n00004258",  # whole         -> living thing
        f"n00004258 {ANIMAL_ID}",  # living thing  -> ANIMAL
        f"n00003553 {ARTIFACT_ID}",  # whole       -> ARTIFACT
        f"{ANIMAL_ID} {FISH}",
        f"{ARTIFACT_ID} {CHURCH}",
    ])


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    """20 small JPEGs, 10 per synset, with varied pixel content."""
    root = tmp_path / "imagenet"
    for s_idx, synset in enumerate((FISH, CHURCH)):
        folder = root / synset
        folder.mkdir(parents=True)
        for i in range(10):
            im = Image.new("RGB", (64, 48), (20 * i % 256, 40 * s_idx, 90))
            for x in range(0, 64, 4):
                for y in range(0, 48, 4):
                    im.putpixel((x, y), ((x * 3 + i) % 256, (y * 5) % 256, 200))
            im.save(folder / f"{synset}_{i:04d}.JPEG", quality=95)
    return root


@pytest.fixture()
def loader(corpus: Path, hierarchy: Path) -> ImageNetLoader:
    """Loader wired to the fixture corpus and hierarchy."""
    return ImageNetLoader(corpus, hierarchy)


@pytest.fixture()
def records(loader: ImageNetLoader) -> list[ImageRecord]:
    """The scanned fixture corpus."""
    return loader.scan_corpus()


@pytest.fixture()
def gen(tmp_path: Path) -> SyntheticAttackGenerator:
    """Attack generator writing into a temp folder."""
    return SyntheticAttackGenerator(tmp_path / "attacks", random_seed=42)


# --------------------------------------------------------------------- loader


class TestLoader:
    def test_nearest_branch_wins_over_generic_spine(self, loader) -> None:
        """Regression: 'one level below root' is physical entity, which is useless."""
        subtrees = loader.load_wordnet_subtrees()
        assert subtrees[FISH] == ANIMAL
        assert subtrees[CHURCH] == ARTIFACT
        assert "n00001930" not in {subtrees[FISH], subtrees[CHURCH]}

    def test_spine_is_never_handed_out_as_a_bucket(self, tmp_path) -> None:
        """Regression: vegetables reach food only via physical_entity > matter > solid."""
        h = write_hierarchy(tmp_path / "h.txt", [
            "n00001740 n00001930",
            "n00001930 n00020827",
            "n00020827 n15046900",
            "n15046900 n07555863",
            "n07555863 n07718472",
            "n00001930 n00003553",
            "n00003553 n00004258",
            f"n00004258 {ANIMAL_ID}",
            f"{ANIMAL_ID} {FISH}",
        ])
        subtrees = ImageNetLoader(tmp_path, h).load_wordnet_subtrees()
        assert subtrees["n07718472"] == "food"
        assert subtrees[FISH] == ANIMAL
        assert subtrees["n07718472"] not in {"n00001930", "n00020827", "n15046900"}

    def test_custom_roots_give_finer_buckets(self, tmp_path) -> None:
        h = write_hierarchy(tmp_path / "h.txt", [
            f"n00001740 {ANIMAL_ID}",
            f"{ANIMAL_ID} n01503061", f"{ANIMAL_ID} n01861778",  # bird, mammal
            "n01503061 n01530575", "n01861778 n02084071",  # brambling, dog
        ])
        coarse = ImageNetLoader(tmp_path, h).load_wordnet_subtrees()
        assert coarse["n01530575"] == coarse["n02084071"] == ANIMAL

        fine = ImageNetLoader(tmp_path, h, {"n01503061", "n01861778"}).load_wordnet_subtrees()
        assert fine["n01530575"] == "n01503061"
        assert fine["n02084071"] == "n01861778"

    def test_missing_inputs_raise(self, tmp_path, corpus, hierarchy) -> None:
        with pytest.raises(FileNotFoundError):
            ImageNetLoader(corpus, tmp_path / "nope.txt").load_wordnet_subtrees()
        with pytest.raises(FileNotFoundError):
            ImageNetLoader(tmp_path / "absent", hierarchy).scan_corpus()
        with pytest.raises(FileNotFoundError):
            ImageNetLoader.load_metadata(tmp_path / "missing.jsonl")

    def test_ids_are_dense_and_sorted_by_relative_path(self, loader, records) -> None:
        assert len(records) == 20
        assert [r.image_id for r in records] == list(range(20))
        keys = [r.path.relative_to(loader.imagenet_root).as_posix() for r in records]
        assert keys == sorted(keys)
        assert all(r.path.is_file() for r in records)

    def test_synsets_and_subtrees_are_resolved(self, records) -> None:
        assert {r.synset_id for r in records} == {FISH, CHURCH}
        assert {r.top_subtree for r in records} == {ANIMAL, ARTIFACT}

    def test_scan_is_deterministic(self, loader) -> None:
        assert loader.scan_corpus() == loader.scan_corpus()

    def test_max_images_takes_a_prefix(self, loader) -> None:
        assert loader.scan_corpus(max_images=5) == loader.scan_corpus()[:5]
        with pytest.raises(ValueError):
            loader.scan_corpus(max_images=0)

    def test_unknown_synset_becomes_its_own_subtree(self, corpus, hierarchy) -> None:
        orphan = corpus / "n99999999"
        orphan.mkdir()
        Image.new("RGB", (16, 16), "white").save(orphan / "x.JPEG")
        found = [r for r in ImageNetLoader(corpus, hierarchy).scan_corpus()
                 if r.synset_id == "n99999999"]
        assert len(found) == 1 and found[0].top_subtree == "n99999999"

    def test_batches_concatenate_back(self, loader, records) -> None:
        batches = list(loader.iter_batches(records, batch_size=7))
        assert [len(b) for b in batches] == [7, 7, 6]
        assert [r for b in batches for r in b] == records
        with pytest.raises(ValueError):
            list(loader.iter_batches(records, batch_size=0))

    def test_metadata_round_trip_is_exact(self, loader, records, tmp_path) -> None:
        out = tmp_path / "artifacts" / "image_records.jsonl"
        loader.save_metadata(records, out)
        lines = out.read_text(encoding="utf-8").splitlines()
        assert len(lines) == len(records)
        assert all(f'"image_id": {i}' in line for i, line in enumerate(lines))
        assert ImageNetLoader.load_metadata(out) == records


# -------------------------------------------------------------------- sampler


class TestNegativeSampler:
    def test_pairs_are_cross_subtree_unique_and_negative(self, records) -> None:
        pairs = NegativeSampler(42).sample_distinct_subtree_pairs(records, 50)
        by_id = {r.image_id: r for r in records}
        assert len(pairs) == 50
        assert len({frozenset((p.query_id, p.target_id)) for p in pairs}) == 50
        for p in pairs:
            assert p.query_id != p.target_id
            assert by_id[p.query_id].top_subtree != by_id[p.target_id].top_subtree
            assert p.query_path == by_id[p.query_id].path
            assert p.target_path == by_id[p.target_id].path
            assert p.is_duplicate is False and p.attack is None

    def test_seed_controls_the_sample(self, records) -> None:
        a = NegativeSampler(7).sample_distinct_subtree_pairs(records, 30)
        assert a == NegativeSampler(7).sample_distinct_subtree_pairs(records, 30)
        assert a != NegativeSampler(8).sample_distinct_subtree_pairs(records, 30)

    def test_capacity_is_respected(self, records) -> None:
        # 10 x 10 = 100 cross-subtree pairs exist in the fixture corpus.
        full = NegativeSampler().sample_distinct_subtree_pairs(records, 100)
        assert len({frozenset((p.query_id, p.target_id)) for p in full}) == 100
        with pytest.raises(ValueError, match="unique cross-subtree"):
            NegativeSampler().sample_distinct_subtree_pairs(records, 101)

    def test_bad_input_raises(self, records) -> None:
        with pytest.raises(ValueError):
            NegativeSampler().sample_distinct_subtree_pairs(records, 0)
        one_bucket = [r for r in records if r.top_subtree == ANIMAL]
        with pytest.raises(ValueError, match="distinct top_subtree"):
            NegativeSampler().sample_distinct_subtree_pairs(one_bucket, 5)

    def test_manifest_round_trip_and_duplicate_guard(self, records, tmp_path) -> None:
        sampler = NegativeSampler()
        pairs = sampler.sample_distinct_subtree_pairs(records, 25)
        out = tmp_path / "benchmarks" / "true_negatives.jsonl"
        sampler.save_pairs(pairs, out)
        assert NegativeSampler.load_pairs(out) == pairs

        bad = tmp_path / "bad.jsonl"
        bad.write_text('{"query_id": 0, "target_id": 1, "query_path": "a.jpg", '
                       '"target_path": "b.jpg", "is_duplicate": true, "attack": null}\n',
                       encoding="utf-8")
        with pytest.raises(ValueError, match="is_duplicate"):
            NegativeSampler.load_pairs(bad)
        with pytest.raises(FileNotFoundError):
            NegativeSampler.load_pairs(tmp_path / "missing.jsonl")


# -------------------------------------------------------------------- attacks


class TestSyntheticAttacks:
    @pytest.mark.parametrize("fraction", [0.10, 0.25, 0.50])
    def test_crop_removes_that_fraction_of_area(self, gen, records, tmp_path, fraction) -> None:
        src = records[0].path
        with Image.open(src) as im:
            w, h = im.size
        with Image.open(gen.apply_crop(src, fraction, tmp_path / "c.png")) as out:
            nw, nh = out.size
        assert nw < w and nh < h
        keep = math.sqrt(1.0 - fraction)
        assert nw == pytest.approx(w * keep, abs=1.0)
        assert nh == pytest.approx(h * keep, abs=1.0)
        assert (nw * nh) / (w * h) == pytest.approx(1.0 - fraction, abs=0.05)

    @pytest.mark.parametrize("fraction", [0.0, 1.0, -0.2, 1.5])
    def test_crop_rejects_bad_fraction(self, gen, records, tmp_path, fraction) -> None:
        with pytest.raises(ValueError):
            gen.apply_crop(records[0].path, fraction, tmp_path / "x.png")

    def test_jpeg_keeps_size_but_changes_pixels(self, gen, records, tmp_path) -> None:
        src = records[0].path
        with Image.open(src) as im:
            size, before = im.size, im.convert("RGB").tobytes()
        with Image.open(gen.apply_jpeg_compression(src, 30, tmp_path / "q.jpg")) as out:
            assert out.size == size and out.format == "JPEG"
            assert out.convert("RGB").tobytes() != before
        for quality in (0, 96, -1):
            with pytest.raises(ValueError):
                gen.apply_jpeg_compression(src, quality, tmp_path / "x.jpg")

    @pytest.mark.parametrize("ratio", [0.85, 1.15])
    def test_stretch_scales_width_only(self, gen, records, tmp_path, ratio) -> None:
        src = records[0].path
        with Image.open(src) as im:
            w, h = im.size
        with Image.open(gen.apply_aspect_stretch(src, ratio, tmp_path / "s.png")) as out:
            nw, nh = out.size
        assert nh == h
        assert nw == pytest.approx(w * ratio, abs=1.0)
        assert nw / nh == pytest.approx((w / h) * ratio, abs=1.0 / h)
        with pytest.raises(ValueError):
            gen.apply_aspect_stretch(src, 0.0, tmp_path / "x.png")

    def test_missing_source_raises(self, gen, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            gen.apply_crop(tmp_path / "ghost.jpg", 0.25, tmp_path / "x.png")

    def test_dispatch_covers_every_attack_type(self, gen, records, tmp_path) -> None:
        specs = [
            AttackSpec("crop_10", crop_fraction=0.10),
            AttackSpec("crop_25", crop_fraction=0.25),
            AttackSpec("crop_50", crop_fraction=0.50),
            AttackSpec("jpeg_q30", jpeg_quality=30),
            AttackSpec("stretch_minus15", stretch_ratio=0.85),
            AttackSpec("stretch_plus15", stretch_ratio=1.15),
        ]
        assert [s.attack_type for s in specs] == list(ALL_ATTACKS)
        for spec in specs:
            ext = ".jpg" if spec.attack_type.startswith("jpeg") else ".png"
            out = gen.apply_attack(records[0].path, spec, tmp_path / f"{spec.attack_type}{ext}")
            assert out.is_file() and out.stat().st_size > 0

    def test_dispatch_rejects_bad_specs(self, gen, records, tmp_path) -> None:
        with pytest.raises(ValueError, match="Unsupported attack_type"):
            gen.apply_attack(records[0].path, AttackSpec("rotate_90"), tmp_path / "x.png")
        with pytest.raises(ValueError, match="crop_fraction"):
            gen.apply_attack(records[0].path, AttackSpec("crop_25"), tmp_path / "x.png")

    def test_specs_match_the_config_catalogue(self, gen) -> None:
        assert [s.attack_type for s in gen.build_attack_specs()] == list(ALL_ATTACKS)

    def test_benchmark_is_stratified_and_on_disk(self, gen, records) -> None:
        pairs = gen.generate_benchmark(records, num_pairs=60)
        assert len(pairs) == 60
        assert len({p.query_path for p in pairs}) == 60
        counts: dict[str, int] = {}
        for p in pairs:
            assert p.is_duplicate is True and p.attack is not None
            assert p.query_id == p.target_id
            assert p.query_path.is_file() and p.target_path.is_file()
            counts[p.attack.attack_type] = counts.get(p.attack.attack_type, 0) + 1
        assert counts == dict.fromkeys(ALL_ATTACKS, 10)

    def test_uneven_split_still_covers_every_attack(self, gen, records) -> None:
        pairs = gen.generate_benchmark(records, num_pairs=20)
        counts: dict[str, int] = {}
        for p in pairs:
            counts[p.attack.attack_type] = counts.get(p.attack.attack_type, 0) + 1
        assert len(pairs) == 20 and len(counts) == 6
        assert sorted(counts.values()) == [3, 3, 3, 3, 4, 4]

    def test_benchmark_is_reproducible(self, tmp_path, records) -> None:
        a = SyntheticAttackGenerator(tmp_path / "a", random_seed=11).generate_benchmark(records, 24)
        b = SyntheticAttackGenerator(tmp_path / "b", random_seed=11).generate_benchmark(records, 24)
        assert [(p.query_id, p.attack) for p in a] == [(p.query_id, p.attack) for p in b]

    def test_benchmark_rejects_bad_input(self, gen, records) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            gen.generate_benchmark([], num_pairs=12)
        with pytest.raises(ValueError, match="at least 6"):
            gen.generate_benchmark(records, num_pairs=5)

    def test_manifest_round_trip_keeps_the_attack(self, gen, records, tmp_path) -> None:
        pairs = gen.generate_benchmark(records, num_pairs=18)
        out = tmp_path / "benchmarks" / "synthetic_infringement.jsonl"
        gen.save_pairs(pairs, out)
        assert SyntheticAttackGenerator.load_pairs(out) == pairs
        with pytest.raises(FileNotFoundError):
            SyntheticAttackGenerator.load_pairs(tmp_path / "missing.jsonl")


# ------------------------------------------------------------------- pipeline


def test_full_member1_pipeline(corpus: Path, hierarchy: Path, tmp_path: Path) -> None:
    """Scan -> metadata -> negatives -> attacked duplicates, all on disk."""
    artifacts = tmp_path / "artifacts"
    loader = ImageNetLoader(corpus, hierarchy)
    records = loader.scan_corpus()
    loader.save_metadata(records, artifacts / "image_records.jsonl")
    reloaded = ImageNetLoader.load_metadata(artifacts / "image_records.jsonl")
    assert reloaded == records

    sampler = NegativeSampler(42)
    negatives = sampler.sample_distinct_subtree_pairs(reloaded, 80)
    sampler.save_pairs(negatives, artifacts / "benchmarks" / "true_negatives.jsonl")

    gen = SyntheticAttackGenerator(artifacts / "benchmarks" / "attacks", random_seed=42)
    duplicates = gen.generate_benchmark(reloaded, num_pairs=36)
    gen.save_pairs(duplicates, artifacts / "benchmarks" / "synthetic_infringement.jsonl")

    assert len(negatives) == 80 and all(not p.is_duplicate for p in negatives)
    assert len(duplicates) == 36 and all(p.is_duplicate for p in duplicates)
    for pair in negatives + duplicates:
        assert pair.query_path.is_file() and pair.target_path.is_file()
