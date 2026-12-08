from pathlib import Path

from PIL import Image

from src.core.types import ImageRecord
from src.data.imagenet_loader import ImageNetLoader
from src.data.negative_sampler import NegativeSampler
from src.data.synthetic_attacks import SyntheticAttackGenerator


def test_loader_scan_metadata_and_batches(tmp_path: Path) -> None:
    imagenet = tmp_path / "imagenet"
    (imagenet / "n02084071").mkdir(parents=True)
    (imagenet / "n02121808").mkdir(parents=True)
    Image.new("RGB", (40, 30), "red").save(imagenet / "n02084071" / "b.JPEG")
    Image.new("RGB", (40, 30), "blue").save(imagenet / "n02084071" / "a.JPEG")
    Image.new("RGB", (40, 30), "green").save(imagenet / "n02121808" / "c.JPEG")

    hierarchy = tmp_path / "wordnet.txt"
    hierarchy.write_text("n02084071 animal\nn02121808 animal\n", encoding="utf-8")

    loader = ImageNetLoader(imagenet, hierarchy)
    records = loader.scan_corpus()
    assert [record.image_id for record in records] == [0, 1, 2]
    assert all(record.path.is_file() for record in records)
    assert all(record.top_subtree == "animal" for record in records)

    metadata = tmp_path / "artifacts" / "image_records.jsonl"
    loader.save_metadata(records, metadata)
    assert ImageNetLoader.load_metadata(metadata) == records
    assert list(loader.iter_batches(records, 2)) == [records[:2], records[2:]]


def test_negative_sampler_round_trip_and_invariants(tmp_path: Path) -> None:
    records = [
        ImageRecord(0, tmp_path / "a.jpg", "n02084071", "animal"),
        ImageRecord(1, tmp_path / "b.jpg", "n02121808", "animal"),
        ImageRecord(2, tmp_path / "c.jpg", "n12345678", "plant"),
    ]
    sampler = NegativeSampler(random_seed=7)
    pairs = sampler.sample_distinct_subtree_pairs(records, num_pairs=2)

    assert len(pairs) == 2
    assert all(not pair.is_duplicate and pair.attack is None for pair in pairs)
    assert all(records[pair.query_id].top_subtree != records[pair.target_id].top_subtree for pair in pairs)

    manifest = tmp_path / "negative_pairs.jsonl"
    sampler.save_pairs(pairs, manifest)
    assert sampler.load_pairs(manifest) == pairs


def test_synthetic_attacks_preserve_contract(tmp_path: Path) -> None:
    source = tmp_path / "source.jpg"
    Image.new("RGB", (80, 60), "purple").save(source)
    record = ImageRecord(0, source, "n02084071", "animal")

    generator = SyntheticAttackGenerator(output_dir=tmp_path / "attacks", random_seed=42)
    crop = tmp_path / "crop.jpg"
    assert generator.apply_crop(source, 0.25, crop).exists()
    with Image.open(crop) as image:
        assert image.size != (80, 60)

    jpeg = tmp_path / "q30.jpg"
    assert generator.apply_jpeg_compression(source, 30, jpeg).exists()
    with Image.open(jpeg) as image:
        assert image.size == (80, 60)

    stretch = tmp_path / "stretch.jpg"
    assert generator.apply_aspect_stretch(source, 1.15, stretch).exists()
    with Image.open(stretch) as image:
        assert image.size == (92, 60)

    pairs = generator.generate_benchmark([record], num_pairs=6)
    assert len(pairs) == 6
    assert len({pair.attack.attack_type for pair in pairs if pair.attack}) == 6
    assert all(pair.target_id == record.image_id and pair.query_id == record.image_id for pair in pairs)
    assert all(pair.query_path.exists() and pair.target_path == source for pair in pairs)
