import random
from pathlib import Path

import pytest
from PIL import Image

from yolo_factory.datasets.perceptual_groups import (
    merge_perceptual_duplicates,
    perceptual_hash,
)


def _write_pattern(path: Path, seed: int) -> None:
    rng = random.Random(seed)
    blocks = Image.new("L", (8, 8))
    blocks.putdata([rng.randrange(256) for _ in range(64)])
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks.resize((64, 64), Image.NEAREST).convert("RGB").save(path)


def _shift_brightness(source: Path, destination: Path, delta: int = 5) -> None:
    with Image.open(source) as image:
        shifted = image.convert("RGB").point(lambda value: min(255, max(0, value + delta)))
        shifted.save(destination)


def test_merges_near_duplicates_across_source_groups(tmp_path: Path) -> None:
    images = tmp_path / "train" / "images"
    _write_pattern(images / "a.jpg", 1)
    _shift_brightness(images / "a.jpg", images / "b.jpg")
    _write_pattern(images / "c.jpg", 2)
    entries = [
        {"frame_id": "frame-a", "image_name": "a.jpg", "source_group": "video-a"},
        {"frame_id": "frame-b", "image_name": "b.jpg", "source_group": "video-b"},
        {"frame_id": "frame-c", "image_name": "c.jpg", "source_group": "video-c"},
    ]

    grouping = merge_perceptual_duplicates(entries, tmp_path)

    assert grouping.groups["frame-a"] == grouping.groups["frame-b"] == "video-a"
    assert grouping.groups["frame-c"] == "video-c"
    assert grouping.summary() == {
        "max_hamming_distance": 6,
        "samples": 3,
        "source_groups": 3,
        "effective_groups": 2,
        "merged_groups": 1,
    }


def test_keeps_one_source_group_together_even_without_visual_match(tmp_path: Path) -> None:
    images = tmp_path / "train" / "images"
    _write_pattern(images / "a.jpg", 1)
    _write_pattern(images / "b.jpg", 2)
    entries = [
        {"frame_id": "frame-a", "image_name": "a.jpg", "source_group": "video-shared"},
        {"frame_id": "frame-b", "image_name": "b.jpg", "source_group": "video-shared"},
    ]

    grouping = merge_perceptual_duplicates(entries, tmp_path)

    assert set(grouping.groups.values()) == {"video-shared"}
    assert grouping.effective_groups == 1


def test_is_deterministic_for_the_same_input(tmp_path: Path) -> None:
    images = tmp_path / "train" / "images"
    _write_pattern(images / "a.jpg", 3)
    _shift_brightness(images / "a.jpg", images / "b.jpg")
    _write_pattern(images / "c.jpg", 4)
    entries = [
        {"frame_id": "frame-a", "image_name": "a.jpg", "source_group": "video-b"},
        {"frame_id": "frame-b", "image_name": "b.jpg", "source_group": "video-a"},
        {"frame_id": "frame-c", "image_name": "c.jpg", "source_group": "video-c"},
    ]

    first = merge_perceptual_duplicates(entries, tmp_path)
    second = merge_perceptual_duplicates(list(reversed(entries)), tmp_path)

    assert first.groups == second.groups
    assert first.groups["frame-a"] == first.groups["frame-b"] == "video-a"


def test_rejects_unreadable_image(tmp_path: Path) -> None:
    images = tmp_path / "train" / "images"
    images.mkdir(parents=True)
    (images / "broken.jpg").write_bytes(b"not an image")
    entries = [{"frame_id": "frame-broken", "image_name": "broken.jpg", "source_group": "video-a"}]

    with pytest.raises(ValueError, match="unable to hash dataset image: broken.jpg"):
        merge_perceptual_duplicates(entries, tmp_path)


def test_empty_input_returns_empty_grouping(tmp_path: Path) -> None:
    grouping = merge_perceptual_duplicates([], tmp_path)

    assert grouping.groups == {}
    assert grouping.summary()["samples"] == 0


def test_perceptual_hash_is_stable_across_reads(tmp_path: Path) -> None:
    image = tmp_path / "pattern.png"
    _write_pattern(image, 7)

    assert perceptual_hash(image) == perceptual_hash(image)
