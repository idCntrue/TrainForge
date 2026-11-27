import json
import random
from pathlib import Path

import pytest
import yaml
from PIL import Image

from yolo_factory.common.hashing import sha256_file
from yolo_factory.config.models import TaskConfig
from yolo_factory.datasets.release import release_dataset
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import AnnotationExport, DatasetRelease, Task


class RecordingDvc:
    def __init__(self) -> None:
        self.paths: list[Path] = []

    def add(self, path: Path) -> None:
        assert path.exists()
        assert not path.name.endswith(".staging")
        self.paths.append(path)


def _write_sample_image(path: Path, seed: int) -> None:
    """Distinct low-frequency pattern; flat colours all hash identically.

    The release path now merges perceptually identical images before splitting,
    so fixtures that need independent source groups must actually look
    different to a perceptual hash.
    """
    rng = random.Random(seed)
    blocks = Image.new("L", (8, 8))
    blocks.putdata([rng.randrange(256) for _ in range(64)])
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks.resize((64, 64), Image.NEAREST).convert("RGB").save(path)


def _shift_brightness(source: Path, destination: Path, delta: int = 5) -> None:
    """Same scene, different bytes: perceptual distance 0, SHA differs."""
    with Image.open(source) as image:
        shifted = image.convert("RGB").point(lambda value: min(255, max(0, value + delta)))
        shifted.save(destination)


def _arrange(tmp_path: Path) -> tuple[TaskConfig, object, Path]:
    storage = tmp_path / "storage"
    extracted = storage / "annotation-exports" / "lights" / "rf" / "1" / "extracted"
    colors = {"train": (255, 0, 0), "val": (0, 255, 0), "test": (0, 0, 255)}
    for split in ("train", "val", "test"):
        image = extracted / split / "images" / f"{split}.jpg"
        label = extracted / split / "labels" / f"{split}.txt"
        image.parent.mkdir(parents=True)
        label.parent.mkdir(parents=True)
        Image.new("RGB", (16, 16), colors[split]).save(image)
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    task = TaskConfig(
        task_id="lights",
        task_type="detect",
        classes=["red"],
        annotation_format="yolo-detect",
    )
    registry = create_registry(tmp_path / "registry.db")
    with session_scope(registry) as session:
        session.add(Task(id="lights", task_type="detect", annotation_format="yolo-detect", classes_json=json.dumps(["red"])))
    with session_scope(registry) as session:
        session.add(AnnotationExport(id="annotation-lights-rf-1", task_id="lights", provider_project="rf", provider_version="1", zip_path="annotation-exports/lights/rf/1/original.zip", sha256="a" * 64))
    return task, registry, storage


def test_releases_standard_immutable_dataset(tmp_path: Path) -> None:
    task, registry, storage = _arrange(tmp_path)
    dvc = RecordingDvc()
    result = release_dataset(
        task,
        "annotation-lights-rf-1",
        "1.0.0",
        storage,
        registry,
        dvc,
        display_name="电梯灯数据集",
    )
    assert result.release_path.name == "dataset-v1.0.0"
    assert (result.release_path / "data.yaml").exists()
    assert (result.release_path / "manifest.yaml").exists()
    assert (result.release_path / "checksums.sha256").exists()
    assert (result.release_path / "validation-report.json").exists()
    assert dvc.paths == [result.release_path]
    with session_scope(registry) as session:
        release = session.get(DatasetRelease, result.release_id)
        assert release.status == "published"
        assert release.display_name == "电梯灯数据集"

    with pytest.raises(ValueError, match="already exists"):
        release_dataset(
            task,
            "annotation-lights-rf-1",
            "1.0.0",
            storage,
            registry,
            dvc,
            display_name="电梯灯数据集",
        )


def test_rejects_invalid_semantic_version(tmp_path: Path) -> None:
    task, registry, storage = _arrange(tmp_path)
    with pytest.raises(ValueError, match="semantic version"):
        release_dataset(
            task,
            "annotation-lights-rf-1",
            "latest",
            storage,
            registry,
            RecordingDvc(),
            display_name="电梯灯数据集",
        )


def test_single_split_release_reuses_train_for_smoke_validation(tmp_path: Path) -> None:
    task, registry, storage = _arrange(tmp_path)
    extracted = storage / "annotation-exports" / "lights" / "rf" / "1" / "extracted"
    for split in ("val", "test"):
        import shutil
        shutil.rmtree(extracted / split)

    result = release_dataset(
        task,
        "annotation-lights-rf-1",
        "0.1.0",
        storage,
        registry,
        RecordingDvc(),
        display_name="电梯灯数据集",
    )
    data = yaml.safe_load((result.release_path / "data.yaml").read_text(encoding="utf-8"))

    assert data["train"] == "train/images"
    assert data["val"] == "train/images"
    assert data["test"] == "train/images"


def test_releases_native_source_index_with_requested_split_ratios(tmp_path: Path) -> None:
    task, registry, storage = _arrange(tmp_path)
    extracted = storage / "annotation-exports" / "lights" / "rf" / "1" / "extracted"
    import shutil
    shutil.rmtree(extracted)
    entries = []
    for index in range(10):
        image = extracted / "train" / "images" / f"sample-{index}.jpg"
        label = extracted / "train" / "labels" / f"sample-{index}.txt"
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        _write_sample_image(image, index)
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        entries.append({"frame_id": f"frame-{index}", "image_name": image.name, "source_group": f"video-{index}"})
    (extracted / "source-index.json").write_text(json.dumps(entries), encoding="utf-8")

    result = release_dataset(
        task, "annotation-lights-rf-1", "2.0.0", storage, registry, RecordingDvc(),
        display_name="电梯灯数据集",
        split_ratios={"train": 70, "val": 20, "test": 10}, split_seed=42,
    )
    manifest = __import__("yaml").safe_load((result.release_path / "manifest.yaml").read_text(encoding="utf-8"))

    assert manifest["split_counts"] == {"train": 7, "val": 2, "test": 1}
    assert manifest["requested_ratios"] == {"train": 70, "val": 20, "test": 10}
    assert sum(len(list((result.release_path / split / "images").glob("*"))) for split in ("train", "val", "test")) == 10
    split_index = json.loads((result.release_path / "split-index.json").read_text(encoding="utf-8"))
    assert split_index["strategy"] == "grouped-stratified"
    assert manifest["split_positive_counts"] == {"train": 7, "val": 2, "test": 1}
    assert len(split_index["samples"]) == 10


def test_incremental_release_freezes_eval_splits_and_adds_new_samples_to_train(tmp_path: Path) -> None:
    task, registry, storage = _arrange(tmp_path)
    extracted = storage / "annotation-exports" / "lights" / "rf" / "1" / "extracted"
    import shutil
    shutil.rmtree(extracted)
    entries = []
    for index in range(6):
        image = extracted / "train" / "images" / f"sample-{index}.jpg"
        label = extracted / "train" / "labels" / f"sample-{index}.txt"
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        _write_sample_image(image, index)
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        entries.append({"frame_id": f"frame-{index}", "image_name": image.name, "source_group": f"video-{index}"})
    (extracted / "source-index.json").write_text(json.dumps(entries), encoding="utf-8")
    baseline = release_dataset(
        task, "annotation-lights-rf-1", "1.0.0", storage, registry, RecordingDvc(),
        display_name="基准", split_ratios={"train": 50, "val": 25, "test": 25},
    )
    baseline_index = json.loads((baseline.release_path / "split-index.json").read_text(encoding="utf-8"))
    eval_hashes = {
        split: {
            path.name: sha256_file(path)
            for path in (baseline.release_path / split).rglob("*")
            if path.is_file()
        }
        for split in ("val", "test")
    }

    second_root = storage / "annotation-exports" / "lights" / "native" / "2" / "extracted"
    shutil.copytree(extracted, second_root)
    new_image = second_root / "train" / "images" / "hard-negative.jpg"
    Image.new("RGB", (16, 16), (250, 250, 250)).save(new_image)
    (second_root / "train" / "labels" / "hard-negative.txt").write_text("", encoding="utf-8")
    entries.append({"frame_id": "hard-negative", "image_name": new_image.name, "source_group": "feedback-batch-1"})
    (second_root / "source-index.json").write_text(json.dumps(entries), encoding="utf-8")
    with session_scope(registry) as session:
        session.add(AnnotationExport(
            id="annotation-lights-native-2", task_id="lights", provider_project="native",
            provider_version="2", zip_path="annotation-exports/lights/native/2/original.zip", sha256="b" * 64,
        ))

    result = release_dataset(
        task, "annotation-lights-native-2", "1.0.1", storage, registry, RecordingDvc(),
        display_name="增量", split_mode="incremental_train_only",
        base_release_id=baseline.release_id,
    )

    assert (result.release_path / "train" / "images" / "hard-negative.jpg").is_file()
    assert (result.release_path / "train" / "labels" / "hard-negative.txt").read_bytes() == b""
    for split in ("val", "test"):
        assert {
            path.name: sha256_file(path)
            for path in (result.release_path / split).rglob("*")
            if path.is_file()
        } == eval_hashes[split]
    incremental_index = json.loads((result.release_path / "split-index.json").read_text(encoding="utf-8"))
    assert incremental_index["strategy"] == "incremental-train-only"
    assert incremental_index["base_release_id"] == baseline.release_id
    assignments = {sample["frame_id"]: sample for sample in incremental_index["samples"]}
    assert assignments["hard-negative"]["split"] == "train"
    assert assignments["hard-negative"]["assignment_reason"] == "new-training-sample"
    for sample in baseline_index["samples"]:
        assert assignments[sample["frame_id"]]["split"] == sample["split"]


def test_incremental_release_rejects_new_sample_from_frozen_eval_source_group(tmp_path: Path) -> None:
    task, registry, storage = _arrange(tmp_path)
    extracted = storage / "annotation-exports" / "lights" / "rf" / "1" / "extracted"
    import shutil
    shutil.rmtree(extracted)
    entries = []
    for index in range(6):
        image = extracted / "train" / "images" / f"sample-{index}.jpg"
        label = extracted / "train" / "labels" / f"sample-{index}.txt"
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        _write_sample_image(image, index)
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        entries.append({"frame_id": f"frame-{index}", "image_name": image.name, "source_group": f"video-{index}"})
    (extracted / "source-index.json").write_text(json.dumps(entries), encoding="utf-8")
    baseline = release_dataset(
        task, "annotation-lights-rf-1", "1.0.0", storage, registry, RecordingDvc(),
        display_name="基准", split_ratios={"train": 50, "val": 25, "test": 25},
    )
    baseline_index = json.loads((baseline.release_path / "split-index.json").read_text(encoding="utf-8"))
    eval_group = next(sample["source_group"] for sample in baseline_index["samples"] if sample["split"] != "train")

    second_root = storage / "annotation-exports" / "lights" / "native" / "2" / "extracted"
    shutil.copytree(extracted, second_root)
    new_image = second_root / "train" / "images" / "leaking.jpg"
    Image.new("RGB", (16, 16), "white").save(new_image)
    (second_root / "train" / "labels" / "leaking.txt").write_text("", encoding="utf-8")
    entries.append({"frame_id": "leaking", "image_name": new_image.name, "source_group": eval_group})
    (second_root / "source-index.json").write_text(json.dumps(entries), encoding="utf-8")
    with session_scope(registry) as session:
        session.add(AnnotationExport(
            id="annotation-lights-native-2", task_id="lights", provider_project="native",
            provider_version="2", zip_path="annotation-exports/lights/native/2/original.zip", sha256="b" * 64,
        ))

    with pytest.raises(ValueError, match="frozen val/test source group"):
        release_dataset(
            task, "annotation-lights-native-2", "1.0.1", storage, registry, RecordingDvc(),
            display_name="增量", split_mode="incremental_train_only",
            base_release_id=baseline.release_id,
        )


def test_perceptual_duplicates_share_one_split(tmp_path: Path) -> None:
    task, registry, storage = _arrange(tmp_path)
    extracted = storage / "annotation-exports" / "lights" / "rf" / "1" / "extracted"
    import shutil
    shutil.rmtree(extracted)
    entries = []
    for index in range(12):
        image = extracted / "train" / "images" / f"sample-{index}.jpg"
        label = extracted / "train" / "labels" / f"sample-{index}.txt"
        _write_sample_image(image, index)
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        entries.append({"frame_id": f"frame-{index}", "image_name": image.name, "source_group": f"video-{index}"})
    # Same scene as sample-0, but a different file, hash and source group:
    # the exact-duplicate guard cannot see it, only the perceptual one can.
    _shift_brightness(
        extracted / "train" / "images" / "sample-0.jpg",
        extracted / "train" / "images" / "sample-11.jpg",
    )
    (extracted / "source-index.json").write_text(json.dumps(entries), encoding="utf-8")

    result = release_dataset(
        task, "annotation-lights-rf-1", "3.0.0", storage, registry, RecordingDvc(),
        display_name="电梯灯数据集",
        split_ratios={"train": 70, "val": 20, "test": 10}, split_seed=42,
    )

    split_index = json.loads((result.release_path / "split-index.json").read_text(encoding="utf-8"))
    samples = {sample["frame_id"]: sample for sample in split_index["samples"]}
    assert samples["frame-0"]["split"] == samples["frame-11"]["split"]
    assert samples["frame-0"]["source_group"] == samples["frame-11"]["source_group"] == "video-0"

    manifest = yaml.safe_load((result.release_path / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["grouping_strategy"] == "source-group+perceptual-hash"
    assert manifest["perceptual_grouping"] == {
        "max_hamming_distance": 6,
        "samples": 12,
        "source_groups": 12,
        "effective_groups": 11,
        "merged_groups": 1,
    }
    assert len(samples) == 12


def test_incremental_release_rejects_perceptual_duplicate_of_frozen_eval_image(tmp_path: Path) -> None:
    task, registry, storage = _arrange(tmp_path)
    extracted = storage / "annotation-exports" / "lights" / "rf" / "1" / "extracted"
    import shutil
    shutil.rmtree(extracted)
    entries = []
    for index in range(6):
        image = extracted / "train" / "images" / f"sample-{index}.jpg"
        label = extracted / "train" / "labels" / f"sample-{index}.txt"
        _write_sample_image(image, index)
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        entries.append({"frame_id": f"frame-{index}", "image_name": image.name, "source_group": f"video-{index}"})
    (extracted / "source-index.json").write_text(json.dumps(entries), encoding="utf-8")
    baseline = release_dataset(
        task, "annotation-lights-rf-1", "1.0.0", storage, registry, RecordingDvc(),
        display_name="基准", split_ratios={"train": 50, "val": 25, "test": 25},
    )
    frozen_eval_image = next((baseline.release_path / "val" / "images").glob("*"))

    second_root = storage / "annotation-exports" / "lights" / "native" / "2" / "extracted"
    shutil.copytree(extracted, second_root)
    re_shot = second_root / "train" / "images" / "re-shot.jpg"
    _shift_brightness(frozen_eval_image, re_shot)
    (second_root / "train" / "labels" / "re-shot.txt").write_text("", encoding="utf-8")
    entries.append({"frame_id": "re-shot", "image_name": re_shot.name, "source_group": "feedback-batch-9"})
    (second_root / "source-index.json").write_text(json.dumps(entries), encoding="utf-8")
    with session_scope(registry) as session:
        session.add(AnnotationExport(
            id="annotation-lights-native-2", task_id="lights", provider_project="native",
            provider_version="2", zip_path="annotation-exports/lights/native/2/original.zip", sha256="b" * 64,
        ))

    with pytest.raises(ValueError, match="perceptually identical to frozen"):
        release_dataset(
            task, "annotation-lights-native-2", "1.0.1", storage, registry, RecordingDvc(),
            display_name="增量", split_mode="incremental_train_only",
            base_release_id=baseline.release_id,
        )
