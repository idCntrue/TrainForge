import shutil
from pathlib import Path

from yolo_factory.common.hashing import sha256_file
from yolo_factory.datasets.perceptual_groups import (
    DEFAULT_MAX_HAMMING_DISTANCE,
    perceptual_hash,
)
from yolo_factory.datasets.split_index import read_split_index, write_split_index


def _source_paths(source_root: Path, entry: dict) -> tuple[Path, Path]:
    image = source_root / "train" / "images" / entry["image_name"]
    label = source_root / "train" / "labels" / f"{Path(entry['image_name']).stem}.txt"
    if not image.is_file():
        raise ValueError(f"annotation source image is missing: {entry['image_name']}")
    if not label.is_file():
        raise ValueError(f"annotation source label is missing: {label.name}")
    return image, label


def _copy_sample(image: Path, label: Path, destination: Path, split: str) -> None:
    target_image = destination / split / "images" / image.name
    target_label = destination / split / "labels" / label.name
    target_image.parent.mkdir(parents=True, exist_ok=True)
    target_label.parent.mkdir(parents=True, exist_ok=True)
    if target_image.exists() or target_label.exists():
        raise ValueError(f"duplicate dataset filename: {image.name}")
    shutil.copy2(image, target_image)
    shutil.copy2(label, target_label)


def build_incremental_release(
    *,
    source_root: Path,
    base_release_root: Path,
    destination: Path,
    base_release_id: str,
    version: str,
    max_hamming_distance: int = DEFAULT_MAX_HAMMING_DISTANCE,
) -> dict:
    source_index_path = source_root / "source-index.json"
    if not source_index_path.is_file():
        raise ValueError("incremental release requires source-index.json")
    import json

    entries = json.loads(source_index_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("invalid source-index.json")
    current_by_frame = {entry["frame_id"]: entry for entry in entries}
    base_index = read_split_index(base_release_root, entries)
    base_samples = base_index["samples"]
    base_by_frame = {sample["frame_id"]: sample for sample in base_samples}

    eval_groups = {
        sample["source_group"]
        for sample in base_samples
        if sample["split"] in {"val", "test"}
    }
    eval_hashes = {
        sample.get("image_sha256")
        for sample in base_samples
        if sample["split"] in {"val", "test"} and sample.get("image_sha256")
    }
    for split in ("val", "test"):
        source_split = base_release_root / split
        if source_split.is_dir():
            shutil.copytree(source_split, destination / split)

    # New samples may only enter train, but a re-shot of a frozen eval scene
    # (same picture, new bytes) would still leak: SHA equality does not catch
    # it, perceptual near-duplication does.  Hash the frozen eval images once,
    # and only when there is actually something new to check.
    new_entries = [entry for entry in entries if entry["frame_id"] not in base_by_frame]
    frozen_eval_hashes: list[tuple[str, Path, int]] = []
    if new_entries:
        for split in ("val", "test"):
            images_root = base_release_root / split / "images"
            if not images_root.is_dir():
                continue
            for image_path in sorted(path for path in images_root.rglob("*") if path.is_file()):
                frozen_eval_hashes.append((split, image_path, perceptual_hash(image_path)))

    output_samples: list[dict] = []
    updated_train_labels = 0
    inherited_train = 0
    for sample in base_samples:
        split = sample["split"]
        if split != "train":
            output_samples.append({
                **sample,
                "assignment_reason": "inherited",
            })
            continue
        inherited_train += 1
        entry = current_by_frame.get(sample["frame_id"])
        if entry is None:
            image = base_release_root / "train" / "images" / sample["image_name"]
            label = base_release_root / "train" / "labels" / f"{Path(sample['image_name']).stem}.txt"
            output = dict(sample)
        else:
            image, label = _source_paths(source_root, entry)
            base_label = base_release_root / "train" / "labels" / f"{Path(sample['image_name']).stem}.txt"
            if base_label.is_file() and sha256_file(base_label) != sha256_file(label):
                updated_train_labels += 1
            output = {
                **sample,
                "image_name": image.name,
                "source_group": entry["source_group"],
                "image_sha256": entry.get("image_sha256") or sha256_file(image),
                "label_sha256": entry.get("label_sha256") or sha256_file(label),
            }
        _copy_sample(image, label, destination, "train")
        output_samples.append({**output, "assignment_reason": "inherited"})

    new_train = 0
    for entry in new_entries:
        if entry["source_group"] in eval_groups:
            raise ValueError(
                f"new sample {entry['frame_id']} belongs to frozen val/test source group "
                f"{entry['source_group']}"
            )
        image, label = _source_paths(source_root, entry)
        image_hash = entry.get("image_sha256") or sha256_file(image)
        if image_hash in eval_hashes:
            raise ValueError(
                f"new sample {entry['frame_id']} duplicates a frozen val/test image"
            )
        sample_phash = perceptual_hash(image)
        for split, frozen_path, frozen_phash in frozen_eval_hashes:
            if (sample_phash ^ frozen_phash).bit_count() <= max_hamming_distance:
                raise ValueError(
                    f"new sample {entry['frame_id']} is perceptually identical to frozen "
                    f"{split} image {frozen_path.name}"
                )
        _copy_sample(image, label, destination, "train")
        new_train += 1
        output_samples.append({
            "frame_id": entry["frame_id"],
            "image_name": image.name,
            "source_group": entry["source_group"],
            "image_sha256": image_hash,
            "label_sha256": entry.get("label_sha256") or sha256_file(label),
            "split": "train",
            "assignment_reason": "new-training-sample",
            "first_assigned_release": version,
        })

    write_split_index(
        destination / "split-index.json",
        strategy="incremental-train-only",
        base_release_id=base_release_id,
        samples=output_samples,
    )
    counts = {
        split: sum(1 for sample in output_samples if sample["split"] == split)
        for split in ("train", "val", "test")
    }
    total = sum(counts.values())
    return {
        "split_strategy": "incremental-train-only",
        "base_release_id": base_release_id,
        "split_counts": counts,
        "actual_ratios": {
            split: (count / total * 100 if total else 0.0)
            for split, count in counts.items()
        },
        "grouping_strategy": "sticky-source-group+perceptual-eval-check",
        "perceptual_leakage_check": {
            "max_hamming_distance": max_hamming_distance,
            "frozen_eval_images": len(frozen_eval_hashes),
            "new_samples_checked": len(new_entries),
        },
        "split_index": "split-index.json",
        "increment": {
            "inherited_train": inherited_train,
            "new_train": new_train,
            "updated_train_labels": updated_train_labels,
            "inherited_val": counts["val"],
            "inherited_test": counts["test"],
            "skipped_duplicates": 0,
            "source_conflicts": 0,
        },
    }
