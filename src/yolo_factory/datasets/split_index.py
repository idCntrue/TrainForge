import json
from pathlib import Path

from yolo_factory.common.hashing import sha256_file


SPLITS = ("train", "val", "test")


def write_split_index(
    path: Path,
    *,
    strategy: str,
    samples: list[dict],
    base_release_id: str | None = None,
) -> None:
    payload = {
        "schema_version": 1,
        "strategy": strategy,
        "base_release_id": base_release_id,
        "samples": sorted(samples, key=lambda item: (item["split"], item["frame_id"])),
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_split_index(release_root: Path, current_entries: list[dict] | None = None) -> dict:
    path = release_root / "split-index.json"
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1 or not isinstance(payload.get("samples"), list):
            raise ValueError(f"invalid split index: {path}")
        return payload

    # Backward compatibility for releases created before split-index.json existed.
    entries_by_name = {
        entry.get("image_name"): entry
        for entry in (current_entries or [])
        if isinstance(entry, dict) and entry.get("image_name")
    }
    samples: list[dict] = []
    for split in SPLITS:
        images_root = release_root / split / "images"
        if not images_root.is_dir():
            continue
        for image_path in sorted(path for path in images_root.rglob("*") if path.is_file()):
            entry = entries_by_name.get(image_path.name, {})
            samples.append(
                {
                    "frame_id": entry.get("frame_id", f"legacy:{image_path.name}"),
                    "image_name": image_path.name,
                    "image_sha256": sha256_file(image_path),
                    "source_group": entry.get("source_group", f"legacy:{image_path.name}"),
                    "split": split,
                    "assignment_reason": "legacy-release",
                    "first_assigned_release": None,
                }
            )
    return {
        "schema_version": 1,
        "strategy": "legacy-existing-layout",
        "base_release_id": None,
        "samples": samples,
    }
