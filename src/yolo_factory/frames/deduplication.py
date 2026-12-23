from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import imagehash
from PIL import Image


@dataclass(frozen=True)
class DuplicateGroup:
    canonical: Path
    duplicates: Sequence[Path]


def find_duplicate_groups(
    image_paths: Sequence[Path],
    max_hamming_distance: int = 6,
) -> list[DuplicateGroup]:
    if max_hamming_distance < 0:
        raise ValueError("max_hamming_distance must not be negative")

    canonical_hashes: list[tuple[Path, imagehash.ImageHash]] = []
    grouped: dict[Path, list[Path]] = {}

    for path in sorted(image_paths):
        with Image.open(path) as image:
            perceptual_hash = imagehash.phash(image.convert("RGB"))

        matched_canonical: Path | None = None
        for canonical, canonical_hash in canonical_hashes:
            if perceptual_hash - canonical_hash <= max_hamming_distance:
                matched_canonical = canonical
                break

        if matched_canonical is None:
            canonical_hashes.append((path, perceptual_hash))
            grouped[path] = []
        else:
            grouped[matched_canonical].append(path)

    return [
        DuplicateGroup(canonical=canonical, duplicates=tuple(duplicates))
        for canonical, duplicates in grouped.items()
        if duplicates
    ]


def cached_duplicate_groups(frames: Sequence[tuple[str, str]], root: Path, cache_path: Path, refresh: bool = False) -> list[dict]:
    """Find duplicates among registered frames, reusing results while files are unchanged."""
    import hashlib
    import json
    import os
    import uuid

    entries = []
    root = root.resolve()
    for frame_id, stored_path in frames:
        path = (root / stored_path).resolve()
        try:
            relative = path.relative_to(root).as_posix()
            stat = path.stat()
            if not path.is_file():
                continue
        except (OSError, ValueError):
            continue
        entries.append((frame_id, relative, stat.st_size, stat.st_mtime_ns))
    entries.sort()
    signature = hashlib.sha256(json.dumps(entries, ensure_ascii=False).encode()).hexdigest()
    if not refresh:
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("signature") == signature and isinstance(cached.get("groups"), list):
                return cached["groups"]
        except (OSError, ValueError, AttributeError):
            pass
    path_ids = {root / relative: frame_id for frame_id, relative, _, _ in entries}
    groups = find_duplicate_groups(list(path_ids), 6)
    result = [{
        "canonical": group.canonical.relative_to(root).as_posix(),
        "duplicates": [p.relative_to(root).as_posix() for p in group.duplicates],
        "canonical_frame_id": path_ids[group.canonical],
        "duplicate_frame_ids": [path_ids[p] for p in group.duplicates],
    } for group in groups]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_name(f"{cache_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps({"signature": signature, "groups": result}, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, cache_path)
    finally:
        temporary.unlink(missing_ok=True)
    return result
