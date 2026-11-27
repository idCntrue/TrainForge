"""Group source groups that contain perceptually near-identical images.

Static image imports give every uploaded file its own source group
(``image-source-<uuid>``), so two shots of the same scene can be assigned to
different splits.  The split planner only guarantees that a whole *source
group* stays in one split, which is not enough when the groups themselves are
near-duplicates: the validation split then contains frames the model has
already seen in training and mAP comes out inflated.

Before the planner runs, images whose perceptual hashes are within
``max_hamming_distance`` are unioned into one group.  The threshold defaults to
the value the frame de-duplicator already uses (``frames/deduplication.py``)
and was checked against the real otis image batches (1477 uploads): at 6 the
largest merged cluster held 23 images and 332 images were merged out of 1477;
at 10 hash chaining produced a single 250-image cluster, which is why the
looser threshold is not used.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import imagehash
from PIL import Image, UnidentifiedImageError


# Matches ``find_duplicate_groups``' default so a pair that the manual
# de-duplication endpoint calls "duplicate" is also kept in one split.
DEFAULT_MAX_HAMMING_DISTANCE = 6


@dataclass(frozen=True)
class PerceptualGrouping:
    """Effective source group per frame, plus the size of the merge."""

    groups: dict[str, str]
    max_hamming_distance: int
    samples: int
    source_groups: int
    effective_groups: int

    def summary(self) -> dict:
        return {
            "max_hamming_distance": self.max_hamming_distance,
            "samples": self.samples,
            "source_groups": self.source_groups,
            "effective_groups": self.effective_groups,
            "merged_groups": self.source_groups - self.effective_groups,
        }


def perceptual_hash(path: Path) -> int:
    """64-bit perceptual hash; raises ValueError when the image cannot be read."""
    try:
        with Image.open(path) as image:
            digest = imagehash.phash(image.convert("RGB"))
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"unable to hash dataset image: {path.name}") from exc
    return int(str(digest), 16)


def merge_perceptual_duplicates(
    entries: Sequence[dict],
    source_root: Path,
    *,
    max_hamming_distance: int = DEFAULT_MAX_HAMMING_DISTANCE,
) -> PerceptualGrouping:
    """Union source groups whose images are near-duplicates of each other.

    ``entries`` are source-index rows with ``frame_id``, ``image_name`` and
    ``source_group``.  Images live under ``source_root/train/images``.  The
    effective group of a component is the lexicographically smallest original
    group id in it, so repeated runs on the same input produce the same split
    index.
    """
    if max_hamming_distance < 0:
        raise ValueError("max_hamming_distance must not be negative")
    if not entries:
        return PerceptualGrouping({}, max_hamming_distance, 0, 0, 0)

    hashes = [
        perceptual_hash(source_root / "train" / "images" / entry["image_name"])
        for entry in entries
    ]
    parent = list(range(len(entries)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    # Frames exported from one video already share a group; keep that.
    group_owner: dict[str, int] = {}
    for index, entry in enumerate(entries):
        owner = group_owner.setdefault(entry["source_group"], index)
        if owner != index:
            union(owner, index)

    for left in range(len(entries)):
        left_hash = hashes[left]
        for right in range(left + 1, len(entries)):
            if (left_hash ^ hashes[right]).bit_count() <= max_hamming_distance:
                union(left, right)

    # Deterministic group id: the smallest original group in each component.
    component_group: dict[int, str] = {}
    for index, entry in enumerate(entries):
        root = find(index)
        current = component_group.get(root)
        if current is None or entry["source_group"] < current:
            component_group[root] = entry["source_group"]

    groups = {
        entry["frame_id"]: component_group[find(index)]
        for index, entry in enumerate(entries)
    }
    return PerceptualGrouping(
        groups=groups,
        max_hamming_distance=max_hamming_distance,
        samples=len(entries),
        source_groups=len({entry["source_group"] for entry in entries}),
        effective_groups=len(set(groups.values())),
    )
