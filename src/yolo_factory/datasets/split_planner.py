from dataclasses import dataclass
from random import Random


SPLITS = ("train", "val", "test")


class InvalidSplitRatios(ValueError):
    pass


class InsufficientSplitGroups(ValueError):
    pass


class InsufficientPositiveGroups(ValueError):
    pass


@dataclass(frozen=True)
class SplitRatios:
    train: int
    val: int
    test: int

    def as_dict(self) -> dict[str, int]:
        return {"train": self.train, "val": self.val, "test": self.test}


@dataclass(frozen=True)
class SampleRef:
    sample_id: str
    source_group: str
    positive: bool = False


@dataclass(frozen=True)
class SplitPlan:
    assignments: dict[str, str]
    requested_ratios: dict[str, int]
    counts: dict[str, int]
    actual_ratios: dict[str, float]
    positive_counts: dict[str, int]
    seed: int

    def split_for(self, sample_id: str) -> str:
        return self.assignments[sample_id]


def plan_grouped_split(samples: list[SampleRef], ratios: SplitRatios, *, seed: int) -> SplitPlan:
    """Assign whole source groups to splits, keeping annotated frames spread out.

    Groups are never split across two splits (that would leak near-duplicate
    frames), so the planner works at group granularity. Seeding each split with
    an annotated group and then filling by positive deficit guarantees that a
    split which ends up holding only unannotated videos cannot happen - that
    produces a validation split where mAP is undefined and best.pt is chosen by
    nothing. Frame ratios are still the primary target for the unannotated
    remainder, so the split stays close to the requested proportions.
    """
    requested = ratios.as_dict()
    if any(value < 0 for value in requested.values()) or sum(requested.values()) != 100:
        raise InvalidSplitRatios("split ratios must be non-negative and total 100")

    groups: dict[str, list[str]] = {}
    group_positives: dict[str, int] = {}
    for sample in samples:
        groups.setdefault(sample.source_group, []).append(sample.sample_id)
        if sample.positive:
            group_positives[sample.source_group] = group_positives.get(sample.source_group, 0) + 1
        else:
            group_positives.setdefault(sample.source_group, 0)
    active_splits = [split for split in SPLITS if requested[split] > 0]
    if len(groups) < len(active_splits):
        raise InsufficientSplitGroups(
            f"split requires at least {len(active_splits)} independent source groups; got {len(groups)}"
        )

    ordered_groups = [(key, sorted(value)) for key, value in sorted(groups.items())]
    Random(seed).shuffle(ordered_groups)
    counts = {split: 0 for split in SPLITS}
    positive_counts = {split: 0 for split in SPLITS}
    assignments: dict[str, str] = {}
    total = len(samples)
    total_positive = sum(group_positives.values())
    target_frames = {split: total * requested[split] / 100.0 for split in SPLITS}
    target_positive = {split: total_positive * requested[split] / 100.0 for split in SPLITS}
    split_order = sorted(active_splits, key=lambda split: (-requested[split], SPLITS.index(split)))
    seeded: set[str] = set()

    def assign(key: str, sample_ids: list[str], split: str) -> None:
        for sample_id in sample_ids:
            assignments[sample_id] = split
        counts[split] += len(sample_ids)
        positive_counts[split] += group_positives[key]

    # Seed every active split with a group that carries annotations, largest
    # first, so val/test cannot be starved of positives by the shuffle.
    positive_keys = [key for key, _ in ordered_groups if group_positives[key] > 0]
    if positive_keys:
        if len(positive_keys) < len(split_order):
            raise InsufficientPositiveGroups(
                f"split needs at least {len(split_order)} source groups with annotations; "
                f"got {len(positive_keys)}"
            )
        seeds = sorted(
            positive_keys,
            key=lambda key: (-group_positives[key], -len(groups[key]), key),
        )[: len(split_order)]
        for key, split in zip(seeds, split_order):
            assign(key, groups[key], split)
            seeded.add(key)
    else:
        # Nothing is annotated: fall back to the plain frame-ratio behaviour.
        for (key, sample_ids), split in zip(ordered_groups[: len(split_order)], split_order):
            assign(key, sample_ids, split)
            seeded.add(key)

    # Remaining annotated groups follow the positive budget of each split.
    for key, sample_ids in ordered_groups:
        if key in seeded or group_positives[key] <= 0:
            continue
        split = max(
            active_splits,
            key=lambda candidate: (
                target_positive[candidate] - positive_counts[candidate],
                target_frames[candidate] - counts[candidate],
                requested[candidate],
                -SPLITS.index(candidate),
            ),
        )
        assign(key, sample_ids, split)
        seeded.add(key)

    # Unannotated groups only move the frame balance.
    for key, sample_ids in ordered_groups:
        if key in seeded:
            continue
        split = max(
            active_splits,
            key=lambda candidate: (
                target_frames[candidate] - counts[candidate],
                requested[candidate],
                -SPLITS.index(candidate),
            ),
        )
        assign(key, sample_ids, split)

    actual = {
        split: round(counts[split] / total * 100, 2) if total else 0.0
        for split in SPLITS
    }
    return SplitPlan(
        assignments=assignments,
        requested_ratios=requested,
        counts=counts,
        actual_ratios=actual,
        positive_counts={split: positive_counts[split] for split in SPLITS},
        seed=seed,
    )
