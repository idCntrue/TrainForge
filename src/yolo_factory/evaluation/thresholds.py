"""Confidence-threshold recommendation from a labelled split.

The maths is the standard greedy match used by object-detection tooling: for
one image, predictions are walked from highest to lowest confidence and each
takes the unmatched ground-truth box of the same class with the best IoU, if
that IoU reaches the match threshold.  Repeating the walk for every candidate
threshold yields precision/recall/F1 in a single pass over sorted predictions.

Wulabel implements the same idea in ``worker/xlabel_worker/metrics.py``; this
module is an independent implementation with no code copied from it.

Matching is box-level (IoU >= 0.5) for segmentation as well.  Mask quality is
already enforced by the release gate (mask consistency), and a box-level curve
is the quantity a detector threshold actually controls: inference filters on
the class score before any mask is rasterised.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

DEFAULT_IOU_THRESHOLD = 0.5
DEFAULT_CONF_FLOOR = 0.01
# 1..99% in whole percent.  The curve is only a lookup for operators; whole
# percent is finer than any practical slider and keeps the payload small.
DEFAULT_THRESHOLDS: tuple[float, ...] = tuple(index / 100 for index in range(1, 100))


def box_iou(left: list[float], right: list[float]) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0.0:
        return 0.0
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0


def label_box(values: list[float], task_type: str) -> list[float] | None:
    """Convert one YOLO label line (after the class id) to a normalized box.

    Detection labels carry ``cx cy w h``.  Segmentation labels carry a polygon
    ``x1 y1 x2 y2 ...``; its bounding box is used for matching.
    """
    if task_type == "segment" and len(values) >= 6:
        xs = values[0::2]
        ys = values[1::2]
        return [min(xs), min(ys), max(xs), max(ys)]
    if len(values) < 4:
        return None
    cx, cy, width, height = values[:4]
    return [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2]


def parse_label_text(text: str, task_type: str) -> list[dict[str, Any]]:
    ground_truth: list[dict[str, Any]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            class_id = int(float(parts[0]))
            values = [float(value) for value in parts[1:]]
        except ValueError:
            continue
        if not all(math.isfinite(value) for value in values):
            continue
        box = label_box(values, task_type)
        if box is None or not all(math.isfinite(value) for value in box):
            continue
        ground_truth.append({"class_id": class_id, "box": box})
    return ground_truth


def _match(
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    *,
    iou_threshold: float,
) -> tuple[int, int, int]:
    """Return (true_positive, false_positive, false_negative) for one image."""
    used: set[int] = set()
    true_positive = 0
    for prediction in predictions:  # already sorted by confidence desc
        best_index = -1
        best_iou = 0.0
        for index, truth in enumerate(ground_truth):
            if index in used or truth["class_id"] != prediction["class_id"]:
                continue
            score = box_iou(prediction["box"], truth["box"])
            if score >= iou_threshold and score > best_iou:
                best_iou = score
                best_index = index
        if best_index >= 0:
            used.add(best_index)
            true_positive += 1
    return true_positive, len(predictions) - true_positive, len(ground_truth) - true_positive


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _curve_entry(true_positive: int, false_positive: int, false_negative: int, threshold: float) -> dict[str, Any]:
    precision = _ratio(true_positive, true_positive + false_positive)
    recall = _ratio(true_positive, true_positive + false_negative)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "threshold": round(threshold, 4),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _best(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [entry for entry in entries if entry["f1"] > 0.0]
    if not candidates:
        return None
    # Prefer F1, then precision (fewer false alarms at the same F1), then the
    # higher threshold (more conservative when everything else ties).
    return max(candidates, key=lambda entry: (entry["f1"], entry["precision"], entry["threshold"]))


def build_threshold_recommendation(
    samples: Iterable[dict[str, Any]],
    *,
    class_names: list[str],
    iou: float = DEFAULT_IOU_THRESHOLD,
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
    conf_floor: float = DEFAULT_CONF_FLOOR,
) -> dict[str, Any]:
    """Build the curve, the global best point and a per-class recommendation.

    ``samples`` yields ``{"predictions": [...], "ground_truth": [...]}`` per
    image; predictions are ``{"class_id", "confidence", "box"}`` and ground
    truth is ``{"class_id", "box"}`` with normalized ``[x1, y1, x2, y2]``.
    """
    threshold_values = sorted({round(float(value), 4) for value in thresholds})
    materialized = []
    for sample in samples:
        predictions = sorted(
            sample.get("predictions") or (),
            key=lambda item: float(item["confidence"]),
            reverse=True,
        )
        materialized.append({
            "predictions": predictions,
            "ground_truth": list(sample.get("ground_truth") or ()),
        })
    ground_truth_count = sum(len(sample["ground_truth"]) for sample in materialized)
    prediction_count = sum(len(sample["predictions"]) for sample in materialized)

    curve: list[dict[str, Any]] = []
    for threshold in threshold_values:
        true_positive = false_positive = false_negative = 0
        for sample in materialized:
            kept = [item for item in sample["predictions"] if float(item["confidence"]) >= threshold]
            tp, fp, fn = _match(kept, sample["ground_truth"], iou_threshold=iou)
            true_positive += tp
            false_positive += fp
            false_negative += fn
        curve.append(_curve_entry(true_positive, false_positive, false_negative, threshold))

    per_class: list[dict[str, Any]] = []
    class_ids = sorted({int(item["class_id"]) for sample in materialized for item in sample["predictions"]}
                       | {int(item["class_id"]) for sample in materialized for item in sample["ground_truth"]})
    for class_id in class_ids:
        class_entries: list[dict[str, Any]] = []
        support = sum(
            1 for sample in materialized for truth in sample["ground_truth"]
            if int(truth["class_id"]) == class_id
        )
        for threshold in threshold_values:
            true_positive = false_positive = false_negative = 0
            for sample in materialized:
                kept = [
                    item for item in sample["predictions"]
                    if int(item["class_id"]) == class_id and float(item["confidence"]) >= threshold
                ]
                truth = [item for item in sample["ground_truth"] if int(item["class_id"]) == class_id]
                tp, fp, fn = _match(kept, truth, iou_threshold=iou)
                true_positive += tp
                false_positive += fp
                false_negative += fn
            class_entries.append(_curve_entry(true_positive, false_positive, false_negative, threshold))
        best = _best(class_entries) if support else None
        per_class.append({
            "class_id": class_id,
            "class_name": class_names[class_id] if 0 <= class_id < len(class_names) else str(class_id),
            "support": support,
            "best": best,
        })

    return {
        "schema_version": 1,
        "kind": "threshold",
        "method": {
            "matching": "greedy by confidence, per image, same class",
            "iou": iou,
            "conf_floor": conf_floor,
            "thresholds": threshold_values,
        },
        "class_names": list(class_names),
        "sample_count": len(materialized),
        "prediction_count": prediction_count,
        "ground_truth_count": ground_truth_count,
        "curve": curve,
        "best": _best(curve),
        "per_class": per_class,
    }
