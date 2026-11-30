"""Per-image error breakdown at one confidence threshold.

The threshold curve answers "which operating point is best"; this module
answers "which pictures are wrong at that point", so an operator can open the
annotation page and fix them.  Matching follows the same greedy rule as
``thresholds._match`` — predictions walked by confidence, each taking the best
unmatched ground-truth box of the same class with IoU >= threshold — and the
same IU rule is reused so the per-image totals add up to the curve.

Three categories are reported per image:

* ``false_positive``  — a detection that matched no ground-truth box;
* ``false_negative``  — a labelled box that no detection matched;
* ``wrong_class``     — a detection that overlaps a box of another class
  (counted additionally; the detection is still a false positive).

Wulabel's health check (``health.rs``) uses similar rules; this is an
independent implementation.
"""

from __future__ import annotations

from typing import Any

from yolo_factory.evaluation.thresholds import box_iou


def _box_of(item: dict[str, Any]) -> list[float]:
    return [float(value) for value in item["box"]]


def image_errors(
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    *,
    threshold: float,
    iou: float,
    class_names: list[str],
    use_names: bool = True,
) -> dict[str, Any]:
    """Return per-image TP/FP/FN plus the boxes behind them.

    ``predictions`` are ``{"class_id", "confidence", "box"}`` in pixel space;
    ``ground_truth`` is ``{"class_id", "box"}`` in the same space.  Both are
    expected to already be in the model's class-id space.
    """
    kept = sorted(
        (item for item in predictions if float(item["confidence"]) >= threshold),
        key=lambda item: float(item["confidence"]),
        reverse=True,
    )

    def name_for(class_id: int) -> str:
        if use_names and 0 <= class_id < len(class_names):
            return class_names[class_id]
        return str(class_id)

    used: set[int] = set()
    matched = 0
    false_positives: list[dict[str, Any]] = []
    for prediction in kept:
        best_index = -1
        best_iou = 0.0
        for index, truth in enumerate(ground_truth):
            if index in used or int(truth["class_id"]) != int(prediction["class_id"]):
                continue
            score = box_iou(_box_of(prediction), _box_of(truth))
            if score >= iou and score > best_iou:
                best_iou = score
                best_index = index
        if best_index >= 0:
            used.add(best_index)
            matched += 1
            continue
        # Not a true positive: does the box overlap a label of another class?
        wrong_of: str | None = None
        wrong_iou = 0.0
        for truth in ground_truth:
            if int(truth["class_id"]) == int(prediction["class_id"]):
                continue
            score = box_iou(_box_of(prediction), _box_of(truth))
            if score >= iou and score > wrong_iou:
                wrong_iou = score
                wrong_of = name_for(int(truth["class_id"]))
        false_positives.append({
            "class_id": int(prediction["class_id"]),
            "class_name": name_for(int(prediction["class_id"])),
            "confidence": round(float(prediction["confidence"]), 4),
            "box": [round(value, 2) for value in _box_of(prediction)],
            "wrong_class_of": wrong_of,
        })

    false_negatives = [
        {
            "class_id": int(truth["class_id"]),
            "class_name": name_for(int(truth["class_id"])),
            "box": [round(value, 2) for value in _box_of(truth)],
        }
        for index, truth in enumerate(ground_truth)
        if index not in used
    ]

    return {
        "true_positive": matched,
        "false_positive": len(false_positives),
        "false_negative": len(false_negatives),
        "wrong_class": sum(1 for item in false_positives if item["wrong_class_of"]),
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }
