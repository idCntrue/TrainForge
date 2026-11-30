"""The runner must compare labels and detections in the same coordinate space.

Regression: YOLO labels are normalized (0..1) while ``OnnxDetector`` returns
pixel boxes.  Comparing them unscaled gives zero IoU for every pair, so a real
val run reported "no best threshold" despite 205 predictions over 86 labels.
"""

import pytest

from yolo_factory.evaluation.runner import _scale_ground_truth
from yolo_factory.evaluation.thresholds import build_threshold_recommendation


def test_scale_ground_truth_maps_normalized_boxes_to_pixels():
    scaled = _scale_ground_truth(
        [{"class_id": 0, "box": [0.25, 0.25, 0.75, 0.75]}], 640, 480
    )
    assert scaled == [{"class_id": 0, "box": [160.0, 120.0, 480.0, 360.0]}]


def test_normalized_labels_with_pixel_predictions_never_match():
    """Documents the bug the helper fixes: units must be converted first."""
    normalized = [{"class_id": 0, "box": [0.25, 0.25, 0.75, 0.75]}]
    pixel_prediction = {"class_id": 0, "confidence": 0.9, "box": [160.0, 120.0, 480.0, 360.0]}
    broken = build_threshold_recommendation(
        [{"predictions": [pixel_prediction], "ground_truth": normalized}],
        class_names=["missing-floor-slab"],
        thresholds=[0.5],
    )
    assert broken["best"] is None


def test_scaled_labels_match_the_pixel_predictions():
    scaled = _scale_ground_truth(
        [{"class_id": 0, "box": [0.25, 0.25, 0.75, 0.75]}], 640, 480
    )
    recommendation = build_threshold_recommendation(
        [{
            "predictions": [{"class_id": 0, "confidence": 0.9, "box": [160.0, 120.0, 480.0, 360.0]}],
            "ground_truth": scaled,
        }],
        class_names=["missing-floor-slab"],
        thresholds=[0.5, 0.95],
    )
    best = recommendation["best"]
    assert best is not None
    assert best["threshold"] == pytest.approx(0.5)
    assert best["true_positive"] == 1
    assert best["precision"] == best["recall"] == best["f1"] == pytest.approx(1.0)
