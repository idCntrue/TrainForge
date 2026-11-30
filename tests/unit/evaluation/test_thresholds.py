import pytest

from yolo_factory.evaluation.thresholds import (
    box_iou,
    build_threshold_recommendation,
    label_box,
    parse_label_text,
)

# A "perfect" normalized box reused by several cases.
BOX = [0.1, 0.1, 0.3, 0.3]
FAR_BOX = [0.7, 0.7, 0.9, 0.9]


def test_box_iou_is_one_for_identical_and_zero_for_disjoint():
    assert box_iou(BOX, BOX) == pytest.approx(1.0)
    assert box_iou(BOX, FAR_BOX) == 0.0


def test_perfect_prediction_peaks_at_its_own_confidence():
    recommendation = build_threshold_recommendation(
        [{"predictions": [{"class_id": 0, "confidence": 0.9, "box": BOX}],
          "ground_truth": [{"class_id": 0, "box": BOX}]}],
        class_names=["light"],
        thresholds=[0.5, 0.9, 0.95],
    )
    by_threshold = {entry["threshold"]: entry for entry in recommendation["curve"]}
    assert by_threshold[0.5]["f1"] == pytest.approx(1.0)
    assert by_threshold[0.9]["f1"] == pytest.approx(1.0)
    assert by_threshold[0.95]["true_positive"] == 0
    assert by_threshold[0.95]["false_negative"] == 1
    # Best F1 with equal precision prefers the higher, more conservative threshold.
    assert recommendation["best"]["threshold"] == 0.9


def test_false_positive_lowers_precision_below_its_confidence():
    recommendation = build_threshold_recommendation(
        [{"predictions": [
            {"class_id": 0, "confidence": 0.9, "box": BOX},
            {"class_id": 0, "confidence": 0.8, "box": FAR_BOX},
        ], "ground_truth": [{"class_id": 0, "box": BOX}]}],
        class_names=["light"],
        thresholds=[0.5, 0.85],
    )
    low, high = recommendation["curve"]
    assert low["precision"] == pytest.approx(0.5)
    assert low["recall"] == pytest.approx(1.0)
    assert low["f1"] == pytest.approx(2 / 3, rel=1e-3)
    assert high["precision"] == pytest.approx(1.0)
    assert high["false_positive"] == 0
    assert recommendation["best"]["threshold"] == 0.85


def test_wrong_class_and_low_iou_do_not_match():
    recommendation = build_threshold_recommendation(
        [{"predictions": [
            {"class_id": 1, "confidence": 0.9, "box": BOX},          # wrong class
            {"class_id": 0, "confidence": 0.9, "box": [0.25, 0.1, 0.45, 0.3]},  # IoU ~0.14
        ], "ground_truth": [{"class_id": 0, "box": BOX}]}],
        class_names=["light", "fan"],
        thresholds=[0.5],
    )
    entry = recommendation["curve"][0]
    assert entry["true_positive"] == 0
    assert entry["false_positive"] == 2
    assert entry["false_negative"] == 1
    assert recommendation["best"] is None


def test_one_prediction_cannot_match_two_ground_truths():
    recommendation = build_threshold_recommendation(
        [{"predictions": [{"class_id": 0, "confidence": 0.9, "box": BOX}],
          "ground_truth": [{"class_id": 0, "box": BOX}, {"class_id": 0, "box": BOX}]}],
        class_names=["light"],
        thresholds=[0.5],
    )
    entry = recommendation["curve"][0]
    assert entry["true_positive"] == 1
    assert entry["false_negative"] == 1


def test_per_class_recommendation_reports_support_and_missing_class():
    recommendation = build_threshold_recommendation(
        [{"predictions": [{"class_id": 0, "confidence": 0.7, "box": BOX}],
          "ground_truth": [{"class_id": 0, "box": BOX}, {"class_id": 1, "box": FAR_BOX}]}],
        class_names=["light", "fan"],
        thresholds=[0.5, 0.8],
    )
    by_class = {item["class_id"]: item for item in recommendation["per_class"]}
    assert by_class[0]["support"] == 1
    assert by_class[0]["best"]["threshold"] == 0.5
    assert by_class[1]["support"] == 1
    assert by_class[1]["best"] is None


def test_no_ground_truth_and_no_predictions_yields_no_best():
    recommendation = build_threshold_recommendation(
        [{"predictions": [], "ground_truth": []}],
        class_names=["light"],
        thresholds=[0.5],
    )
    assert recommendation["best"] is None
    assert recommendation["curve"][0]["precision"] == 0.0
    assert recommendation["curve"][0]["recall"] == 0.0


def test_label_parsing_handles_detection_and_segment_formats():
    detection = parse_label_text("0 0.5 0.5 0.2 0.4\n1 0.1 0.1 0.2 0.2\n", "detect")
    assert detection[0]["class_id"] == 0
    assert detection[0]["box"] == pytest.approx([0.4, 0.3, 0.6, 0.7])

    segment = parse_label_text("0 0.2 0.2 0.6 0.2 0.6 0.7 0.2 0.7\n", "segment")
    assert segment[0]["box"] == pytest.approx([0.2, 0.2, 0.6, 0.7])

    assert label_box([0.5, 0.5, 0.2], "detect") is None
    assert parse_label_text("garbage\n0 0.5 nan 0.2 0.2\n", "detect") == []
