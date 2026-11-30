from yolo_factory.evaluation.errors import image_errors

CLASSES = ["missing-floor-slab", "crack"]


def _prediction(class_id: int, confidence: float, box: list[float]) -> dict:
    return {"class_id": class_id, "confidence": confidence, "box": box}


def _truth(class_id: int, box: list[float]) -> dict:
    return {"class_id": class_id, "box": box}


def test_matched_detection_is_a_true_positive() -> None:
    detail = image_errors(
        [_prediction(0, 0.9, [0, 0, 100, 100])],
        [_truth(0, [5, 5, 95, 95])],
        threshold=0.5,
        iou=0.5,
        class_names=CLASSES,
    )
    assert detail["true_positive"] == 1
    assert detail["false_positive"] == 0
    assert detail["false_negative"] == 0
    assert detail["wrong_class"] == 0


def test_low_confidence_detection_is_not_kept() -> None:
    detail = image_errors(
        [_prediction(0, 0.2, [0, 0, 100, 100])],
        [_truth(0, [0, 0, 100, 100])],
        threshold=0.5,
        iou=0.5,
        class_names=CLASSES,
    )
    assert detail["true_positive"] == 0
    assert detail["false_positive"] == 0
    assert detail["false_negative"] == 1


def test_label_of_another_class_counts_as_wrong_class() -> None:
    detail = image_errors(
        [_prediction(1, 0.8, [0, 0, 100, 100])],
        [_truth(0, [0, 0, 100, 100])],
        threshold=0.5,
        iou=0.5,
        class_names=CLASSES,
    )
    assert detail["true_positive"] == 0
    assert detail["false_positive"] == 1
    assert detail["false_negative"] == 1
    assert detail["wrong_class"] == 1
    assert detail["false_positives"][0]["wrong_class_of"] == CLASSES[0]
    assert detail["false_positives"][0]["class_name"] == CLASSES[1]


def test_each_label_matches_at_most_one_detection() -> None:
    detail = image_errors(
        [_prediction(0, 0.9, [0, 0, 100, 100]), _prediction(0, 0.8, [0, 0, 100, 100])],
        [_truth(0, [0, 0, 100, 100])],
        threshold=0.5,
        iou=0.5,
        class_names=CLASSES,
    )
    assert detail["true_positive"] == 1
    assert detail["false_positive"] == 1
    assert detail["false_negative"] == 0
