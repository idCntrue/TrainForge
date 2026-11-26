from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from yolo_factory.models.gate_runner import (
    _compare,
    _coverage,
    _export_onnx_isolated,
    _mask_iou,
    _normalize_onnx,
    _normalize_pt,
    _predict,
    _rasterize_polygon,
    _samples,
    _verdict,
    _write_comparison_overlay,
)


class _Tensor:
    def __init__(self, array):
        self._array = np.asarray(array)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class _Boxes:
    def __init__(self, rows):
        self.xyxy = _Tensor([row[0] for row in rows])
        self.conf = _Tensor([row[1] for row in rows])
        self.cls = _Tensor([row[2] for row in rows])


class _Masks:
    def __init__(self, polygons):
        self.xy = polygons


class _Result:
    def __init__(self, rows, polygons=None):
        self.boxes = _Boxes(rows) if rows else None
        self.masks = _Masks(polygons) if polygons is not None else None


SQUARE = np.array([[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]])


def _write_data_yaml(tmp_path: Path, payload: object) -> Path:
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_predict_uses_the_same_fixed_square_preprocessing_for_pt_and_onnx() -> None:
    calls = []

    class FakeModel:
        def predict(self, **kwargs):
            calls.append(kwargs)
            return ["prediction"]

    model = FakeModel()

    assert _predict(model, "sample.jpg", image_size=640, device="cuda:0") == "prediction"
    assert _predict(model, "sample.jpg", image_size=640, device="cpu") == "prediction"
    assert [call["rect"] for call in calls] == [False, False]
    assert [call["device"] for call in calls] == ["cuda:0", "cpu"]
    assert all(call["imgsz"] == 640 and call["conf"] == 0.25 and call["max_det"] == 100 for call in calls)


def test_samples_requires_mapping_payload(tmp_path: Path) -> None:
    data_yaml = _write_data_yaml(tmp_path, ["not", "a", "mapping"])

    with pytest.raises(ValueError, match="data.yaml must contain a mapping"):
        _samples(data_yaml)


def test_samples_requires_validation_or_test_split(tmp_path: Path) -> None:
    data_yaml = _write_data_yaml(tmp_path, {"path": ".", "train": "images/train"})

    with pytest.raises(ValueError, match="data.yaml must define a non-empty 'val' or 'test' split path"):
        _samples(data_yaml)


def test_samples_rejects_non_string_dataset_root(tmp_path: Path) -> None:
    data_yaml = _write_data_yaml(tmp_path, {"path": 42, "val": "images/val"})

    with pytest.raises(ValueError, match="data.yaml 'path' must be a string"):
        _samples(data_yaml)


@pytest.mark.parametrize("value", [123, [], {}])
def test_samples_rejects_non_string_split_path(tmp_path: Path, value: object) -> None:
    data_yaml = _write_data_yaml(tmp_path, {"path": ".", "val": value})

    with pytest.raises(ValueError, match="data.yaml 'val' or 'test' split path must be a string"):
        _samples(data_yaml)


def test_samples_requires_existing_split_directory(tmp_path: Path) -> None:
    data_yaml = _write_data_yaml(tmp_path, {"path": ".", "val": "images/val"})

    with pytest.raises(ValueError, match="dataset split directory does not exist"):
        _samples(data_yaml)


def test_samples_requires_images_and_ignores_non_image_files(tmp_path: Path) -> None:
    image_root = tmp_path / "images" / "val"
    image_root.mkdir(parents=True)
    (image_root / "notes.txt").write_text("not an image", encoding="utf-8")
    data_yaml = _write_data_yaml(tmp_path, {"path": ".", "val": "images/val"})

    with pytest.raises(ValueError, match="dataset split directory contains no supported images"):
        _samples(data_yaml)


def test_samples_returns_evenly_distributed_supported_images(tmp_path: Path) -> None:
    image_root = tmp_path / "images" / "val"
    image_root.mkdir(parents=True)
    for name in (*[f"{index:02d}.jpg" for index in range(10)], "ignored.txt"):
        (image_root / name).write_bytes(b"image")
    data_yaml = _write_data_yaml(tmp_path, {"path": ".", "val": "images/val"})

    assert _samples(data_yaml, limit=5) == [
        str(image_root / name) for name in ("00.jpg", "02.jpg", "04.jpg", "07.jpg", "09.jpg")
    ]


def test_rasterize_polygon_maps_normalized_points_onto_the_image() -> None:
    mask = _rasterize_polygon([0.1, 0.1, 0.3, 0.1, 0.3, 0.3, 0.1, 0.3], (100, 100))

    assert mask is not None and mask.shape == (100, 100)
    assert mask[20, 20]
    assert not mask[80, 80]


def test_rasterize_polygon_rejects_degenerate_input() -> None:
    assert _rasterize_polygon(None, (10, 10)) is None
    assert _rasterize_polygon([], (10, 10)) is None
    assert _rasterize_polygon([0.1, 0.2], (10, 10)) is None


def test_normalize_pt_rasterizes_ultralytics_polygons_on_the_original_image() -> None:
    result = _Result(
        [([5.0, 5.0, 35.0, 35.0], 0.9, 0)],
        [SQUARE],
    )

    items = _normalize_pt(result, (100, 100))

    assert len(items) == 1
    assert items[0]["mask"].shape == (100, 100)
    assert items[0]["mask"][20, 20]
    assert not items[0]["mask"][60, 60]


def test_normalize_onnx_uses_production_polygons() -> None:
    detections = [
        {
            "class_id": 0,
            "confidence": 0.9,
            "box": [10.0, 10.0, 30.0, 30.0],
            "polygon": [0.1, 0.1, 0.3, 0.1, 0.3, 0.3, 0.1, 0.3],
        }
    ]

    items = _normalize_onnx(detections, (100, 100))

    assert items[0]["mask"].shape == (100, 100)
    assert items[0]["mask"][20, 20]
    assert not items[0]["mask"][70, 70]


def test_pt_and_onnx_polygons_agree_on_the_same_shape() -> None:
    # Both paths now emit masks in original-image space, so an identical
    # polygon must compare as an exact match — this is what makes the gate
    # meaningful instead of comparing two different coordinate systems.
    polygon = [0.2, 0.2, 0.6, 0.2, 0.6, 0.6, 0.2, 0.6]
    pixels = np.array(polygon, dtype=np.float64).reshape(-1, 2) * 100
    pt_items = _normalize_pt(_Result([([20.0, 20.0, 60.0, 60.0], 0.9, 0)], [pixels]), (100, 100))
    onnx_items = _normalize_onnx(
        [{"class_id": 0, "confidence": 0.9, "box": [20, 20, 60, 60], "polygon": polygon}],
        (100, 100),
    )

    assert _mask_iou(pt_items[0]["mask"], onnx_items[0]["mask"]) == 1.0


def test_normalize_handles_detection_without_a_mask() -> None:
    result = _Result([([0.0, 0.0, 10.0, 10.0], 0.5, 0)], [[]])

    items = _normalize_pt(result, (20, 20))

    assert items[0]["mask"] is None


def test_normalize_returns_nothing_without_boxes() -> None:
    assert _normalize_pt(_Result([]), (10, 10)) == []
    assert _normalize_onnx([], (10, 10)) == []


def _item(box: list[float], confidence: float, mask: np.ndarray) -> dict:
    return {"class_id": 0, "box": box, "confidence": confidence, "mask": mask}


def test_compare_consumes_each_onnx_instance_even_when_a_pair_fails() -> None:
    full = np.ones((8, 8), dtype=np.float32)
    empty = np.zeros((8, 8), dtype=np.float32)
    pt_items = [
        _item([0, 0, 10, 10], 0.95, full),
        _item([1, 0, 11, 10], 0.90, empty),
    ]
    onnx_items = [
        _item([0, 0, 10, 10], 0.10, full),
        _item([3, 0, 13, 10], 0.90, empty),
    ]

    report = _compare(pt_items, onnx_items, "segment")

    assert [pair["onnx_index"] for pair in report["pairs"]] == [0, 1]
    assert len({pair["onnx_index"] for pair in report["pairs"]}) == 2
    assert report["pairs"][0]["passed"] is False


def test_mask_only_mismatch_is_advisory() -> None:
    left = np.zeros((20, 20), dtype=np.float32)
    right = np.zeros((20, 20), dtype=np.float32)
    left[4:8, 4:16] = 1
    right[9:13, 4:16] = 1

    report = _compare(
        [_item([4, 4, 16, 13], 0.90, left)],
        [_item([4, 4, 16, 13], 0.88, right)],
        "segment",
    )

    assert report["passed"] is True
    assert report["mask_consistency"] is False
    assert report["pairs"][0]["passed"] is True
    assert report["pairs"][0]["mask_passed"] is False


def test_empty_sample_on_both_sides_is_not_an_effective_comparison() -> None:
    # An empty frame proves nothing about the export.  It must not be counted
    # as a verified comparison: the gate counts coverage separately so a run
    # with no evidence at all cannot go green.
    report = _compare([], [], "segment")

    assert report["pairs"] == []
    assert report["effective"] is False
    assert report["passed"] is True  # agreement on "nothing here"
    assert report["mask_consistency"] is False  # but nothing was checked


def test_a_real_comparison_is_effective() -> None:
    mask = np.ones((8, 8), dtype=np.float32)
    items = [_item([0, 0, 10, 10], 0.90, mask)]

    report = _compare(items, items, "segment")

    assert report["effective"] is True
    assert report["passed"] is True


def test_detections_missing_on_one_side_are_not_a_pass() -> None:
    mask = np.ones((8, 8), dtype=np.float32)
    items = [_item([0, 0, 10, 10], 0.90, mask)]

    assert _compare(items, [], "segment")["passed"] is False
    assert _compare([], items, "segment")["passed"] is False


def _report(*, passed: bool, effective: bool, mask_consistency: bool = True) -> dict:
    return {"passed": passed, "effective": effective, "mask_consistency": mask_consistency}


def test_coverage_fails_a_gate_that_compared_nothing() -> None:
    reports = [_report(passed=True, effective=False)] * 5

    consistency, mask, effective = _coverage(reports, "segment")

    assert consistency is False
    assert effective == 0
    assert mask is False


def test_coverage_passes_when_at_least_one_real_comparison_happened() -> None:
    reports = [
        _report(passed=True, effective=False),
        _report(passed=True, effective=True),
        _report(passed=True, effective=True),
    ]

    consistency, mask, effective = _coverage(reports, "segment")

    assert consistency is True
    assert mask is True
    assert effective == 2


def test_coverage_fails_when_any_sample_disagrees() -> None:
    reports = [
        _report(passed=True, effective=True),
        _report(passed=False, effective=True),
    ]

    assert _coverage(reports, "detect")[0] is False


def test_segment_gate_cannot_pass_when_masks_do_not_match() -> None:
    # Boxes matching is not enough for a segmentation export: the 2026-11-25
    # incident was exactly boxes fine, every mask shifted.
    assert _verdict("segment", True, False) is False
    assert _verdict("segment", True, True) is True
    assert _verdict("segment", False, True) is False
    # Detect models have no masks; the mask signal must not block them.
    assert _verdict("detect", True, False) is True


def test_coverage_judges_mask_consistency_only_on_effective_samples() -> None:
    reports = [
        _report(passed=True, effective=False, mask_consistency=False),
        _report(passed=True, effective=True, mask_consistency=True),
    ]

    assert _coverage(reports, "segment")[1] is True


def test_labels_directory_prefers_images_that_contain_objects(tmp_path: Path) -> None:
    image_root = tmp_path / "images" / "val"
    label_root = tmp_path / "labels" / "val"
    image_root.mkdir(parents=True)
    label_root.mkdir(parents=True)
    for index in range(6):
        (image_root / f"{index:02d}.jpg").write_bytes(b"image")
    # Only frames 02 and 04 carry labels; 00 and 05 are empty backgrounds.
    (label_root / "02.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (label_root / "04.txt").write_text("0 0.4 0.4 0.1 0.1\n", encoding="utf-8")
    (label_root / "05.txt").write_text("\n", encoding="utf-8")
    data_yaml = _write_data_yaml(tmp_path, {"path": ".", "val": "images/val"})

    samples = _samples(data_yaml, limit=2)

    assert samples == [str(image_root / "02.jpg"), str(image_root / "04.jpg")]


def test_labels_are_found_in_the_split_layout_release_builder_emits(
    tmp_path: Path,
) -> None:
    # dataset releases ship val/images + val/labels, not images/val + labels/val
    image_root = tmp_path / "val" / "images"
    label_root = tmp_path / "val" / "labels"
    image_root.mkdir(parents=True)
    label_root.mkdir(parents=True)
    for name in ("empty.jpg", "target.jpg"):
        (image_root / name).write_bytes(b"image")
    (label_root / "target.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (label_root / "empty.txt").write_text("\n", encoding="utf-8")
    data_yaml = _write_data_yaml(tmp_path, {"path": ".", "val": "val/images"})

    samples = _samples(data_yaml, limit=1)

    assert samples == [str(image_root / "target.jpg")]


def test_unlabelled_frames_fill_the_remaining_gate_slots(tmp_path: Path) -> None:
    image_root = tmp_path / "images" / "val"
    label_root = tmp_path / "labels" / "val"
    image_root.mkdir(parents=True)
    label_root.mkdir(parents=True)
    for index in range(4):
        (image_root / f"{index:02d}.jpg").write_bytes(b"image")
    (label_root / "01.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    data_yaml = _write_data_yaml(tmp_path, {"path": ".", "val": "images/val"})

    samples = _samples(data_yaml, limit=3)

    assert samples[0] == str(image_root / "01.jpg")
    assert len(samples) == 3
    assert len(set(samples)) == 3


def test_box_mismatch_remains_blocking_when_masks_match() -> None:
    mask = np.ones((8, 8), dtype=np.float32)

    report = _compare(
        [_item([0, 0, 10, 10], 0.90, mask)],
        [_item([5, 0, 15, 10], 0.90, mask)],
        "segment",
    )

    assert report["passed"] is False
    assert report["pairs"][0]["passed"] is False


def test_exports_onnx_inside_gate_attempt_without_overwriting_training_artifact(tmp_path: Path) -> None:
    weights = tmp_path / "training" / "weights"
    weights.mkdir(parents=True)
    pt_path = weights / "best.pt"
    pt_path.write_bytes(b"pt-model")
    training_onnx = weights / "best.onnx"
    training_onnx.write_bytes(b"existing-onnx")
    attempt = tmp_path / "model-versions" / "model-1" / "gate-runs" / "attempt-1"

    loaded_paths = []

    class FakeModel:
        def export(self, **kwargs):
            exported = Path(loaded_paths[-1]).with_suffix(".onnx")
            exported.write_bytes(b"gate-onnx")
            return str(exported)

    def model_loader(path):
        loaded_paths.append(Path(path))
        return FakeModel()

    exported = _export_onnx_isolated(pt_path, attempt, 640, model_loader=model_loader)

    assert exported == attempt / "exported" / "source.onnx"
    assert exported.read_bytes() == b"gate-onnx"
    assert training_onnx.read_bytes() == b"existing-onnx"
    assert loaded_paths == [attempt / "exported" / "source.pt"]
    assert not (attempt / "exported" / "source.pt").exists()


def test_writes_failed_segmentation_overlay(tmp_path: Path) -> None:
    source = tmp_path / "source.jpg"
    cv2.imwrite(str(source), np.full((40, 60, 3), 180, dtype=np.uint8))
    pt_mask = np.zeros((10, 15), dtype=np.float32)
    onnx_mask = np.zeros((10, 15), dtype=np.float32)
    pt_mask[2:8, 2:7] = 1
    onnx_mask[2:8, 8:13] = 1
    output = tmp_path / "comparison.jpg"

    _write_comparison_overlay(
        source,
        [_item([8, 8, 28, 32], 0.9, pt_mask)],
        [_item([32, 8, 52, 32], 0.9, onnx_mask)],
        [{"pt_index": 0, "onnx_index": 0, "passed": False}],
        output,
    )

    rendered = cv2.imread(str(output))
    assert output.is_file()
    assert rendered is not None
    assert rendered.shape[:2] == (40, 60)
