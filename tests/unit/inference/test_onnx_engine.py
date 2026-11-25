from pathlib import Path

import numpy as np
import pytest

from yolo_factory.inference.onnx_engine import (
    OnnxDetector,
    _nms,
    _polygon_from_mask,
    letterbox,
    parse_class_names,
)


def _detector(**overrides) -> OnnxDetector:
    """Build a detector without touching onnxruntime or a real model file."""
    detector = object.__new__(OnnxDetector)
    detector.model_path = "memory.onnx"
    detector.conf = 0.25
    detector.iou = 0.7
    detector.width = 640
    detector.height = 640
    detector.names = {0: "object"}
    detector.task = "segment"
    detector.end2end = True
    detector.metadata = {}
    for name, value in overrides.items():
        setattr(detector, name, value)
    return detector


def test_parse_class_names_accepts_json_and_python_dict_metadata() -> None:
    assert parse_class_names('{"0": "stop-button"}') == {0: "stop-button"}
    assert parse_class_names("{0: 'floor-slab', 1: 'crack'}") == {0: "floor-slab", 1: "crack"}
    assert parse_class_names('["a", "b"]') == {0: "a", 1: "b"}
    assert parse_class_names(None) == {}
    assert parse_class_names("not a mapping") == {}


def test_letterbox_keeps_aspect_ratio_and_pads_with_ultralytics_gray() -> None:
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    canvas, scale, pad_x, pad_y = letterbox(image, 1280, 1280)

    assert canvas.shape == (1280, 1280, 3)
    assert scale == pytest.approx(2.0)
    assert (pad_x, pad_y) == (0, 160)
    assert canvas[0, 0].tolist() == [114, 114, 114]
    assert canvas[159, 640].tolist() == [114, 114, 114]
    assert canvas[160, 640].tolist() == [0, 0, 0]


def test_nms_suppresses_overlap_but_keeps_distant_boxes() -> None:
    boxes = np.asarray([[0, 0, 10, 10], [0.5, 0.5, 10.5, 10.5], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.asarray([0.9, 0.8, 0.7], dtype=np.float32)

    assert _nms(boxes, scores, 0.7) == [0, 2]


def test_end2end_decode_filters_by_confidence_and_sorts_descending() -> None:
    predictions = np.zeros((300, 38), dtype=np.float32)
    predictions[0, :6] = [10, 20, 30, 40, 0.50, 0]
    predictions[1, :6] = [11, 21, 31, 41, 0.90, 0]
    predictions[2, :6] = [12, 22, 32, 42, 0.10, 0]

    boxes, confidences, classes, coefficients = _detector()._decode(predictions)

    assert confidences.tolist() == pytest.approx([0.90, 0.50])
    assert boxes[0].tolist() == [11.0, 21.0, 31.0, 41.0]
    assert classes.tolist() == [0, 0]
    assert coefficients.shape == (2, 32)


def test_raw_head_decode_converts_centres_to_xyxy_and_applies_nms() -> None:
    # (4 + 1 class + 32 mask channels, anchors) exported without an end2end graph
    predictions = np.zeros((37, 64), dtype=np.float32)
    predictions[:4, 0] = [100, 100, 20, 20]
    predictions[4, 0] = 0.9
    predictions[:4, 1] = [101, 101, 20, 20]
    predictions[4, 1] = 0.8
    predictions[:4, 2] = [300, 300, 20, 20]
    predictions[4, 2] = 0.6
    detector = _detector(end2end=False)

    boxes, confidences, classes, _ = detector._decode(predictions)

    assert confidences.tolist() == pytest.approx([0.9, 0.6])
    assert boxes[0].tolist() == pytest.approx([90.0, 90.0, 110.0, 110.0])
    assert boxes[1].tolist() == pytest.approx([290.0, 290.0, 310.0, 310.0])
    assert classes.tolist() == [0, 0]


def test_masks_are_cropped_to_the_box_and_traced_in_image_space() -> None:
    detector = _detector()
    coefficients = np.ones((1, 32), dtype=np.float32)
    protos = np.ones((32, 20, 20), dtype=np.float32)
    boxes = np.asarray([[10.0, 10.0, 60.0, 40.0]], dtype=np.float32)

    polygons = detector._masks(coefficients, protos, boxes, (50, 100))

    assert len(polygons) == 1
    polygon = polygons[0]
    assert polygon is not None
    xs = polygon[0::2]
    ys = polygon[1::2]
    assert 0.1 - 1e-6 <= min(xs) and max(xs) <= 0.6 + 1e-6
    assert 0.2 - 1e-6 <= min(ys) and max(ys) <= 0.8 + 1e-6
    assert len(polygon) >= 8


def test_mask_to_image_drops_letterbox_padding_before_scaling() -> None:
    # 100x50 image letterboxed into 64x64: scale 0.64, 32px content, pad_y 16.
    detector = _detector(width=64, height=64)
    mask = np.zeros((32, 32), dtype=np.float32)
    mask[10] = 1.0  # prototype row 10 -> network rows 20..22

    fixed = detector._mask_to_image(mask, 100, 50, (0.64, 0, 16))
    naive = detector._mask_to_image(mask, 100, 50, None)

    # Padding-aware: (20 - 16) / 0.64 ~= 6 in original rows.
    assert abs(int(np.argmax(fixed.sum(axis=1))) - 6) <= 2
    # Straight resize of the padded frame lands near row 16 instead.
    assert abs(int(np.argmax(naive.sum(axis=1))) - 16) <= 2
    assert fixed.shape == naive.shape == (50, 100)


def test_polygon_from_mask_returns_none_when_nothing_is_traced() -> None:
    assert _polygon_from_mask(np.zeros((10, 10), dtype=bool), 10, 10) is None


def test_detect_maps_network_boxes_back_to_the_original_image() -> None:
    class FakeSession:
        def run(self, output_names, feed):
            predictions = np.zeros((300, 38), dtype=np.float32)
            predictions[0, :6] = [32, 32, 64, 64, 0.9, 0]
            return [predictions[None], np.zeros((1, 32, 16, 16), dtype=np.float32)]

    detector = _detector(width=128, height=128)
    detector.input = type("Node", (), {"name": "images", "shape": [1, 3, 128, 128]})()
    detector.session = FakeSession()
    image = np.zeros((120, 160, 3), dtype=np.uint8)

    detections, timing = detector.detect(image)

    assert list(timing) == ["preprocess", "inference", "postprocess"]
    assert len(detections) == 1
    # 160x120 letterboxed to 128x128: scale 0.8, pad_y 16
    assert detections[0]["box"] == pytest.approx([(32 - 0) / 0.8, (32 - 16) / 0.8, 64 / 0.8, (64 - 16) / 0.8])
    assert detections[0]["class_name"] == "object"
    assert detections[0]["confidence"] == pytest.approx(0.9)
    assert "polygon" not in detections[0]


def test_annotate_draws_mask_and_label_without_touching_the_input() -> None:
    detector = _detector()
    image = np.zeros((40, 80, 3), dtype=np.uint8)
    detections = [{
        "class_id": 0,
        "class_name": "object",
        "confidence": 0.9,
        "box": [10.0, 10.0, 40.0, 30.0],
        "polygon": [0.125, 0.25, 0.5, 0.25, 0.5, 0.75],
    }]

    annotated = detector.annotate(image, detections)

    assert annotated.shape == image.shape
    assert not image.any()
    assert annotated.any()


def test_detector_reads_model_metadata(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Identity", ["images"], ["output0"])],
        "identity",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 3, 64, 64])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    model.metadata_props.add(key="names", value='{"0": "stop-button"}')
    model.metadata_props.add(key="task", value="segment")
    model.metadata_props.add(key="end2end", value="True")
    path = tmp_path / "identity.onnx"
    onnx.save(model, path)

    detector = OnnxDetector(path)

    assert detector.task == "segment"
    assert detector.end2end is True
    assert detector.names == {0: "stop-button"}
    assert (detector.width, detector.height) == (64, 64)
