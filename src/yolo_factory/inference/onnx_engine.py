"""Torch-free ONNX Runtime inference used when the API host has no room for torch.

Ultralytics always imports torch, which costs ~250 MB before a single pixel is
processed. On a small CPU-only host that is the difference between a run that
finishes and one the kernel kills. This module runs the exported graph with
onnxruntime, numpy and OpenCV only, and reproduces ultralytics' letterbox,
box scaling and mask polygons so result.json stays byte-shaped the same way.
"""

from __future__ import annotations

import ast
import json
import math
import time
from pathlib import Path

import numpy as np

from yolo_factory.common.defaults import DEFAULT_INFERENCE_CONFIDENCE

try:  # OpenCV ships with ultralytics, but keep the import failure readable
    import cv2
except Exception as exc:  # pragma: no cover - import guard
    cv2 = None
    _CV2_ERROR = exc


# BGR colors, cycled per class id.
_PALETTE = (
    (56, 56, 255),
    (151, 157, 255),
    (31, 112, 70),
    (29, 178, 255),
    (49, 210, 207),
    (10, 249, 72),
    (23, 204, 146),
    (134, 219, 61),
    (52, 147, 26),
    (187, 212, 0),
    (168, 153, 44),
    (255, 194, 0),
    (147, 69, 52),
    (255, 115, 100),
    (236, 24, 0),
    (255, 56, 132),
    (133, 0, 82),
    (255, 56, 203),
    (200, 149, 255),
    (199, 55, 255),
)


class OnnxRuntimeUnavailable(RuntimeError):
    pass


def _require_cv2() -> None:
    if cv2 is None:  # pragma: no cover - environment guard
        raise OnnxRuntimeUnavailable(f"OpenCV is required for ONNX inference: {_CV2_ERROR}")


def parse_class_names(raw: str | None) -> dict[int, str]:
    if not raw:
        return {}
    for loader in (json.loads, ast.literal_eval):
        try:
            value = loader(raw)
        except Exception:
            continue
        if isinstance(value, dict):
            return {int(key): str(name) for key, name in value.items()}
        if isinstance(value, (list, tuple)):
            return {index: str(name) for index, name in enumerate(value)}
    return {}


def letterbox(image: np.ndarray, width: int, height: int, color: int = 114) -> tuple[np.ndarray, float, int, int]:
    """Resize with unchanged aspect ratio, padding to the network input size."""
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    padding_x, padding_y = (width - new_w) // 2, (height - new_h) // 2
    canvas = np.full((height, width, 3), color, dtype=np.uint8)
    if (new_w, new_h) != (w, h):
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image
    canvas[padding_y:padding_y + new_h, padding_x:padding_x + new_w] = resized
    return canvas, scale, padding_x, padding_y


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        x1 = np.maximum(boxes[current, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[current, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[current, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[current, 3], boxes[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area_current = (boxes[current, 2] - boxes[current, 0]) * (boxes[current, 3] - boxes[current, 1])
        area_rest = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        union = area_current + area_rest - inter
        iou = np.where(union > 0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]
    return keep


def _polygon_from_mask(binary: np.ndarray, width: int, height: int) -> list[float] | None:
    """Trace the mask exactly like ultralytics: CHAIN_APPROX_SIMPLE, no simplification."""
    contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(contour) < 3:
        return None
    return [float(value) for point in contour for value in (point[0] / width, point[1] / height)]


class OnnxDetector:
    """Minimal segment/detect runner around an exported ultralytics ONNX graph."""

    def __init__(self, model_path: str | Path, conf: float = DEFAULT_INFERENCE_CONFIDENCE, iou: float = 0.7) -> None:
        _require_cv2()
        import onnxruntime as ort

        self.model_path = str(model_path)
        self.conf = float(conf)
        self.iou = float(iou)
        self.session = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if not inputs:
            raise OnnxRuntimeUnavailable("ONNX model has no inputs")
        self.input = inputs[0]
        shape = list(self.input.shape)
        if len(shape) != 4:
            raise OnnxRuntimeUnavailable(f"unexpected ONNX input shape {shape}")
        self.height = int(shape[2]) if isinstance(shape[2], int) else 640
        self.width = int(shape[3]) if isinstance(shape[3], int) else 640
        metadata = self.session.get_modelmeta().custom_metadata_map or {}
        self.metadata = dict(metadata)
        self.names = parse_class_names(metadata.get("names"))
        self.task = metadata.get("task") or "segment"
        self.end2end = str(metadata.get("end2end", "")).lower() == "true"

    # -- preprocessing ---------------------------------------------------
    def preprocess(self, image: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        canvas, scale, pad_x, pad_y = letterbox(image, self.width, self.height)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        return tensor, scale, pad_x, pad_y

    # -- inference -------------------------------------------------------
    def run(self, tensor: np.ndarray) -> list[np.ndarray]:
        return self.session.run(None, {self.input.name: tensor})

    # -- postprocessing --------------------------------------------------
    def _decode(self, output0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return boxes (xyxy, network space), confidences, class ids, mask coefficients."""
        predictions = np.asarray(output0)
        if predictions.ndim == 3:
            predictions = predictions[0]
        mask_channels = 32 if self.task == "segment" else 0
        # end2end heads list detections as rows ([300, 6+masks]); raw heads list
        # anchors as columns ([4+nc+masks, 8400]), so more rows than columns means
        # the NMS is already baked into the graph.
        end2end = self.end2end or predictions.shape[0] > predictions.shape[1]
        if end2end:
            # end2end head: [x1, y1, x2, y2, conf, cls, coeffs...]
            valid = predictions[:, 4] >= self.conf
            predictions = predictions[valid]
            order = predictions[:, 4].argsort()[::-1]
            predictions = predictions[order]
            boxes = predictions[:, :4].astype(np.float32)
            confidences = predictions[:, 4].astype(np.float32)
            classes = predictions[:, 5].astype(np.int32)
            coefficients = predictions[:, 6:].astype(np.float32)
            return boxes, confidences, classes, coefficients
        # raw head: (4 + nc + 32, anchors)
        if predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.T
        class_count = predictions.shape[1] - 4 - mask_channels
        class_scores = predictions[:, 4:4 + class_count]
        coefficients = predictions[:, 4 + class_count:].astype(np.float32)
        classes = class_scores.argmax(axis=1).astype(np.int32)
        confidences = class_scores.max(axis=1).astype(np.float32)
        valid = confidences >= self.conf
        predictions = predictions[valid]
        coefficients = coefficients[valid]
        classes = classes[valid]
        confidences = confidences[valid]
        centres = predictions[:, :4]
        boxes = np.empty_like(centres)
        boxes[:, 0] = centres[:, 0] - centres[:, 2] / 2
        boxes[:, 1] = centres[:, 1] - centres[:, 3] / 2
        boxes[:, 2] = centres[:, 0] + centres[:, 2] / 2
        boxes[:, 3] = centres[:, 1] + centres[:, 3] / 2
        keep: list[int] = []
        for class_id in np.unique(classes):
            class_indices = np.where(classes == class_id)[0]
            kept = _nms(boxes[class_indices], confidences[class_indices], self.iou)
            keep.extend(int(class_indices[index]) for index in kept)
        keep.sort(key=lambda index: -confidences[index])
        return boxes[keep], confidences[keep], classes[keep], coefficients[keep]

    def _mask_to_image(self, mask: np.ndarray, width: int, height: int, gain: tuple[float, int, int] | None) -> np.ndarray:
        """Map a prototype-resolution mask back onto the original image.

        The prototypes live in the letterboxed network frame, so the grey
        padding has to be dropped first: resizing the padded mask straight to
        the original size shifts every mask towards the image centre.
        """
        if gain is None:
            return cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
        scale, pad_x, pad_y = gain
        network = cv2.resize(mask, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        content_w, content_h = int(round(width * scale)), int(round(height * scale))
        crop = network[pad_y:pad_y + content_h, pad_x:pad_x + content_w]
        if crop.size == 0:
            return cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)

    def _masks(
        self,
        coefficients: np.ndarray,
        protos: np.ndarray,
        boxes: np.ndarray,
        image_shape: tuple[int, int],
        gain: tuple[float, int, int] | None = None,
    ) -> list[list[float] | None]:
        height, width = image_shape
        if coefficients.size == 0 or protos is None:
            return [None] * len(coefficients)
        channels, mask_h, mask_w = protos.shape
        flat = protos.reshape(channels, -1)
        logits = coefficients @ flat
        masks = logits.reshape(-1, mask_h, mask_w)
        rows = np.arange(height)[:, None]
        columns = np.arange(width)[None, :]
        polygons: list[list[float] | None] = []
        for index, mask in enumerate(masks):
            resized = self._mask_to_image(mask, width, height, gain)
            x1, y1, x2, y2 = (float(value) for value in boxes[index])
            inside = (columns >= x1) & (columns < x2) & (rows >= y1) & (rows < y2)
            binary = (resized > 0.0) & inside
            polygons.append(_polygon_from_mask(binary, width, height))
        return polygons

    def detect(self, image: np.ndarray, conf: float | None = None, with_timing: bool = False):
        """Run one BGR image; returns detections and (optionally) timing plus raw outputs."""
        if conf is not None:
            self.conf = float(conf)
        timings: dict[str, float] = {}
        started = time.perf_counter()
        tensor, scale, pad_x, pad_y = self.preprocess(image)
        timings["preprocess"] = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        outputs = self.run(tensor)
        timings["inference"] = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        height, width = image.shape[:2]
        boxes, confidences, classes, coefficients = self._decode(outputs[0])
        # network space -> original image space
        original_boxes = np.empty_like(boxes)
        original_boxes[:, 0] = (boxes[:, 0] - pad_x) / scale
        original_boxes[:, 1] = (boxes[:, 1] - pad_y) / scale
        original_boxes[:, 2] = (boxes[:, 2] - pad_x) / scale
        original_boxes[:, 3] = (boxes[:, 3] - pad_y) / scale
        original_boxes[:, 0::2] = original_boxes[:, 0::2].clip(0, width)
        original_boxes[:, 1::2] = original_boxes[:, 1::2].clip(0, height)
        protos = outputs[1][0] if len(outputs) > 1 else None
        polygons = (
            self._masks(coefficients, protos, original_boxes, (height, width), (scale, pad_x, pad_y))
            if self.task == "segment"
            else [None] * len(original_boxes)
        )
        detections = []
        for index in range(len(original_boxes)):
            class_id = int(classes[index])
            item = {
                "class_id": class_id,
                "class_name": self.names.get(class_id, str(class_id)),
                "confidence": float(confidences[index]),
                "box": [float(value) for value in original_boxes[index]],
            }
            if polygons[index]:
                item["polygon"] = polygons[index]
            detections.append(item)
        timings["postprocess"] = (time.perf_counter() - started) * 1000
        if with_timing:
            return detections, timings, outputs
        return detections, timings

    # -- rendering -------------------------------------------------------
    def annotate(self, image: np.ndarray, detections: list[dict]) -> np.ndarray:
        annotated = image.copy()
        overlay = image.copy()
        for detection in detections:
            color = _PALETTE[int(detection["class_id"]) % len(_PALETTE)]
            polygon = detection.get("polygon")
            if polygon:
                points = np.array(
                    [[round(polygon[index] * image.shape[1]), round(polygon[index + 1] * image.shape[0])]
                     for index in range(0, len(polygon) - 1, 2)],
                    dtype=np.int32,
                )
                if len(points) >= 3:
                    cv2.fillPoly(overlay, [points], color)
                    cv2.polylines(annotated, [points], True, color, 1, cv2.LINE_AA)
        if detections:
            annotated = cv2.addWeighted(overlay, 0.45, annotated, 0.55, 0)
        for detection in detections:
            color = _PALETTE[int(detection["class_id"]) % len(_PALETTE)]
            x1, y1, x2, y2 = (int(round(value)) for value in detection["box"])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
            label = f"{detection['class_name']} {detection['confidence']:.2f}"
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.rectangle(annotated, (x1, max(y1 - text_h - 4, 0)), (x1 + text_w + 2, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 1, max(y1 - 2, text_h)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        return annotated
