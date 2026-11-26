import argparse
import json
import platform
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from yolo_factory.models.gates import box_iou, file_metadata

SUPPORTED_IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def _export_onnx_isolated(
    pt_path: Path,
    attempt_directory: Path,
    image_size: int,
    *,
    model_loader=None,
) -> Path:
    if model_loader is None:
        from ultralytics import YOLO

        model_loader = YOLO
    export_directory = (attempt_directory / "exported").resolve()
    export_directory.mkdir(parents=True, exist_ok=True)
    local_pt = export_directory / "source.pt"
    shutil.copy2(pt_path, local_pt)
    try:
        exported = Path(model_loader(str(local_pt)).export(
            format="onnx", imgsz=image_size, opset=17, dynamic=False, simplify=True,
        )).resolve()
        if not exported.is_relative_to(export_directory):
            raise ValueError("gate ONNX export escaped the attempt directory")
        if not exported.is_file():
            raise ValueError("gate ONNX export did not create an artifact")
        return exported
    finally:
        local_pt.unlink(missing_ok=True)


def _samples(data_yaml: Path, limit: int = 5) -> list[str]:
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("data.yaml must contain a mapping")

    root_value = payload.get("path", ".")
    if not isinstance(root_value, str):
        raise ValueError("data.yaml 'path' must be a string")

    val_value = payload.get("val")
    test_value = payload.get("test")
    split_value = val_value if val_value is not None and val_value != "" else test_value
    if split_value is None or split_value == "":
        raise ValueError("data.yaml must define a non-empty 'val' or 'test' split path")
    if not isinstance(split_value, str):
        raise ValueError("data.yaml 'val' or 'test' split path must be a string")
    if not split_value.strip():
        raise ValueError("data.yaml must define a non-empty 'val' or 'test' split path")

    root = (data_yaml.parent / root_value).resolve()
    image_root = (root / split_value).resolve()
    if not image_root.is_dir():
        raise ValueError(f"dataset split directory does not exist: {image_root}")

    candidates = [
        path
        for path in sorted(image_root.iterdir())
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    if not candidates:
        raise ValueError(f"dataset split directory contains no supported images: {image_root}")
    # Prefer frames that actually contain labelled objects so the gate compares
    # something real.  Background-only frames remain the fallback: they are
    # legitimate validation images, they just cannot prove export consistency.
    label_directory = _label_directory(image_root)
    labeled = [path for path in candidates if _has_labels(path, label_directory)]
    labeled_set = set(labeled)
    unlabeled = [path for path in candidates if path not in labeled_set]
    samples = _evenly_spaced(labeled, limit)
    remaining = limit - len(samples)
    if remaining > 0:
        samples.extend(_evenly_spaced(unlabeled, remaining))
    return [str(path) for path in samples]


def _label_directory(image_root: Path) -> Path | None:
    """Return the YOLO labels directory that mirrors the split, if any.

    Datasets ship both ``images/val`` + ``labels/val`` and ``val/images`` +
    ``val/labels``; the release builder emits the latter.
    """
    if image_root.name == "images":
        candidate = image_root.parent / "labels"
        return candidate if candidate.is_dir() else None
    if image_root.parent.name == "images":
        candidate = image_root.parent.parent / "labels" / image_root.name
        return candidate if candidate.is_dir() else None
    return None


def _has_labels(image: Path, label_directory: Path | None) -> bool:
    if label_directory is None:
        return False
    label = label_directory / f"{image.stem}.txt"
    try:
        return label.is_file() and bool(label.read_text(encoding="utf-8").strip())
    except OSError:
        return False


def _evenly_spaced(paths: list[Path], limit: int) -> list[Path]:
    if limit <= 0 or not paths:
        return []
    if len(paths) <= limit:
        return list(paths)
    indices = np.rint(np.linspace(0, len(paths) - 1, limit)).astype(int)
    return [paths[index] for index in indices]


def _rasterize_polygon(polygon: list[float] | np.ndarray | None, image_shape: tuple[int, int]) -> np.ndarray | None:
    """Turn normalized xy pairs into a boolean mask on the original image."""
    if polygon is None:
        return None
    points = np.asarray(polygon, dtype=np.float64).reshape(-1)
    if points.size < 6 or points.size % 2:
        return None
    height, width = image_shape
    pixels = np.stack(
        [
            np.round(points[0::2] * width),
            np.round(points[1::2] * height),
        ],
        axis=1,
    ).astype(np.int32)
    raster = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(raster, [pixels], 1)
    return raster.astype(bool)


def _normalize_pt(result, image_shape: tuple[int, int]) -> list[dict]:
    boxes = result.boxes
    if boxes is None:
        return []
    xyxy = boxes.xyxy.detach().cpu().numpy()
    confidences = boxes.conf.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy()
    height, width = image_shape
    xy = getattr(result.masks, "xy", None) if result.masks is not None else None
    normalized = []
    for index in range(len(xyxy)):
        mask = None
        if xy is not None and index < len(xy) and len(xy[index]):
            polygon = np.asarray(xy[index], dtype=np.float64).reshape(-1, 2)
            normalized_polygon = np.stack(
                [polygon[:, 0] / width, polygon[:, 1] / height], axis=1
            ).reshape(-1)
            mask = _rasterize_polygon(normalized_polygon, image_shape)
        normalized.append({
            "class_id": int(classes[index]),
            "confidence": float(confidences[index]),
            "box": [float(value) for value in xyxy[index]],
            "mask": mask,
        })
    return normalized


def _normalize_onnx(detections: list[dict], image_shape: tuple[int, int]) -> list[dict]:
    normalized = []
    for detection in detections:
        normalized.append({
            "class_id": int(detection["class_id"]),
            "confidence": float(detection["confidence"]),
            "box": [float(value) for value in detection["box"]],
            "mask": _rasterize_polygon(detection.get("polygon"), image_shape),
        })
    return normalized


def _predict(model, source: str, *, image_size: int, device: str):
    return model.predict(
        source=source,
        imgsz=image_size,
        conf=0.25,
        max_det=100,
        device=device,
        rect=False,
        verbose=False,
    )[0]


def _mask_iou(left: np.ndarray | None, right: np.ndarray | None) -> float | None:
    if left is None and right is None:
        return None
    if left is None or right is None:
        return 0.0
    if left.shape != right.shape:
        right = cv2.resize(right.astype(np.float32), (left.shape[1], left.shape[0]), interpolation=cv2.INTER_NEAREST)
    left_binary = left > 0.5
    right_binary = right > 0.5
    union = np.logical_or(left_binary, right_binary).sum()
    return float(np.logical_and(left_binary, right_binary).sum() / union) if union else 1.0


def _compare(pt_items: list[dict], onnx_items: list[dict], task_type: str) -> dict:
    assignments: list[tuple[int, int]] = []
    class_ids = sorted({item["class_id"] for item in pt_items} | {item["class_id"] for item in onnx_items})
    for class_id in class_ids:
        pt_indices = [index for index, item in enumerate(pt_items) if item["class_id"] == class_id]
        onnx_indices = [index for index, item in enumerate(onnx_items) if item["class_id"] == class_id]
        if not pt_indices or not onnx_indices:
            continue
        scores = np.zeros((len(pt_indices), len(onnx_indices)), dtype=np.float64)
        for row, pt_index in enumerate(pt_indices):
            for column, onnx_index in enumerate(onnx_indices):
                box_score = box_iou(pt_items[pt_index]["box"], onnx_items[onnx_index]["box"])
                mask_score = _mask_iou(pt_items[pt_index]["mask"], onnx_items[onnx_index]["mask"])
                scores[row, column] = box_score if task_type != "segment" or mask_score is None else (box_score + mask_score) / 2
        rows, columns = linear_sum_assignment(-scores)
        assignments.extend((pt_indices[row], onnx_indices[column]) for row, column in zip(rows, columns))

    pairs = []
    for pt_index, onnx_index in sorted(assignments):
        pt_item = pt_items[pt_index]
        onnx_item = onnx_items[onnx_index]
        pair = {
            "pt_index": pt_index,
            "onnx_index": onnx_index,
            "class_id": pt_item["class_id"],
            "box_iou": box_iou(pt_item["box"], onnx_item["box"]),
            "confidence_delta": abs(pt_item["confidence"] - onnx_item["confidence"]),
        }
        if task_type == "segment":
            pair["mask_iou"] = _mask_iou(pt_item["mask"], onnx_item["mask"])
            pair["mask_passed"] = pair["mask_iou"] is not None and pair["mask_iou"] >= 0.75
        pair["passed"] = pair["box_iou"] >= 0.8 and pair["confidence_delta"] <= 0.15
        pairs.append(pair)
    effective = bool(pairs)
    passed_pairs = sum(1 for pair in pairs if pair["passed"])
    # An image where neither detector sees anything is not evidence either way:
    # it must never count as a verified comparison, or a gate can go green
    # without comparing a single box.  It still counts as agreement, though, so
    # a genuinely empty background frame does not fail a healthy model; run()
    # refuses to pass a gate that produced no effective comparison at all.
    passed = (not pt_items and not onnx_items) or (
        effective and len(pt_items) == len(onnx_items) == passed_pairs == len(pairs)
    )
    mask_consistency = task_type != "segment" or (
        effective and all(pair.get("mask_passed", False) for pair in pairs)
    )
    return {
        "passed": passed,
        "mask_consistency": mask_consistency,
        "effective": effective,
        "pt_count": len(pt_items),
        "onnx_count": len(onnx_items),
        "pairs": pairs,
    }


def _write_comparison_overlay(
    source: Path,
    pt_items: list[dict],
    onnx_items: list[dict],
    pairs: list[dict],
    output: Path,
) -> None:
    image = cv2.imread(str(source))
    if image is None:
        raise ValueError(f"unable to read gate sample image: {source}")
    height, width = image.shape[:2]
    overlay = image.copy()
    for pair in pairs:
        if pair["passed"]:
            continue
        for item, color in (
            (pt_items[pair["pt_index"]], (40, 40, 230)),
            (onnx_items[pair["onnx_index"]], (230, 210, 30)),
        ):
            mask = item.get("mask")
            if mask is not None:
                resized = cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST) > 0.5
                overlay[resized] = color
            x1, y1, x2, y2 = (int(round(value)) for value in item["box"])
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
    rendered = cv2.addWeighted(image, 0.55, overlay, 0.45, 0)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), rendered):
        raise ValueError(f"unable to write gate comparison image: {output}")


def _verdict(task_type: str, consistency_passed: bool, mask_consistency_passed: bool) -> bool:
    """Overall gate result; segment must reproduce masks, not just boxes.

    Box IoU alone cannot catch a mask that collapsed towards the image centre,
    which is exactly the production incident this gate exists for.
    """
    return consistency_passed and (task_type != "segment" or mask_consistency_passed)


def _coverage(sample_reports: list[dict], task_type: str) -> tuple[bool, bool, int]:
    """Aggregate per-sample reports; a gate that compared nothing cannot pass."""
    effective_reports = [report for report in sample_reports if report["effective"]]
    consistency_passed = (
        bool(sample_reports)
        and bool(effective_reports)
        and all(report["passed"] for report in sample_reports)
    )
    mask_consistency_passed = task_type != "segment" or (
        bool(effective_reports)
        and all(report["mask_consistency"] for report in effective_reports)
    )
    return consistency_passed, mask_consistency_passed, len(effective_reports)


def run(manifest_path: Path) -> int:
    from ultralytics import YOLO
    import torch
    import ultralytics

    from yolo_factory.inference.onnx_engine import OnnxDetector

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pt_path = Path(manifest["pt_path"]).resolve()
    data_yaml = Path(manifest["data_yaml_path"]).resolve()
    output = manifest_path.parent / "result.json"
    task_type = manifest["task_type"]
    pt_model = YOLO(str(pt_path))
    onnx_path = _export_onnx_isolated(pt_path, manifest_path.parent, manifest["image_size"])
    # The gate has to exercise the same code path production runs.  Loading the
    # ONNX through ultralytics used to hide OnnxDetector bugs — most recently the
    # letterbox padding error that shifted every mask towards the image centre
    # while the gate stayed green.
    onnx_detector = OnnxDetector(str(onnx_path), conf=0.25)
    onnx_detector.task = task_type
    sample_reports = []
    for sample_index, source in enumerate(_samples(data_yaml), start=1):
        image = cv2.imread(str(source))
        if image is None:
            raise ValueError(f"unable to read gate sample image: {source}")
        image_shape = image.shape[:2]
        pt_result = _predict(pt_model, source, image_size=manifest["image_size"], device=manifest["device"])
        onnx_detections, _ = onnx_detector.detect(image, conf=0.25)
        pt_items = _normalize_pt(pt_result, image_shape)
        onnx_items = _normalize_onnx(onnx_detections, image_shape)
        sample_report = {"source": source, **_compare(pt_items, onnx_items, task_type)}
        if manifest["task_type"] == "segment" and (
            not sample_report["passed"] or not sample_report["mask_consistency"]
        ):
            comparison_path = manifest_path.parent / f"comparison-{sample_index}.jpg"
            _write_comparison_overlay(Path(source), pt_items, onnx_items, sample_report["pairs"], comparison_path)
            sample_report["comparison_path"] = str(comparison_path.resolve())
        sample_reports.append(sample_report)
    consistency_passed, mask_consistency_passed, effective_count = _coverage(
        sample_reports, task_type
    )
    passed = _verdict(task_type, consistency_passed, mask_consistency_passed)
    result = {
        "passed": passed,
        "gates": {
            "training": True,
            "pt": True,
            "onnx": onnx_path.is_file(),
            "consistency": consistency_passed,
            "mask_consistency": mask_consistency_passed,
        },
        "coverage": {"samples": len(sample_reports), "effective": effective_count},
        "artifacts": {"pt": file_metadata(pt_path), "onnx": file_metadata(onnx_path)},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "cuda": str(torch.version.cuda), "ultralytics": ultralytics.__version__},
        "samples": sample_reports,
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if passed else 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    return run(parser.parse_args().manifest)


if __name__ == "__main__":
    raise SystemExit(main())
