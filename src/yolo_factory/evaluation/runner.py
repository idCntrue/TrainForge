"""Subprocess entry point for evaluation jobs.

Two job kinds share this runner because they share the process lifecycle:
``threshold`` loads the production ONNX graph and walks a labelled split,
``false_alarm`` only reads an existing inference result and re-decodes alarm
frames.  The API never runs either inline: threshold evaluation on 300 images
takes minutes on the 2-core host, and the ONNX session must not share memory
with the API process.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from yolo_factory.evaluation.errors import image_errors
from yolo_factory.evaluation.false_alarm import analyze_alarms, iter_result_items
from yolo_factory.evaluation.thresholds import build_threshold_recommendation, parse_label_text

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp", ".tif", ".tiff"}
# Enough for an operator to work through a bad split without turning the
# evaluation payload into a second copy of the dataset.  Totals are counted
# over every error image; only this many are listed.
ERROR_IMAGE_LIMIT = 300


def _emit(path: Path, status: str, progress: float, message: str) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({
            "status": status,
            "progress": progress,
            "message": message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }, sort_keys=True) + "\n")


def _read_image(path: Path):
    import cv2

    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"image is empty: {path}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not decode image: {path}")
    return image


def _image_files(directory: Path) -> list[Path]:
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _frame_id_map(split_index_file: str | None) -> dict[str, str]:
    """Map release image names back to annotation frames for the error gallery.

    Only the explicit ``split-index.json`` is read.  Legacy releases without it
    cannot be mapped, and re-deriving hashes for them belongs to the release
    tooling, not to every evaluation run.
    """
    if not split_index_file:
        return {}
    try:
        payload = json.loads(Path(split_index_file).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    mapping: dict[str, str] = {}
    for sample in payload.get("samples") or []:
        if not isinstance(sample, dict):
            continue
        name = sample.get("image_name")
        frame_id = sample.get("frame_id")
        if name and frame_id and not str(frame_id).startswith("legacy:"):
            mapping[str(name)] = str(frame_id)
    return mapping


def _relative_to(path: Path, root: Path | None) -> str:
    if root is not None:
        try:
            return path.resolve().relative_to(root).as_posix()
        except ValueError:
            pass
    return path.name


def _scale_ground_truth(ground_truth: list[dict], width: int, height: int) -> list[dict]:
    """Map normalized YOLO label boxes onto the image's pixel space.

    ``parse_label_text`` returns ``[x1, y1, x2, y2]`` in 0..1, while
    ``OnnxDetector.detect`` returns boxes clipped to the original image in
    pixels.  Matching the two without this conversion yields zero IoU for every
    pair, which looks like "the model detects nothing" on a val set full of
    predictions.
    """
    return [
        {
            "class_id": item["class_id"],
            "box": [
                item["box"][0] * width,
                item["box"][1] * height,
                item["box"][2] * width,
                item["box"][3] * height,
            ],
        }
        for item in ground_truth
    ]


def _run_threshold(manifest: dict, progress_path: Path, output_directory: Path) -> dict:
    from yolo_factory.inference.onnx_engine import OnnxDetector

    split_dir = Path(manifest["split_dir"])
    labels_dir = Path(manifest["labels_dir"])
    model_classes = [str(name) for name in manifest["model_classes"]]
    task_classes = [str(name) for name in manifest["task_classes"]]
    aliases = {str(key): str(value) for key, value in (manifest.get("class_aliases") or {}).items()}
    task_to_model: dict[int, int] = {}
    task_name_to_model = {name: index for index, name in enumerate(model_classes)}
    for task_id, task_name in enumerate(task_classes):
        model_name = aliases.get(task_name, task_name)
        if model_name in task_name_to_model:
            task_to_model[task_id] = task_name_to_model[model_name]

    images = _image_files(split_dir)
    if not images:
        raise ValueError(f"split contains no images: {split_dir}")
    limit = manifest.get("max_images")
    if limit:
        images = images[: int(limit)]

    frame_ids = _frame_id_map(manifest.get("split_index_file"))
    release_root = Path(manifest["release_root"]).resolve() if manifest.get("release_root") else None

    _emit(progress_path, "running", 3, f"Loading ONNX model; {len(images)} image(s) to evaluate")
    engine = OnnxDetector(manifest["artifact_path"], conf=float(manifest.get("conf_floor", 0.01)))
    conf_floor = float(manifest.get("conf_floor", 0.01))

    samples = []
    unmapped: dict[str, int] = {}
    missing_labels = 0
    failed_images = 0
    for processed, image_path in enumerate(images, start=1):
        label_path = labels_dir / f"{image_path.stem}.txt"
        ground_truth = []
        if label_path.is_file():
            try:
                raw_truth = parse_label_text(label_path.read_text(encoding="utf-8"), manifest["task_type"])
            except OSError:
                raw_truth = []
            for item in raw_truth:
                model_id = task_to_model.get(item["class_id"])
                if model_id is None:
                    task_name = task_classes[item["class_id"]] if 0 <= item["class_id"] < len(task_classes) else str(item["class_id"])
                    unmapped[task_name] = unmapped.get(task_name, 0) + 1
                    continue
                ground_truth.append({"class_id": model_id, "box": item["box"]})
        else:
            missing_labels += 1
        try:
            image = _read_image(image_path)
        except ValueError:
            failed_images += 1
            if processed % 10 == 0 or processed == len(images):
                _emit(progress_path, "running", min(95.0, 5 + 90 * processed / len(images)), f"Processed {processed}/{len(images)} image(s)")
            continue
        height, width = image.shape[:2]
        ground_truth = _scale_ground_truth(ground_truth, width, height)
        detections, _ = engine.detect(image, conf=conf_floor)
        predictions = [
            {
                "class_id": int(detection["class_id"]),
                "confidence": float(detection["confidence"]),
                "box": [float(value) for value in detection["box"]],
            }
            for detection in detections
        ]
        samples.append({
            "predictions": predictions,
            "ground_truth": ground_truth,
            "image_name": image_path.name,
            "image_relpath": _relative_to(image_path, release_root),
            "frame_id": frame_ids.get(image_path.name),
            "width": width,
            "height": height,
        })
        if processed % 10 == 0 or processed == len(images):
            _emit(progress_path, "running", min(95.0, 5 + 90 * processed / len(images)), f"Processed {processed}/{len(images)} image(s)")

    _emit(progress_path, "running", 96, "Computing precision/recall/F1 curve")
    recommendation = build_threshold_recommendation(
        samples,
        class_names=model_classes,
        iou=float(manifest.get("iou", 0.5)),
        conf_floor=conf_floor,
    )
    recommendation["split"] = manifest.get("split", "val")
    recommendation["dataset"] = {
        "split_dir": str(split_dir),
        "labels_dir": str(labels_dir),
        "image_count": len(images),
        "evaluated_images": len(samples),
        "missing_label_files": missing_labels,
        "failed_images": failed_images,
        "unmapped_ground_truth": unmapped,
        "max_images": limit,
    }
    recommendation["model_version_id"] = manifest.get("model_version_id")
    recommendation["artifact_path"] = manifest.get("artifact_path")
    error_summary = _write_error_images(
        samples,
        recommendation,
        output_directory,
        class_names=model_classes,
        iou=float(manifest.get("iou", 0.5)),
        evaluation_id=manifest.get("evaluation_id"),
        task_id=manifest.get("task_id"),
    )
    if error_summary is not None:
        recommendation["errors"] = error_summary
    (output_directory / "threshold-recommendation.json").write_text(
        json.dumps(recommendation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return recommendation


def _write_error_images(
    samples: list[dict],
    recommendation: dict,
    output_directory: Path,
    *,
    class_names: list[str],
    iou: float,
    evaluation_id: str | None,
    task_id: str | None,
) -> dict | None:
    """List images that are wrong at the recommended threshold.

    The gallery is what makes the threshold number actionable: each entry can
    be opened in the annotation page when ``split-index.json`` maps the release
    image back to a frame.  Full box details are written to a separate file so
    ``result.json`` (embedded in list responses) stays small.
    """
    best = recommendation.get("best")
    if not best:
        return None
    threshold = float(best["threshold"])
    entries: list[dict] = []
    error_images = 0
    total_false_positive = 0
    total_false_negative = 0
    total_wrong_class = 0
    for sample in samples:
        detail = image_errors(
            sample["predictions"],
            sample["ground_truth"],
            threshold=threshold,
            iou=iou,
            class_names=class_names,
        )
        total_false_positive += detail["false_positive"]
        total_false_negative += detail["false_negative"]
        total_wrong_class += detail["wrong_class"]
        if not (detail["false_positive"] or detail["false_negative"] or detail["wrong_class"]):
            continue
        error_images += 1
        entries.append({
            "image_name": sample["image_name"],
            "image_relpath": sample["image_relpath"],
            "frame_id": sample.get("frame_id"),
            "width": sample.get("width"),
            "height": sample.get("height"),
            **detail,
        })
    entries.sort(
        key=lambda item: (
            -(item["false_positive"] + item["false_negative"] + item["wrong_class"]),
            item["image_name"],
        )
    )
    listed = entries[:ERROR_IMAGE_LIMIT]
    report = {
        "schema_version": 1,
        "evaluation_id": evaluation_id,
        "task_id": task_id,
        "threshold": threshold,
        "iou": iou,
        "class_names": list(class_names),
        "counts": {
            "error_images": error_images,
            "false_positive": total_false_positive,
            "false_negative": total_false_negative,
            "wrong_class": total_wrong_class,
        },
        "images": listed,
        "truncated": len(entries) > len(listed),
    }
    (output_directory / "threshold-errors.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "threshold": threshold,
        "image_count": error_images,
        "false_positive": total_false_positive,
        "false_negative": total_false_negative,
        "wrong_class": total_wrong_class,
        "file": "threshold-errors.json",
        "truncated": report["truncated"],
        "task_id": task_id,
    }


def _save_alarm_frames(
    video_path: Path,
    output_directory: Path,
    alarm_frames: list[dict],
    *,
    limit: int,
) -> list[dict]:
    import cv2

    if limit <= 0 or not alarm_frames:
        return []
    indices = sorted({int(item["frame_index"]) for item in alarm_frames})[:limit]
    frame_dir = output_directory / "alarm-frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"could not reopen the source video to save alarm frames: {video_path}")
    try:
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            available, image = capture.read()
            if not available:
                continue
            destination = frame_dir / f"frame-{index:08d}.jpg"
            if not cv2.imwrite(str(destination), image):
                continue
            saved.append({"frame_index": index, "image_path": str(destination.resolve())})
    finally:
        capture.release()
    return saved


def _run_false_alarm(manifest: dict, progress_path: Path, output_directory: Path) -> dict:
    import cv2

    result_path = Path(manifest["source_result_path"])
    video_path = Path(manifest["video_path"])
    if not result_path.is_file():
        raise ValueError(f"source inference result is missing: {result_path}")
    if not video_path.is_file():
        raise ValueError(f"source video is missing: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"could not open source video: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0:
            fps = 25.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0) or None
    finally:
        capture.release()

    _emit(progress_path, "running", 10, "Reading per-frame detections from the inference result")
    frames = (
        {
            "index": int(item.get("index", position)),
            "detections": item.get("detections") or [],
        }
        for position, item in enumerate(iter_result_items(result_path))
    )
    analysis = analyze_alarms(
        frames,
        fps=fps,
        confidence=float(manifest.get("confidence", 0.25)),
        consecutive=int(manifest.get("consecutive", 3)),
        cooldown_seconds=float(manifest.get("cooldown_seconds", 30)),
        frame_count=frame_count,
        ordered_input=True,
        alarm_frame_limit=int(manifest.get("alarm_frame_limit", 200)),
    )
    _emit(progress_path, "running", 80, "Saving alarm frames as negative-sample candidates")
    saved = _save_alarm_frames(
        video_path,
        output_directory,
        analysis["alarm_frames"],
        limit=int(manifest.get("save_frame_limit", 60)),
    )
    saved_by_index = {item["frame_index"]: item["image_path"] for item in saved}
    for frame in analysis["alarm_frames"]:
        path = saved_by_index.get(int(frame["frame_index"]))
        frame["image_path"] = path
    analysis["alarm_frames_saved"] = len(saved)
    analysis["source_run_id"] = manifest.get("source_run_id")
    analysis["source_result_path"] = str(result_path)
    analysis["video_path"] = str(video_path)
    (output_directory / "false-alarm.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return analysis


def run(manifest_path: Path) -> int:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    progress_path = manifest_path.parent / "progress.jsonl"
    output_directory = manifest_path.parent / "outputs"
    output_directory.mkdir(parents=True, exist_ok=False)
    kind = manifest.get("kind")
    if kind == "threshold":
        result = _run_threshold(manifest, progress_path, output_directory)
        summary = "Curve computed"
    elif kind == "false_alarm":
        result = _run_false_alarm(manifest, progress_path, output_directory)
        summary = f"{result['totals']['alarms']} alarm(s)"
    else:
        raise ValueError(f"unknown evaluation kind: {kind}")
    payload = {
        "evaluation_id": manifest.get("evaluation_id"),
        "kind": kind,
        "result": result,
    }
    (manifest_path.parent / "result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _emit(progress_path, "completed", 100, summary)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--process-token")
    manifest_path = parser.parse_args().manifest
    try:
        return run(manifest_path)
    except Exception as exc:  # noqa: BLE001 - the runner reports, not raises
        _emit(manifest_path.parent / "progress.jsonl", "failed", 100, f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
