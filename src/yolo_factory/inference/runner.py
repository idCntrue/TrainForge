import argparse
import json
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ONNX_RAW_PREVIEW_LIMIT = 256


class _FrameResultSpool:
    """Keep per-frame JSON on disk and publish the result atomically."""
    def __init__(self):
        self.stream = tempfile.TemporaryFile(mode='w+', encoding='utf-8')
        self.count = 0

    def append(self, item: dict) -> None:
        if self.count:
            self.stream.write(',')
        json.dump(item, self.stream, ensure_ascii=False)
        self.count += 1

    def publish(self, path: Path, manifest: dict, media: list[str], sources: list[dict] | None = None) -> None:
        temporary = path.with_suffix('.json.tmp')
        try:
            with temporary.open('w', encoding='utf-8') as output:
                prefix = {key: manifest[key] for key in ('run_id', 'runtime', 'mode')}
                output.write(json.dumps(prefix, ensure_ascii=False)[:-1] + ',"items":[')
                self.stream.seek(0)
                shutil.copyfileobj(self.stream, output)
                output.write('],"media":' + json.dumps(media, ensure_ascii=False))
                if sources is not None:
                    output.write(',"sources":[')
                    for index, source in enumerate(sources):
                        if index:
                            output.write(',')
                        fields = {key: value for key, value in source.items() if key != 'item_indexes'}
                        output.write(json.dumps(fields, ensure_ascii=False)[:-1] + ',"item_indexes":[')
                        start, count = source['item_start'], source['item_count']
                        for offset in range(count):
                            if offset:
                                output.write(',')
                            output.write(str(start + offset))
                        output.write(']}')
                    output.write(']')
                output.write('}')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
            self.stream.close()


def _emit(path: Path, status: str, progress: float, message: str) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({"status": status, "progress": progress, "message": message, "timestamp": datetime.now(timezone.utc).isoformat()}, sort_keys=True) + "\n")


def _detections(result) -> list[dict]:
    boxes = result.boxes
    if boxes is None:
        return []
    xyxy = boxes.xyxy.detach().cpu().numpy()
    confidence = boxes.conf.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy()
    names = result.names
    masks = result.masks.xyn if result.masks is not None else None
    detections = []
    for index in range(len(xyxy)):
        class_id = int(classes[index])
        item = {
            "class_id": class_id,
            "class_name": names[class_id],
            "confidence": float(confidence[index]),
            "box": [float(value) for value in xyxy[index]],
        }
        if masks is not None and index < len(masks):
            item["polygon"] = [float(value) for point in masks[index] for value in point]
        detections.append(item)
    return detections


def _onnx_tensor_summary(name: str, tensor, *, preview_limit: int = ONNX_RAW_PREVIEW_LIMIT) -> dict:
    values = np.asarray(tensor)
    flattened = values.reshape(-1)
    preview = []
    for value in flattened[:preview_limit]:
        number = float(value)
        preview.append(number if np.isfinite(number) else None)
    finite_values = flattened[np.isfinite(flattened)]
    return {
        "name": name,
        "shape": list(values.shape),
        "dtype": str(values.dtype),
        "elements": int(values.size),
        "min": float(finite_values.min()) if finite_values.size else None,
        "max": float(finite_values.max()) if finite_values.size else None,
        "preview": preview,
    }


def _as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _predictor_input_tensor(predictor) -> np.ndarray:
    input_tensor = getattr(predictor, "im", None)
    if input_tensor is None:
        batch = getattr(predictor, "batch", None)
        if not isinstance(batch, tuple) or len(batch) < 2:
            raise RuntimeError("Ultralytics predictor did not retain an input batch")
        input_tensor = predictor.preprocess(batch[1])
    return _as_numpy(input_tensor)


def _capture_onnx_output(predictor) -> dict:
    model = getattr(predictor, "model", None)
    session = getattr(model, "session", None) or getattr(getattr(model, "backend", None), "session", None)
    if session is None:
        raise RuntimeError("ONNX Runtime session is unavailable")
    input_nodes = session.get_inputs()
    if not input_nodes:
        raise RuntimeError("ONNX Runtime session has no input nodes")
    input_name = input_nodes[0].name
    input_tensor = _predictor_input_tensor(predictor)
    output_nodes = session.get_outputs()
    output_values = session.run(None, {input_name: input_tensor})
    return {
        "input": {"name": input_name, "shape": list(input_tensor.shape), "dtype": str(input_tensor.dtype)},
        "outputs": [
            _onnx_tensor_summary(node.name, output)
            for node, output in zip(output_nodes, output_values, strict=True)
        ],
        "preview_limit": ONNX_RAW_PREVIEW_LIMIT,
    }


def _raw_onnx_diagnostic(runtime: str, predictor) -> dict:
    if runtime != "onnx":
        return {"raw_onnx_output_error": "原始 ONNX 输出仅适用于 ONNX Runtime 推理"}
    try:
        return {"raw_onnx_output": _capture_onnx_output(predictor)}
    except Exception as error:
        return {"raw_onnx_output_error": str(error)}


def prediction_source(manifest: dict):
    if manifest["mode"] in {"image", "video"}:
        return manifest["sources"][0]
    return manifest["sources"]


def prediction_inputs(manifest: dict) -> list:
    if manifest["mode"] == "batch" and manifest["runtime"] == "onnx":
        return list(manifest["sources"])
    return [prediction_source(manifest)]


def media_for_source(source: str, media: list[str]) -> str | None:
    stem = Path(source).stem
    return next((path for path in media if Path(path).stem == stem), None)


def ensure_browser_compatible_video(
    media: list[str],
    *,
    ffmpeg_executable: str | None = None,
    run_command=subprocess.run,
) -> list[str]:
    if not media:
        return media
    source = Path(media[0])
    if source.suffix.lower() == ".mp4":
        return media
    ffmpeg = ffmpeg_executable or shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required to create a browser-compatible inference video")
    destination = source.with_suffix(".mp4")
    run_command([
        ffmpeg, "-y", "-i", str(source), "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(destination),
    ], check=True, capture_output=True, text=True)
    if not destination.is_file():
        raise RuntimeError("FFmpeg completed without creating the inference MP4")
    source.unlink()
    return [str(destination.resolve())]


def _read_image(path: str) -> np.ndarray:
    import cv2

    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    return image


def _onnx_raw_diagnostic(engine, outputs) -> dict:
    return {
        "input": {
            "name": engine.input.name,
            "shape": [1, 3, engine.height, engine.width],
            "dtype": "tensor(float)",
        },
        "outputs": [
            _onnx_tensor_summary(node.name, value)
            for node, value in zip(engine.session.get_outputs(), outputs, strict=True)
        ],
        "preview_limit": ONNX_RAW_PREVIEW_LIMIT,
    }


def _run_onnx(manifest: dict, progress_path: Path, output_directory: Path) -> int:
    """Torch-free path: keeps the process under ~500 MB so CPU hosts can finish."""
    import cv2

    from yolo_factory.inference.onnx_engine import OnnxDetector

    _emit(progress_path, "running", 5, "Loading ONNX model (onnxruntime only)")
    engine = OnnxDetector(manifest["artifact_path"], conf=manifest["confidence"])
    _emit(progress_path, "running", 10, "Model loaded; inference started")
    annotated_directory = output_directory / "annotated"
    annotated_directory.mkdir(parents=True, exist_ok=True)
    source = prediction_source(manifest)
    mode = manifest["mode"]

    if mode == "video":
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {source}")
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        video_path = annotated_directory / f"{Path(source).stem}.avi"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("Could not open a video writer for annotated output")
        items = _FrameResultSpool()
        index = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                detections, timing, outputs = engine.detect(frame, with_timing=True)
                writer.write(engine.annotate(frame, detections))
                item = {
                    "index": index,
                    "source": source,
                    "detections": detections,
                    "speed": timing,
                    **({"raw_onnx_output": _onnx_raw_diagnostic(engine, outputs)} if index == 0 else {}),
                }
                items.append(item)
                index += 1
                if index == 1:
                    per_frame = timing["inference"] + timing["preprocess"] + timing["postprocess"]
                    remaining = max(total_frames - 1, 0) * per_frame / 1000
                    if remaining > 3600:
                        raise RuntimeError(
                            f"CPU inference would need about {remaining / 60:.0f} minutes for {total_frames} frames "
                            f"({per_frame / 1000:.1f} s/frame). Use image or batch mode, or run video inference on a GPU host."
                        )
                    _emit(progress_path, "running", 12, f"Frame 1/{total_frames or '?'} at {per_frame / 1000:.1f} s/frame")
                if total_frames and index % 10 == 0:
                    _emit(progress_path, "running", min(95, 10 + 85 * index / total_frames), f"Processed {index}/{total_frames} frames")
        finally:
            capture.release()
            writer.release()
        if index == 0:
            raise RuntimeError(f"No frames could be read from {source}")
        media = ensure_browser_compatible_video([str(video_path.resolve())])
        items.publish(progress_path.parent / "result.json", manifest, media)
        _emit(progress_path, "completed", 100, f"Completed {index} item(s)")
        return 0

    items = []
    normalized = prediction_inputs(manifest)
    for index, path in enumerate(normalized):
        image = _read_image(path)
        detections, timing, outputs = engine.detect(image, with_timing=True)
        annotated = engine.annotate(image, detections)
        destination = annotated_directory / f"{Path(path).stem}.jpg"
        cv2.imwrite(str(destination), annotated)
        items.append({
            "index": index,
            "source": path,
            "detections": detections,
            "speed": timing,
            "media_path": str(destination.resolve()),
            "raw_onnx_output": _onnx_raw_diagnostic(engine, outputs),
        })
        progress = min(95, 10 + 85 * (index + 1) / max(1, len(normalized)))
        _emit(progress_path, "running", progress, f"Processed {index + 1} item(s)")
    media = sorted(str(path.resolve()) for path in annotated_directory.rglob("*") if path.is_file())
    payload = {"run_id": manifest["run_id"], "runtime": manifest["runtime"], "mode": mode, "items": items, "media": media}
    (progress_path.parent / "result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _emit(progress_path, "completed", 100, f"Completed {len(items)} item(s)")
    return 0


def _run_mixed(manifest: dict, progress_path: Path) -> int:
    """Run each source through the existing single-source engine in isolation."""
    global _emit
    root = progress_path.parent
    annotated = root / "outputs" / "annotated"
    annotated.mkdir(parents=True, exist_ok=True)
    from yolo_factory.evaluation.false_alarm import iter_result_items
    from yolo_factory.inference.result_stream import _tail_metadata
    items, media, summaries = _FrameResultSpool(), [], []
    original_emit = _emit
    sources = manifest["sources"]
    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
    for index, source in enumerate(sources):
        kind = "video" if Path(source).suffix.lower() in video_extensions else "image"
        workspace = annotated / f"source-{index:04d}"
        workspace.mkdir()
        single = {**manifest, "mode": kind, "sources": [source]}
        child_manifest = workspace / "manifest.json"
        child_manifest.write_text(json.dumps(single, ensure_ascii=False), encoding="utf-8")
        started = time.monotonic()
        summary = {"index": index, "kind": kind, "source": source, "status": "failed", "error": None,
                   "item_start": items.count, "item_count": 0, "detections_count": 0, "frame_count": None, "media_path": None, "duration_ms": None}
        checkpoint, old_count = None, items.count
        original_emit(progress_path, "running", 5 + 90 * index / len(sources), f"处理第 {index + 1}/{len(sources)} 个素材：{Path(source).name}")

        def child_emit(path, status, progress, message):
            bounded = max(0, min(100, progress))
            original_emit(progress_path, "running", min(95, 5 + 90 * (index + bounded / 100) / len(sources)),
                          f"处理第 {index + 1}/{len(sources)} 个素材：{Path(source).name}（{message}）")

        try:
            _emit = child_emit
            code = run(child_manifest)
            if code != 0:
                raise RuntimeError(f"inference returned exit code {code}")
            result_path = workspace / 'result.json'
            metadata = {}
            def tail(initial, stream):
                metadata.update(_tail_metadata(initial, stream))
            child_count = sum(1 for _ in iter_result_items(result_path, tail_callback=tail))
            child_media = metadata.get('media') or []
            if not child_count:
                raise RuntimeError("No results produced for this source")
            artifact = child_media[0] if child_media else None
            checkpoint, old_count = items.stream.tell(), items.count
            for item in iter_result_items(result_path):
                item["index"] = items.count
                item["source"] = source
                if artifact and kind == "video":
                    item["media_path"] = artifact
                summary["detections_count"] += len(item.get("detections") or [])
                items.append(item)
            media.extend(child_media)
            summary.update(status="completed", item_count=child_count, frame_count=child_count if kind == "video" else None, media_path=artifact)
        except Exception as exc:
            if checkpoint is not None:
                items.stream.seek(checkpoint)
                items.stream.truncate()
                items.count = old_count
            summary['detections_count'] = 0
            summary["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            _emit = original_emit
            summary["duration_ms"] = round((time.monotonic() - started) * 1000, 2)
            summaries.append(summary)
    items.publish(root / "result.json", manifest, media, summaries)
    success = sum(item["status"] == "completed" for item in summaries)
    if not success:
        original_emit(progress_path, "failed", 100, "All sources failed: " + "; ".join(item["error"] or "unknown error" for item in summaries))
        return 1
    original_emit(progress_path, "completed", 100, f"Completed {success}/{len(sources)} sources")
    return 0


def run(manifest_path: Path) -> int:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    progress_path = manifest_path.parent / "progress.jsonl"
    if manifest["mode"] == "mixed":
        return _run_mixed(manifest, progress_path)
    if manifest["runtime"] == "onnx":
        output_directory = manifest_path.parent / "outputs"
        output_directory.mkdir()
        return _run_onnx(manifest, progress_path, output_directory)

    from ultralytics import YOLO

    _emit(progress_path, "running", 5, "Loading model")
    output_directory = manifest_path.parent / "outputs"
    output_directory.mkdir()
    model = YOLO(manifest["artifact_path"], task=manifest["task_type"])
    _emit(progress_path, "running", 10, "Model loaded; inference started")
    if manifest['mode'] == 'video':
        spool = _FrameResultSpool()
        for source in prediction_inputs(manifest):
            results = model.predict(source=source, conf=manifest['confidence'], device=manifest['device'],
                save=True, project=str(output_directory), name='annotated', exist_ok=True, stream=True, verbose=False)
            for result in results:
                index = spool.count
                spool.append({'index': index, 'source': str(result.path), 'detections': _detections(result),
                              'speed': result.speed, **_raw_onnx_diagnostic(manifest['runtime'], None)})
                _emit(progress_path, 'running', min(95, 10 + 85 * (index + 1) / max(1, len(manifest['sources']))),
                      f'Processed {index + 1} item(s)')
        media = sorted(str(path.resolve()) for path in (output_directory / 'annotated').rglob('*') if path.is_file())
        media = ensure_browser_compatible_video(media)
        count = spool.count
        spool.publish(manifest_path.parent / 'result.json', manifest, media)
        _emit(progress_path, 'completed', 100, f'Completed {count} item(s)')
        return 0
    normalized = []
    total_sources = len(manifest["sources"])
    for source in prediction_inputs(manifest):
        source_start = len(normalized)
        results = model.predict(
            source=source,
            conf=manifest["confidence"],
            device=manifest["device"],
            save=True,
            project=str(output_directory),
            name="annotated",
            exist_ok=True,
            stream=manifest["mode"] == "video",
            verbose=False,
        )
        for result in results:
            index = len(normalized)
            normalized.append({"index": index, "source": str(result.path), "detections": _detections(result), "speed": result.speed})
            progress = min(95, 10 + (85 * (index + 1) / max(1, total_sources)))
            _emit(progress_path, "running", progress, f"Processed {index + 1} item(s)")
        diagnostic = _raw_onnx_diagnostic(manifest["runtime"], getattr(model, "predictor", None))
        for item in normalized[source_start:]:
            item.update(diagnostic)
    media = sorted(str(path.resolve()) for path in (output_directory / "annotated").rglob("*") if path.is_file())
    if manifest["mode"] == "video":
        media = ensure_browser_compatible_video(media)
    else:
        for item in normalized:
            item["media_path"] = media_for_source(item["source"], media)
    payload = {"run_id": manifest["run_id"], "runtime": manifest["runtime"], "mode": manifest["mode"], "items": normalized, "media": media}
    result_path = manifest_path.parent / "result.json"
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _emit(progress_path, "completed", 100, f"Completed {len(normalized)} item(s)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--process-token")
    manifest = parser.parse_args().manifest
    try:
        return run(manifest)
    except Exception as exc:
        _emit(manifest.parent / "progress.jsonl", "failed", 100, f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
