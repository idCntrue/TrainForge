import json
import sys
from pathlib import Path

import numpy as np
import pytest

from yolo_factory.inference import runner as runner_module
from yolo_factory.inference.runner import (
    ONNX_RAW_PREVIEW_LIMIT,
    _detections,
    _capture_onnx_output,
    _raw_onnx_diagnostic,
    _onnx_tensor_summary,
    ensure_browser_compatible_video,
    media_for_source,
    prediction_inputs,
    prediction_source,
)


class FakeTensor:
    def __init__(self, value) -> None:
        self.value = np.asarray(value)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def test_onnx_tensor_summary_is_bounded_and_reports_finite_range() -> None:
    summary = _onnx_tensor_summary(
        "output0",
        np.asarray([[1.0, np.nan, np.inf], [-2.5, 7.0, 8.0]], dtype=np.float32),
    )

    assert summary == {
        "name": "output0",
        "shape": [2, 3],
        "dtype": "float32",
        "elements": 6,
        "min": -2.5,
        "max": 8.0,
        "preview": [1.0, None, None, -2.5, 7.0, 8.0],
    }


def test_onnx_tensor_summary_limits_preview_values() -> None:
    summary = _onnx_tensor_summary("output1", np.arange(ONNX_RAW_PREVIEW_LIMIT + 1, dtype=np.float32))

    assert len(summary["preview"]) == ONNX_RAW_PREVIEW_LIMIT
    assert summary["preview"][-1] == float(ONNX_RAW_PREVIEW_LIMIT - 1)


def test_capture_onnx_output_records_model_io_and_bounded_outputs() -> None:
    class Session:
        def get_inputs(self):
            return [type("Node", (), {"name": "images"})()]

        def get_outputs(self):
            return [type("Node", (), {"name": "output0"})()]

        def run(self, output_names, feed):
            assert output_names is None
            assert list(feed) == ["images"]
            return [np.asarray([[0.1, 0.9]], dtype=np.float32)]

    predictor = type("Predictor", (), {
        "model": type("Backend", (), {"session": Session()})(),
        "im": FakeTensor(np.zeros((1, 3, 640, 640), dtype=np.float32)),
    })()

    snapshot = _capture_onnx_output(predictor)

    assert snapshot["input"] == {"name": "images", "shape": [1, 3, 640, 640], "dtype": "float32"}
    assert snapshot["outputs"][0] == {
        "name": "output0", "shape": [1, 2], "dtype": "float32", "elements": 2,
        "min": pytest.approx(0.1), "max": pytest.approx(0.9), "preview": pytest.approx([0.1, 0.9]),
    }
    assert snapshot["preview_limit"] == ONNX_RAW_PREVIEW_LIMIT


def test_capture_onnx_output_raises_clear_error_when_session_is_unavailable() -> None:
    predictor = type("Predictor", (), {"model": object(), "im": FakeTensor([1])})()

    try:
        _capture_onnx_output(predictor)
    except RuntimeError as error:
        assert str(error) == "ONNX Runtime session is unavailable"
    else:
        raise AssertionError("Expected unavailable ONNX session to raise")


def test_capture_onnx_output_supports_current_ultralytics_backend_wrapper() -> None:
    class Session:
        def get_inputs(self):
            return [type("Node", (), {"name": "images"})()]

        def get_outputs(self):
            return [type("Node", (), {"name": "output0"})()]

        def run(self, output_names, feed):
            return [np.asarray([1.0], dtype=np.float32)]

    predictor = type("Predictor", (), {
        "model": type("AutoBackend", (), {"backend": type("ONNXBackend", (), {"session": Session()})()})(),
        "im": FakeTensor(np.zeros((1, 3, 32, 32), dtype=np.float32)),
    })()

    assert _capture_onnx_output(predictor)["outputs"][0]["preview"] == [1.0]


def test_capture_onnx_output_rebuilds_preprocessed_input_when_predictor_does_not_retain_it() -> None:
    class Session:
        def get_inputs(self):
            return [type("Node", (), {"name": "images"})()]

        def get_outputs(self):
            return [type("Node", (), {"name": "output0"})()]

        def run(self, output_names, feed):
            assert feed["images"].shape == (1, 3, 32, 32)
            return [np.asarray([1.0], dtype=np.float32)]

    predictor = type("Predictor", (), {
        "model": type("AutoBackend", (), {"backend": type("ONNXBackend", (), {"session": Session()})()})(),
        "im": None,
        "batch": (['input.jpg'], [np.zeros((32, 32, 3), dtype=np.uint8)], ['image 1/1']),
        "preprocess": lambda self, images: FakeTensor(np.zeros((1, 3, 32, 32), dtype=np.float32)),
    })()

    assert _capture_onnx_output(predictor)["input"]["shape"] == [1, 3, 32, 32]


def test_raw_onnx_diagnostic_preserves_success_when_capture_fails() -> None:
    diagnostic = _raw_onnx_diagnostic("onnx", type("Predictor", (), {"model": object(), "im": FakeTensor([1])})())

    assert diagnostic == {"raw_onnx_output_error": "ONNX Runtime session is unavailable"}


def test_raw_onnx_diagnostic_explains_pt_runtime_has_no_onnx_output() -> None:
    assert _raw_onnx_diagnostic("pt", None) == {
        "raw_onnx_output_error": "原始 ONNX 输出仅适用于 ONNX Runtime 推理",
    }


def test_detections_include_normalized_segmentation_polygon() -> None:
    result = type("Result", (), {
        "boxes": type("Boxes", (), {
            "xyxy": FakeTensor([[10, 20, 30, 40]]),
            "conf": FakeTensor([0.85]),
            "cls": FakeTensor([1]),
        })(),
        "masks": type("Masks", (), {
            "xyn": [np.asarray([[0.1, 0.2], [0.3, 0.2], [0.3, 0.4]])],
        })(),
        "names": {1: "defect"},
    })()

    assert _detections(result) == [{
        "class_id": 1,
        "class_name": "defect",
        "confidence": 0.85,
        "box": [10.0, 20.0, 30.0, 40.0],
        "polygon": [0.1, 0.2, 0.3, 0.2, 0.3, 0.4],
    }]


def test_detection_model_omits_polygon() -> None:
    result = type("Result", (), {
        "boxes": type("Boxes", (), {
            "xyxy": FakeTensor([[1, 2, 3, 4]]),
            "conf": FakeTensor([0.5]),
            "cls": FakeTensor([0]),
        })(),
        "masks": None,
        "names": {0: "object"},
    })()

    assert "polygon" not in _detections(result)[0]


def test_video_and_image_use_scalar_source_while_batch_keeps_list() -> None:
    assert prediction_source({"mode": "video", "sources": ["input.mp4"]}) == "input.mp4"
    assert prediction_source({"mode": "image", "sources": ["input.jpg"]}) == "input.jpg"
    assert prediction_source({"mode": "batch", "sources": ["a.jpg", "b.jpg"]}) == ["a.jpg", "b.jpg"]


def test_onnx_batch_is_split_into_single_image_prediction_inputs() -> None:
    manifest = {"mode": "batch", "runtime": "onnx", "sources": ["a.jpg", "b.jpg"]}

    assert prediction_inputs(manifest) == ["a.jpg", "b.jpg"]


def test_pt_batch_remains_one_batched_prediction_input() -> None:
    manifest = {"mode": "batch", "runtime": "pt", "sources": ["a.jpg", "b.jpg"]}

    assert prediction_inputs(manifest) == [["a.jpg", "b.jpg"]]


def test_batch_media_is_matched_by_source_stem_not_filesystem_order() -> None:
    media = ["outputs/b.jpg", "outputs/a.jpg"]
    assert media_for_source("inputs/a.jpg", media) == "outputs/a.jpg"
    assert media_for_source("inputs/b.jpg", media) == "outputs/b.jpg"


def test_video_output_is_transcoded_to_browser_compatible_mp4(tmp_path: Path) -> None:
    avi = tmp_path / "annotated.avi"
    avi.write_bytes(b"avi")
    commands = []

    def transcode(command, **kwargs):
        commands.append((command, kwargs))
        Path(command[-1]).write_bytes(b"mp4")

    media = ensure_browser_compatible_video(
        [str(avi)],
        ffmpeg_executable="ffmpeg-test",
        run_command=transcode,
    )

    assert media == [str(tmp_path / "annotated.mp4")]
    assert commands[0][0] == [
        "ffmpeg-test", "-y", "-i", str(avi), "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(tmp_path / "annotated.mp4"),
    ]
    assert commands[0][1] == {"check": True, "capture_output": True, "text": True}
    assert not avi.exists()


def _write_manifest(directory: Path, runtime: str) -> Path:
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({
        "run_id": f"inference-{runtime}",
        "task_type": "segment",
        "artifact_path": str(directory / "source.onnx"),
        "runtime": runtime,
        "mode": "image",
        "sources": [str(directory / "input.jpg")],
        "confidence": 0.25,
        "device": "cpu",
    }), encoding="utf-8")
    return manifest


def test_onnx_manifest_runs_without_importing_ultralytics(tmp_path: Path, monkeypatch) -> None:
    captured = []

    def fake_run_onnx(manifest, progress_path, output_directory):
        captured.append((manifest, progress_path, output_directory))
        return 0

    monkeypatch.setattr(runner_module, "_run_onnx", fake_run_onnx)
    # Any attempt to import ultralytics inside run() would now fail.
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    manifest_path = _write_manifest(tmp_path, "onnx")

    assert runner_module.run(manifest_path) == 0

    assert (tmp_path / "outputs").is_dir()
    assert captured[0][0]["run_id"] == "inference-onnx"
    assert captured[0][1] == tmp_path / "progress.jsonl"
    assert captured[0][2] == tmp_path / "outputs"


@pytest.mark.parametrize("runtime", ["pt", "onnx"])
def test_mixed_sources_continue_after_failure_and_preserve_order(tmp_path: Path, monkeypatch, runtime: str) -> None:
    manifest = {"run_id": "mixed-1", "runtime": runtime, "mode": "mixed", "sources": ["a.jpg", "broken.mp4", "b.mp4"]}
    original_run = runner_module.run
    original_read = Path.read_text

    def guarded_read(path, *args, **kwargs):
        if path.name == 'result.json':
            raise AssertionError('mixed runner must not load a complete child result')
        return original_read(path, *args, **kwargs)

    def fake_run(path):
        child = json.loads(path.read_text(encoding="utf-8"))
        source = child["sources"][0]
        if source == "broken.mp4":
            raise RuntimeError("video cannot open")
        count = 2 if child["mode"] == "video" else 1
        artifact = str(path.parent / ("result.mp4" if count == 2 else "result.jpg"))
        result = {"items": [{"index": i, "source": source, "detections": [{}], "speed": {}} for i in range(count)], "media": [artifact]}
        (path.parent / "result.json").write_text(json.dumps(result), encoding="utf-8")
        runner_module._emit(path.parent / "progress.jsonl", "running", 50, "Frame 1/2")
        return 0

    monkeypatch.setattr(runner_module, "run", fake_run)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(Path, 'read_text', guarded_read)
    assert original_run(path) == 0
    result = json.loads(original_read(tmp_path / "result.json", encoding="utf-8"))
    assert [source["status"] for source in result["sources"]] == ["completed", "failed", "completed"]
    assert "cannot open" in result["sources"][1]["error"]
    assert result["sources"][2]["item_indexes"] == [1, 2]
    assert result["sources"][2]["frame_count"] == 2
    assert [item["source"] for item in result["items"]] == ["a.jpg", "b.mp4", "b.mp4"]
    assert len(result["media"]) == 2
    events = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any("处理第 3/3 个素材" in event["message"] for event in events)


def test_mixed_all_failed_keeps_error_summary(tmp_path: Path, monkeypatch) -> None:
    manifest = {"run_id": "mixed-2", "runtime": "onnx", "mode": "mixed", "sources": ["bad.mp4"]}
    monkeypatch.setattr(runner_module, "run", lambda path: (_ for _ in ()).throw(RuntimeError("bad video")))
    assert runner_module._run_mixed(manifest, tmp_path / "progress.jsonl") == 1
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result["sources"][0]["status"] == "failed"
    assert "bad video" in result["sources"][0]["error"]
    assert json.loads((tmp_path / "progress.jsonl").read_text(encoding="utf-8").splitlines()[-1])["status"] == "failed"


def test_mixed_pt_executes_real_single_source_dispatch(tmp_path: Path, monkeypatch) -> None:
    class FakeModel:
        def __init__(self, *args, **kwargs):
            self.predictor = None

        def predict(self, *, source, project, name, **kwargs):
            directory = Path(project) / name
            directory.mkdir(parents=True, exist_ok=True)
            (directory / (Path(source).stem + (".mp4" if source.endswith(".mp4") else ".jpg"))).write_bytes(b"media")
            result = type("Result", (), {"path": source, "boxes": None, "speed": {"inference": 1}})()
            return [result, result] if source.endswith(".mp4") else [result]

    monkeypatch.setitem(sys.modules, "ultralytics", type("Module", (), {"YOLO": FakeModel}))
    manifest = {"run_id": "mixed", "runtime": "pt", "mode": "mixed", "sources": ["a.jpg", "b.mp4"], "artifact_path": "model.pt", "task_type": "detect", "confidence": 0.25, "device": "cpu"}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert runner_module.run(path) == 0
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert [item["kind"] for item in result["sources"]] == ["image", "video"]
    assert result["sources"][1]["frame_count"] == 2
    assert all(Path(path).is_file() for path in result["media"])


def test_onnx_video_timeout_still_fails_single_video(tmp_path: Path, monkeypatch) -> None:
    import types
    import yolo_factory.inference.onnx_engine as onnx_engine

    class Capture:
        def __init__(self, source): self.reads = 0
        def isOpened(self): return True
        def get(self, key): return {1: 10000, 2: 25, 3: 32, 4: 32}[key]
        def read(self):
            self.reads += 1
            return (True, np.zeros((32, 32, 3), dtype=np.uint8)) if self.reads == 1 else (False, None)
        def release(self): pass

    class Writer:
        def __init__(self, *args): pass
        def isOpened(self): return True
        def write(self, frame): pass
        def release(self): pass

    class Engine:
        def __init__(self, *args, **kwargs):
            self.input = types.SimpleNamespace(name="images")
            self.height = self.width = 32
            self.session = types.SimpleNamespace(get_outputs=lambda: [])
        def detect(self, frame, with_timing):
            return [], {"inference": 1000, "preprocess": 0, "postprocess": 0}, []
        def annotate(self, frame, detections): return frame

    fake_cv2 = types.SimpleNamespace(VideoCapture=Capture, VideoWriter=Writer, VideoWriter_fourcc=lambda *args: 0,
                                     CAP_PROP_FRAME_COUNT=1, CAP_PROP_FPS=2, CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setattr(onnx_engine, "OnnxDetector", Engine)
    manifest = {"run_id": "video", "runtime": "onnx", "mode": "video", "sources": ["slow.mp4"], "artifact_path": "model.onnx", "confidence": 0.25}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="CPU inference would need"):
        runner_module.run(path)


def test_onnx_video_streams_valid_result(tmp_path: Path, monkeypatch) -> None:
    import types
    import yolo_factory.inference.onnx_engine as onnx_engine
    from yolo_factory.evaluation.false_alarm import iter_result_items
    class Capture:
        def __init__(self, source): self.reads = 0
        def isOpened(self): return True
        def get(self, key): return {1: 2, 2: 25, 3: 32, 4: 32}[key]
        def read(self):
            self.reads += 1
            return (True, np.zeros((32, 32, 3), dtype=np.uint8)) if self.reads <= 2 else (False, None)
        def release(self): pass
    class Writer:
        def __init__(self, *args): pass
        def isOpened(self): return True
        def write(self, frame): pass
        def release(self): pass
    class Engine:
        def __init__(self, *args, **kwargs): pass
        def detect(self, frame, with_timing): return [], {'inference': 1, 'preprocess': 0, 'postprocess': 0}, []
        def annotate(self, frame, detections): return frame
    fake_cv2 = types.SimpleNamespace(VideoCapture=Capture, VideoWriter=Writer, VideoWriter_fourcc=lambda *args: 0,
        CAP_PROP_FRAME_COUNT=1, CAP_PROP_FPS=2, CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4)
    monkeypatch.setitem(sys.modules, 'cv2', fake_cv2)
    monkeypatch.setattr(onnx_engine, 'OnnxDetector', Engine)
    monkeypatch.setattr(runner_module, 'ensure_browser_compatible_video', lambda media: media)
    monkeypatch.setattr(runner_module, '_onnx_raw_diagnostic', lambda engine, outputs: {'outputs': []})
    manifest = {'run_id': 'video', 'runtime': 'onnx', 'mode': 'video', 'sources': ['video.mp4'], 'artifact_path': 'model.onnx', 'confidence': .25}
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest), encoding='utf-8')
    assert runner_module.run(path) == 0
    result = tmp_path / 'result.json'
    frames = list(iter_result_items(result, chunk_size=16))
    assert [item['index'] for item in frames] == [0, 1]
    assert frames[0]['raw_onnx_output'] == {'outputs': []}
    assert json.loads(result.read_text(encoding='utf-8'))['mode'] == 'video'


def test_mixed_onnx_dispatch_continues_after_video_timeout(tmp_path: Path, monkeypatch) -> None:
    calls = []
    def fake_onnx(manifest, progress_path, output_directory):
        calls.append(manifest["mode"])
        if manifest["mode"] == "video":
            raise RuntimeError("CPU inference would need too long")
        artifact = output_directory / "image.jpg"
        artifact.write_bytes(b"image")
        (progress_path.parent / "result.json").write_text(json.dumps({"items": [{"source": manifest["sources"][0], "detections": []}], "media": [str(artifact)]}), encoding="utf-8")
        return 0

    monkeypatch.setattr(runner_module, "_run_onnx", fake_onnx)
    manifest = {"run_id": "mixed", "runtime": "onnx", "mode": "mixed", "sources": ["slow.mp4", "image.jpg"]}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert runner_module.run(path) == 0
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert calls == ["video", "image"]
    assert [source["status"] for source in result["sources"]] == ["failed", "completed"]
    assert "CPU inference" in result["sources"][0]["error"]
