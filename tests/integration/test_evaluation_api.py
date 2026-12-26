import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from tests.integration.test_inference_api import PassingInference, _published_model
from tests.integration.test_model_api import PassingGates, _storage
from yolo_factory.api.app import create_app
from yolo_factory.evaluation.repository import EvaluationRunRepository
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import FrameAsset, FrameBatch, VideoAsset, VideoCollection

THRESHOLD_RESULT = {
    "schema_version": 1,
    "kind": "threshold",
    "split": "val",
    "sample_count": 1,
    "curve": [
        {"threshold": 0.25, "precision": 0.5, "recall": 1.0, "f1": 0.667},
        {"threshold": 0.42, "precision": 1.0, "recall": 1.0, "f1": 1.0},
    ],
    "best": {"threshold": 0.42, "precision": 1.0, "recall": 1.0, "f1": 1.0},
    "per_class": [{"class_id": 0, "class_name": "light", "support": 1,
                   "best": {"threshold": 0.42, "precision": 1.0, "recall": 1.0, "f1": 1.0}}],
}


class FakeEvaluation:
    """Completes synchronously and writes the runner's result layout."""

    def __init__(self, storage: Path, *, alarm_images: bool = False, error_frames: list[str] | None = None) -> None:
        self.storage = storage
        self.alarm_images = alarm_images
        # ``None`` mimics a result produced before the error gallery existed.
        self.error_frames = error_frames
        self.started: dict[str, dict] = {}
        self.repository = EvaluationRunRepository(create_registry(storage / "registry" / "factory.db"))

    def start(self, run_id: str, manifest: dict):
        self.started[run_id] = manifest
        directory = self.storage / "evaluations" / run_id
        directory.mkdir(parents=True)
        if manifest["kind"] == "threshold":
            result = dict(THRESHOLD_RESULT)
            if self.error_frames is not None:
                images = [
                    {
                        "image_name": f"{frame}.jpg",
                        "image_relpath": f"val/images/{frame}.jpg",
                        "frame_id": frame,
                        "width": 640,
                        "height": 480,
                        "true_positive": 0,
                        "false_positive": index,
                        "false_negative": 1,
                        "wrong_class": 0,
                        "false_positives": [],
                        "false_negatives": [{"class_id": 0, "class_name": "light", "box": [1.0, 2.0, 30.0, 40.0]}],
                    }
                    for index, frame in enumerate(self.error_frames)
                ]
                (directory / "threshold-errors.json").write_text(
                    json.dumps({
                        "schema_version": 1,
                        "evaluation_id": run_id,
                        "task_id": manifest.get("task_id"),
                        "threshold": 0.42,
                        "iou": 0.5,
                        "class_names": ["light"],
                        "counts": {"error_images": len(images), "false_positive": sum(i["false_positive"] for i in images),
                                   "false_negative": len(images), "wrong_class": 0},
                        "images": images,
                        "truncated": False,
                    }),
                    encoding="utf-8",
                )
        else:
            frames = []
            if self.alarm_images:
                buffer = io.BytesIO()
                Image.new("RGB", (8, 8), (0, 0, 0)).save(buffer, format="JPEG")
                self.jpeg = buffer.getvalue()
                for index in (3, 7):
                    image = directory / "frames" / f"{index:08d}.jpg"
                    image.parent.mkdir(parents=True, exist_ok=True)
                    image.write_bytes(self.jpeg)
                    frames.append({"frame_index": index, "timestamp_ms": index * 100,
                                   "class_id": 0, "class_name": "light",
                                   "confidence": 0.9, "image_path": str(image)})
            result = {
                "schema_version": 1,
                "kind": "false_alarm",
                "video": {"fps": 10.0, "frame_count": 100, "duration_seconds": 10.0},
                "totals": {"alarms": 2, "alarms_per_hour": 720.0, "frames_with_detections": 20},
                "per_class": [{"class_id": 0, "class_name": "light", "alarms": 2,
                               "frames_detected": 20, "detections": 20}],
                "alarm_frames": frames,
            }
        result_path = directory / "result.json"
        result_path.write_text(
            json.dumps({"evaluation_id": run_id, "kind": manifest["kind"], "result": result}),
            encoding="utf-8",
        )
        return self.repository.update(
            run_id, "completed", progress=100, message="done",
            output_directory=str(directory), result_path=str(result_path),
        )

    def refresh(self, run_id: str):
        return self.repository.get_required(run_id)

    def cancel(self, run_id: str):
        return self.repository.update(run_id, "cancelled", progress=0, message="cancelled")


def _app(storage: Path, executor):
    return create_app(
        storage_root=storage,
        training_engine="simulation",
        model_gate_executor=PassingGates(),
        inference_executor=PassingInference(),
        evaluation_executor=executor,
    )


def _threshold_split(storage: Path) -> Path:
    split = storage / "dataset-releases" / "lights" / "dataset-v1.0.0" / "val"
    (split / "images").mkdir(parents=True)
    (split / "images" / "sample.jpg").write_bytes(b"image")
    (split / "labels").mkdir()
    (split / "labels" / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return split


def test_threshold_evaluation_feeds_the_inference_form(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    split = _threshold_split(storage)
    source = storage / "imports" / "inputs" / "sample.jpg"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    executor = FakeEvaluation(storage)
    with TestClient(_app(storage, executor)) as client:
        model_id = _published_model(client)

        before = client.get(f"/api/model-versions/{model_id}/threshold-recommendation").json()
        assert before["available"] is False

        created = client.post("/api/evaluations", json={"kind": "threshold", "model_version_id": model_id})
        assert created.status_code == 201, created.text
        run = created.json()
        assert run["status"] == "completed"
        assert run["result"]["best"]["threshold"] == 0.42
        manifest = executor.started[run["id"]]
        assert Path(manifest["split_dir"]) == split / "images"
        assert Path(manifest["labels_dir"]) == split / "labels"
        assert manifest["model_classes"] == ["light"]

        listed = client.get("/api/evaluations", params={"kind": "threshold"}).json()
        assert [item["id"] for item in listed] == [run["id"]]
        assert client.get("/api/evaluations", params={"include_results": "false"}).json()[0]["result"] is None

        recommendation = client.get(f"/api/model-versions/{model_id}/threshold-recommendation").json()
        assert recommendation["available"] is True
        assert recommendation["best"]["threshold"] == 0.42
        assert recommendation["per_class"][0]["class_name"] == "light"
        # The model card compares the recommendation against the same split's
        # curve at the product default, not against a hard-coded number.
        assert recommendation["default_confidence"] == 0.25
        assert recommendation["baseline"]["threshold"] == 0.25
        assert recommendation["baseline"]["f1"] == 0.667

        # Confidence omitted -> the server takes the recommended value and
        # records it on the run so the result stays reproducible.
        inference = client.post("/api/inference-runs", json={
            "model_version_id": model_id, "mode": "image", "runtime": "onnx", "sources": [str(source)],
        })
        assert inference.status_code == 201, inference.text
        assert inference.json()["confidence"] == 0.42

        refreshed = client.post(f"/api/evaluations/{run['id']}/refresh")
        assert refreshed.json()["status"] == "completed"
        cancelled = client.post(f"/api/evaluations/{run['id']}/cancel")
        assert cancelled.json()["status"] == "cancelled"


def _registered_frames(storage: Path, frame_ids: list[str]) -> None:
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(VideoCollection(id="collection", task_id="lights"))
    with session_scope(registry) as session:
        session.add(VideoAsset(id="video", collection_id="collection", original_name="clip.mp4",
                               stored_path="raw/clip.mp4", sha256="a" * 64, size_bytes=1))
        session.add(FrameBatch(id="batch", collection_id="collection", manifest_path="frames/manifest.yaml"))
    for index, frame_id in enumerate(frame_ids):
        with session_scope(registry) as session:
            session.add(FrameAsset(id=frame_id, batch_id="batch", video_id="video",
                                   stored_path=f"frames/{frame_id}.jpg", sha256=f"{index:064d}",
                                   timestamp_ms=index, frame_index=index, status="selected"))


def test_error_gallery_lists_per_image_errors_and_frame_availability(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    _threshold_split(storage)
    _registered_frames(storage, ["frame-alive"])
    executor = FakeEvaluation(storage, error_frames=["frame-alive", "frame-gone"])
    with TestClient(_app(storage, executor)) as client:
        model_id = _published_model(client)
        run = client.post("/api/evaluations", json={"kind": "threshold", "model_version_id": model_id}).json()

        response = client.get(f"/api/evaluations/{run['id']}/errors")
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["threshold"] == 0.42
        assert payload["iou"] == 0.5
        assert payload["counts"]["error_images"] == 2
        by_frame = {image["frame_id"]: image for image in payload["images"]}
        # A release can outlive its frames; the endpoint keeps the 去标注 action
        # honest by saying which frames can still be opened.
        assert by_frame["frame-alive"]["frame_available"] is True
        assert by_frame["frame-gone"]["frame_available"] is False
        assert by_frame["frame-gone"]["image_relpath"] == "val/images/frame-gone.jpg"

        assert client.get("/api/evaluations/missing-run/errors").status_code == 404


def test_error_gallery_asks_for_a_rerun_when_the_result_predates_it(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    _threshold_split(storage)
    executor = FakeEvaluation(storage)
    with TestClient(_app(storage, executor)) as client:
        model_id = _published_model(client)
        run = client.post("/api/evaluations", json={"kind": "threshold", "model_version_id": model_id}).json()
        response = client.get(f"/api/evaluations/{run['id']}/errors")
        assert response.status_code == 409
        assert "重新运行" in response.json()["detail"]


def test_threshold_evaluation_requires_onnx_and_a_labelled_split(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    executor = FakeEvaluation(storage)
    with TestClient(_app(storage, executor)) as client:
        # No gates have run, so the model has no ONNX artifact yet.
        candidate = client.post(
            "/api/model-versions",
            json={"training_run_id": "training-001", "name": "lights", "version": "0.9.0"},
        ).json()
        response = client.post("/api/evaluations", json={"kind": "threshold", "model_version_id": candidate["id"]})
        assert response.status_code == 409
        assert "ONNX" in response.json()["detail"]

        model_id = _published_model(client)
        missing_split = client.post("/api/evaluations", json={"kind": "threshold", "model_version_id": model_id})
        assert missing_split.status_code == 409
        assert "val" in missing_split.json()["detail"]
        assert client.get("/api/evaluations").json() == []


def test_threshold_is_refused_when_no_recommendation_exists(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    source = storage / "imports" / "inputs" / "sample.jpg"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    with TestClient(_app(storage, FakeEvaluation(storage))) as client:
        model_id = _published_model(client)
        response = client.post("/api/inference-runs", json={
            "model_version_id": model_id, "mode": "image", "runtime": "onnx", "sources": [str(source)],
        })
        assert response.status_code == 422
        assert "阈值推荐" in response.json()["detail"]


def test_false_alarm_run_and_negative_samples_land_in_annotation(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    video = storage / "imports" / "inputs" / "clip.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"video")
    executor = FakeEvaluation(storage, alarm_images=True)
    with TestClient(_app(storage, executor)) as client:
        model_id = _published_model(client)
        inference_id = client.post("/api/inference-runs", json={
            "model_version_id": model_id, "mode": "video", "runtime": "onnx",
            "sources": [str(video)], "confidence": 0.25,
        }).json()["id"]

        created = client.post("/api/evaluations", json={
            "kind": "false_alarm", "inference_run_id": inference_id,
            "confidence": 0.5, "consecutive": 3, "cooldown_seconds": 30,
        })
        assert created.status_code == 201, created.text
        run = created.json()
        assert run["status"] == "completed"
        assert run["result"]["totals"]["alarms_per_hour"] == 720.0
        assert len(run["result"]["alarm_frames"]) == 2
        assert executor.started[run["id"]]["confidence"] == 0.5

        skipped = client.post(f"/api/evaluations/{run['id']}/negative-samples",
                              json={"task_id": "lights", "frame_indices": [999]})
        assert skipped.status_code == 409

        samples = client.post(f"/api/evaluations/{run['id']}/negative-samples",
                              json={"task_id": "lights", "frame_indices": [3]})
        assert samples.status_code == 201, samples.text
        payload = samples.json()
        assert payload["imported_count"] == 1
        assert payload["annotation_synced"] is True
        assert client.get("/api/frame-batches").json()[0]["id"] == payload["batch_id"]

        images = client.get("/api/annotation-images", params={"task_id": "lights"}).json()
        assert [item["frame_id"] for item in images["items"]] == payload["frame_ids"]
        # Negative samples carry no shapes: they teach the model what "no target" looks like.
        assert images["items"][0]["shape_count"] == 0
        stored_files = list((storage / "frame-batches" / "lights" / payload["batch_id"] / "selected").iterdir())
        assert [path.read_bytes() for path in stored_files] == [executor.jpeg]


def test_negative_samples_skip_corrupt_alarm_images(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    video = storage / 'imports' / 'inputs' / 'clip.mp4'
    video.parent.mkdir(parents=True)
    video.write_bytes(b'video')
    executor = FakeEvaluation(storage, alarm_images=True)
    with TestClient(_app(storage, executor)) as client:
        model_id = _published_model(client)
        inference_id = client.post('/api/inference-runs', json={
            'model_version_id': model_id, 'mode': 'video', 'runtime': 'onnx',
            'sources': [str(video)], 'confidence': 0.25,
        }).json()['id']
        run = client.post('/api/evaluations', json={
            'kind': 'false_alarm', 'inference_run_id': inference_id,
            'confidence': 0.5, 'consecutive': 3, 'cooldown_seconds': 30,
        }).json()
        corrupt = Path(run['result']['alarm_frames'][0]['image_path'])
        corrupt.write_bytes(b'corrupt')
        response = client.post(f"/api/evaluations/{run['id']}/negative-samples", json={'task_id': 'lights'})
        assert response.status_code == 201, response.text
        assert response.json()['imported_count'] == 1
        assert response.json()['failures'][0]['filename'] == corrupt.name
        assert '无法解码' in response.json()['failures'][0]['reason']


def test_false_alarm_rejects_non_video_runs(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    source = storage / "imports" / "inputs" / "sample.jpg"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    with TestClient(_app(storage, FakeEvaluation(storage))) as client:
        model_id = _published_model(client)
        inference_id = client.post("/api/inference-runs", json={
            "model_version_id": model_id, "mode": "image", "runtime": "onnx",
            "sources": [str(source)], "confidence": 0.25,
        }).json()["id"]
        response = client.post("/api/evaluations", json={"kind": "false_alarm", "inference_run_id": inference_id})
        assert response.status_code == 422
        assert "视频" in response.json()["detail"]

        missing = client.post("/api/evaluations", json={"kind": "false_alarm", "inference_run_id": "inference-missing"})
        assert missing.status_code == 404


def test_active_evaluation_blocks_new_runs_deletes_and_model_cascade(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    executor = FakeEvaluation(storage)
    with TestClient(_app(storage, executor)) as client:
        model_id = _published_model(client)
        repository = EvaluationRunRepository(create_registry(storage / "registry" / "factory.db"))
        repository.create(run_id="evaluation-active", kind="threshold", config={}, model_version_id=model_id)
        repository.update("evaluation-active", "running", progress=10, message="Running")

        busy = client.post("/api/evaluations", json={"kind": "threshold", "model_version_id": model_id})
        assert busy.status_code == 409
        assert "active" in busy.json()["detail"]

        assert client.delete("/api/evaluations/evaluation-active").status_code == 409
        blocked = client.delete(f"/api/model-versions/{model_id}", params={"cascade": True})
        assert blocked.status_code == 409
        assert "evaluation" in blocked.json()["detail"]

        repository.update("evaluation-active", "cancelled", progress=0, message="Cancelled")
        assert client.delete("/api/evaluations/evaluation-active").status_code == 204
        assert client.get("/api/evaluations/evaluation-active").status_code == 404
        assert client.delete(f"/api/model-versions/{model_id}", params={"cascade": True}).status_code == 204
