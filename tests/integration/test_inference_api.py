import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.integration.test_model_api import PassingGates, _storage
from yolo_factory.api.app import _cuda_available, create_app
from yolo_factory.registry.database import create_registry
from yolo_factory.common.process_identity import ProcessOwnershipError


@pytest.fixture(autouse=True)
def _assume_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """这些用例假设有可用 GPU；无 GPU 的机器上 PT 请求会被 _pt_inference_device 拒绝。"""
    monkeypatch.setenv("YOLO_FACTORY_INFERENCE_DEVICE", "cuda:0")


class PassingInference:
    def run(self, run_id: str, payload: dict):
        imports = next(parent for parent in Path(payload["sources"][0]).parents if parent.name == "imports")
        directory = imports.parent / "inference-runs" / run_id
        directory.mkdir(parents=True)
        media = directory / "annotated.jpg"
        media.write_bytes(b"image")
        result_path = directory / "result.json"
        result = {
            "run_id": run_id,
            "runtime": payload["runtime"],
            "mode": payload["mode"],
            "items": [{"source": payload["sources"][0], "detections": [], "speed": {"inference": 1.5}}],
            "media": [str(media)],
        }
        result_path.write_text(json.dumps(result), encoding="utf-8")
        return result, directory, result_path


class AsyncInference:
    def __init__(self, storage: Path) -> None:
        self.runs = {}
        from yolo_factory.inference.repository import InferenceRunRepository
        self.repository = InferenceRunRepository(create_registry(storage / "registry" / "factory.db"))

    def start(self, run_id: str, payload: dict):
        self.runs[run_id] = payload
        return self.repository.update(run_id, "running", progress=2, message="Started")

    def refresh(self, run_id: str):
        return self.repository.update(run_id, "completed", progress=100, message="Completed")

    def cancel(self, run_id: str):
        return self.repository.update(run_id, "cancelled", progress=2, message="Cancelled")


class RefusingInferenceCancellation(AsyncInference):
    def cancel(self, run_id: str):
        raise ProcessOwnershipError(f"Refusing to terminate persisted PID for {run_id}")


def _published_model(client: TestClient) -> str:
    created = client.post("/api/model-versions", json={"training_run_id": "training-001", "name": "lights", "version": "1.0.0"})
    model_id = created.json()["id"]
    assert client.post(f"/api/model-versions/{model_id}/gates").status_code == 200
    assert client.post(f"/api/model-versions/{model_id}/publish").status_code == 200
    return model_id


def test_runs_inference_with_published_model_and_serves_artifact(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    source = storage / "imports" / "inputs" / "sample.jpg"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    with TestClient(create_app(storage_root=storage, training_engine="simulation", model_gate_executor=PassingGates(), inference_executor=PassingInference())) as client:
        model_id = _published_model(client)
        response = client.post("/api/inference-runs", json={"model_version_id": model_id, "mode": "image", "runtime": "pt", "sources": [str(source)], "confidence": 0.25})

        assert response.status_code == 201
        payload = response.json()
        assert payload["status"] == "completed"
        assert payload["result"]["runtime"] == "pt"
        assert client.get("/api/inference-runs").json()[0]["id"] == payload["id"]
        artifact = client.get("/api/artifacts", params={"path": payload["result"]["media"][0]})
        assert artifact.status_code == 200
        assert artifact.content == b"image"
        from sqlalchemy import select
        from yolo_factory.auth.models import AuditEvent
        from yolo_factory.registry.database import session_scope
        from yolo_factory.registry.models import InferenceRunRecord
        with session_scope(client.app.state.registry) as session:
            record = session.get(InferenceRunRecord, payload['id'])
            assert record.created_by == record.updated_by == 'system'
            assert session.scalar(select(AuditEvent).where(AuditEvent.target_id == payload['id'], AuditEvent.action == 'inference.create')) is not None


@pytest.mark.parametrize("names", [["a.jpg", "b.mp4"], ["a.mp4", "b.avi"], ["a.jpg", "b.png"]])
def test_upload_accepts_mixed_sources_in_order(tmp_path: Path, names: list[str]) -> None:
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation", model_gate_executor=PassingGates(), inference_executor=PassingInference())) as client:
        model_id = _published_model(client)
        response = client.post("/api/inference-runs/upload", data={"model_version_id": model_id, "mode": "mixed", "runtime": "pt", "confidence": "0.25"}, files=[("files", (name, b"data", "application/octet-stream")) for name in names])
        assert response.status_code == 201, response.text
        assert response.json()["mode"] == "mixed"
        assert [Path(path).name for path in response.json()["sources"]] == names


@pytest.mark.parametrize("names, message", [
    ([f"image-{i}.jpg" for i in range(201)], "200 images"),
    ([f"video-{i}.mp4" for i in range(11)], "10 videos"),
    (["a.jpg", "bad.exe"], "unsupported"),
])
def test_upload_rejects_invalid_mixed_sources(tmp_path: Path, names: list[str], message: str) -> None:
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        response = client.post("/api/inference-runs/upload", data={"mode": "mixed", "runtime": "onnx", "confidence": "0.25"}, files=[("files", (name, b"data", "application/octet-stream")) for name in names])
    assert response.status_code == 422
    assert message in response.json()["detail"]


def test_mixed_create_checks_direct_sources_and_get_exposes_summary(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation", model_gate_executor=PassingGates(), inference_executor=PassingInference())) as client:
        model_id = _published_model(client)
        imports = storage / "imports" / "inputs"
        imports.mkdir(parents=True)
        image = imports / "a.jpg"
        video = imports / "b.mp4"
        image.write_bytes(b"image")
        video.write_bytes(b"video")
        response = client.post("/api/inference-runs", json={"model_version_id": model_id, "mode": "mixed", "runtime": "pt", "sources": [str(image), str(video)], "confidence": 0.25})
        assert response.status_code == 201, response.text
        run_id = response.json()["id"]
        result_path = Path(response.json()["result_path"])
        result = json.loads(result_path.read_text(encoding="utf-8"))
        result["sources"] = [{"index": 0, "kind": "image", "source": str(image), "status": "completed", "error": None, "item_indexes": [0], "detections_count": 0, "frame_count": None, "media_path": None, "duration_ms": 1}]
        result["sources"].append({"index": 1, "kind": "video", "source": str(video), "status": "failed", "error": "failed", "item_indexes": [], "detections_count": 0, "frame_count": None, "media_path": None, "duration_ms": 1})
        result_path.write_text(json.dumps(result), encoding="utf-8")
        assert client.get(f"/api/inference-runs/{run_id}").json()["result"]["sources"][0]["kind"] == "image"
        summary = client.get(f"/api/inference-runs/{run_id}", params={"include_items": "false"}).json()["result"]
        assert summary["sources"][0]["status"] == "completed" and summary["items"] == []


def test_mixed_create_does_not_impose_video_specific_size_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    storage = _storage(tmp_path)
    video = storage / "imports" / "inputs" / "large.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"video")
    original_stat = Path.stat

    def stat_with_large_video(path, *args, **kwargs):
        result = original_stat(path, *args, **kwargs)
        if path == video:
            values = list(result)
            values[6] = 201 * 1024 * 1024
            return os.stat_result(values)
        return result

    with TestClient(create_app(storage_root=storage, training_engine="simulation", model_gate_executor=PassingGates(), inference_executor=PassingInference())) as client:
        model_id = _published_model(client)
        with monkeypatch.context() as patch:
            patch.setattr(Path, "stat", stat_with_large_video)
            response = client.post("/api/inference-runs", json={"model_version_id": model_id, "mode": "mixed", "runtime": "pt", "sources": [str(video)], "confidence": 0.25})
        assert response.status_code == 201, response.text


def test_mixed_video_upload_has_no_generic_size_cap_but_legacy_video_keeps_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YOLO_FACTORY_MAX_UPLOAD_BYTES", "4")
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation", model_gate_executor=PassingGates(), inference_executor=PassingInference())) as client:
        model_id = _published_model(client)
        data = {"model_version_id": model_id, "mode": "mixed", "runtime": "pt", "confidence": "0.25"}
        mixed = client.post("/api/inference-runs/upload", data=data, files=[("files", ("large.mp4", b"12345", "video/mp4"))])
        assert mixed.status_code == 201, mixed.text
        legacy = client.post("/api/inference-runs/upload", data={**data, "mode": "video"}, files=[("files", ("large.mp4", b"12345", "video/mp4"))])
        assert legacy.status_code == 413


def test_pt_inference_without_gpu_is_rejected_and_creates_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if _cuda_available():
        pytest.skip("这台机器有 GPU，不会触发无 CUDA 的拒绝分支")
    monkeypatch.delenv("YOLO_FACTORY_INFERENCE_DEVICE", raising=False)
    storage = _storage(tmp_path)
    source = storage / "imports" / "inputs" / "sample.jpg"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    with TestClient(create_app(storage_root=storage, training_engine="simulation", model_gate_executor=PassingGates(), inference_executor=PassingInference())) as client:
        model_id = _published_model(client)
        response = client.post("/api/inference-runs", json={"model_version_id": model_id, "mode": "image", "runtime": "pt", "sources": [str(source)], "confidence": 0.25})

        assert response.status_code == 409
        assert "CUDA" in response.json()["detail"]
        assert client.get("/api/inference-runs").json() == []


def test_history_list_can_skip_inlined_results(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    source = storage / "imports" / "inputs" / "sample.jpg"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    with TestClient(create_app(storage_root=storage, training_engine="simulation", model_gate_executor=PassingGates(), inference_executor=PassingInference())) as client:
        model_id = _published_model(client)
        run_id = client.post("/api/inference-runs", json={"model_version_id": model_id, "mode": "image", "runtime": "pt", "sources": [str(source)], "confidence": 0.25}).json()["id"]

        full = client.get("/api/inference-runs").json()
        assert full[0]["result"]["runtime"] == "pt"

        summary = client.get("/api/inference-runs", params={"include_results": "false"}).json()
        assert [item["id"] for item in summary] == [run_id]
        assert summary[0]["result"] is None

        assert client.get(f"/api/inference-runs/{run_id}").json()["result"]["runtime"] == "pt"


def test_rejects_unpublished_model_missing_sources_and_path_traversal(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    with TestClient(create_app(storage_root=storage, training_engine="simulation", model_gate_executor=PassingGates(), inference_executor=PassingInference())) as client:
        created = client.post("/api/model-versions", json={"training_run_id": "training-001", "name": "lights", "version": "1.0.0"})
        model_id = created.json()["id"]
        rejected = client.post("/api/inference-runs", json={"model_version_id": model_id, "mode": "image", "runtime": "pt", "sources": [str(storage / "imports" / "missing.jpg")], "confidence": 0.25})
        assert rejected.status_code == 409
        assert client.get("/api/artifacts", params={"path": str(outside)}).status_code == 403


def test_deletes_completed_inference_and_optionally_its_outputs(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    source = storage / "imports" / "inputs" / "sample.jpg"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    with TestClient(create_app(storage_root=storage, training_engine="simulation", model_gate_executor=PassingGates(), inference_executor=PassingInference())) as client:
        model_id = _published_model(client)
        created = client.post("/api/inference-runs", json={"model_version_id": model_id, "mode": "image", "runtime": "pt", "sources": [str(source)], "confidence": 0.25}).json()
        output_directory = Path(created["output_directory"])

        response = client.delete(f"/api/inference-runs/{created['id']}", params={"delete_artifacts": True})

        assert response.status_code == 204
        assert client.get(f"/api/inference-runs/{created['id']}").status_code == 404
        assert not output_directory.exists()


def test_rejects_deleting_active_inference_run(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    from yolo_factory.inference.repository import InferenceRunRepository

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        model_id = client.post("/api/model-versions", json={"training_run_id": "training-001", "name": "lights", "version": "1.0.0"}).json()["id"]
        repository = InferenceRunRepository(create_registry(storage / "registry" / "factory.db"))
        repository.create(run_id="inference-active", model_version_id=model_id, mode="image", runtime="pt", sources=["input.jpg"], confidence=0.25)
        response = client.delete("/api/inference-runs/inference-active")

    assert response.status_code == 409
    assert "active" in response.json()["detail"].lower()


def _record_for_deletion(client: TestClient, storage: Path, status: str = "failed"):
    from yolo_factory.inference.repository import InferenceRunRepository

    model_id = client.post("/api/model-versions", json={"training_run_id": "training-001", "name": "delete-test", "version": "1.0.0"}).json()["id"]
    repository = InferenceRunRepository(create_registry(storage / "registry" / "factory.db"))
    run_id = "inference-delete-test"
    run_directory = storage / "inference-runs" / run_id
    run_directory.mkdir(parents=True)
    (run_directory / "runner.log").write_text("log", encoding="utf-8")
    upload = storage / "imports" / "inference-uploads" / "upload-123"
    upload.mkdir(parents=True)
    source = upload / "sample.jpg"
    source.write_bytes(b"source")
    repository.create(run_id=run_id, model_version_id=model_id, mode="image", runtime="pt", sources=[str(source)], confidence=0.25)
    repository.update(run_id, status, progress=10, message=status, run_directory=str(run_directory))
    return repository, run_id, run_directory, upload


@pytest.mark.parametrize("status", ["failed", "cancelled", "interrupted", "completed"])
def test_delete_terminal_run_removes_run_and_upload(tmp_path: Path, status: str) -> None:
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        repository, run_id, run_directory, upload = _record_for_deletion(client, storage, status)
        if status == "completed":
            output = run_directory / "outputs"
            output.mkdir()
            (output / "annotated.jpg").write_bytes(b"result")
            repository.update(run_id, status, progress=100, message=status, output_directory=str(output))
        response = client.delete(f"/api/inference-runs/{run_id}", params={"delete_artifacts": True})
        assert response.status_code == 204
        assert not run_directory.exists() and not upload.exists()
        assert client.get(f"/api/inference-runs/{run_id}").status_code == 404


def test_delete_failure_preserves_record_and_retry_handles_missing_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        _, run_id, run_directory, upload = _record_for_deletion(client, storage)
        original = shutil.rmtree

        def fail_upload(path, *args, **kwargs):
            if Path(path) == upload:
                raise OSError("file in use")
            return original(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(shutil, "rmtree", fail_upload)
            response = client.delete(f"/api/inference-runs/{run_id}", params={"delete_artifacts": True})
        assert response.status_code == 500
        assert "upload directory" in response.json()["detail"] and "retry" in response.json()["detail"]
        assert not run_directory.exists() and upload.exists()
        assert client.get(f"/api/inference-runs/{run_id}").status_code == 200
        assert client.delete(f"/api/inference-runs/{run_id}", params={"delete_artifacts": True}).status_code == 204
        assert not upload.exists()
        assert client.get(f"/api/inference-runs/{run_id}").status_code == 404


def test_delete_with_only_nested_output_directory_removes_whole_run(tmp_path: Path) -> None:
    from yolo_factory.registry.database import session_scope
    from yolo_factory.registry.models import InferenceRunRecord

    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        repository, run_id, run_directory, upload = _record_for_deletion(client, storage, "completed")
        output = run_directory / "outputs"
        output.mkdir()
        repository.update(run_id, "completed", progress=100, message="completed", output_directory=str(output))
        with session_scope(create_registry(storage / "registry" / "factory.db")) as session:
            record = session.get(InferenceRunRecord, run_id)
            config = json.loads(record.config_json)
            del config["run_directory"]
            record.config_json = json.dumps(config)
        assert client.delete(f"/api/inference-runs/{run_id}", params={"delete_artifacts": True}).status_code == 204
        assert not run_directory.exists() and not upload.exists()


@pytest.mark.parametrize("field", ["run_directory", "output_directory"])
@pytest.mark.parametrize("location", ["other_run", "outside", "storage_root"])
def test_delete_rejects_unsafe_paths_before_removing_anything(tmp_path: Path, field: str, location: str) -> None:
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        repository, run_id, run_directory, upload = _record_for_deletion(client, storage)
        other = storage / "inference-runs" / "another-run"
        other.mkdir()
        (other / "keep").write_text("keep", encoding="utf-8")
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "keep").write_text("keep", encoding="utf-8")
        unsafe = {"other_run": other, "outside": outside, "storage_root": storage}[location]
        repository.update(run_id, "failed", progress=0, message="failed", **{field: str(unsafe)})
        response = client.delete(f"/api/inference-runs/{run_id}", params={"delete_artifacts": True})
        assert response.status_code == 409
        assert (other / "keep").exists() and (outside / "keep").exists() and run_directory.exists() and upload.exists()
        assert client.get(f"/api/inference-runs/{run_id}").status_code == 200


def test_delete_record_only_keeps_files_and_active_delete_keeps_everything(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        repository, run_id, run_directory, upload = _record_for_deletion(client, storage, "running")
        assert client.delete(f"/api/inference-runs/{run_id}", params={"delete_artifacts": True}).status_code == 409
        assert run_directory.exists() and upload.exists()
        repository.update(run_id, "cancelled", progress=0, message="cancelled")
        assert client.delete(f"/api/inference-runs/{run_id}").status_code == 204
        assert run_directory.exists() and upload.exists()
        assert client.get(f"/api/inference-runs/{run_id}").status_code == 404


def test_archive_views_and_batch_actions_preserve_active_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        repository, run_id, directory, upload = _record_for_deletion(client, storage, 'completed')
        model_id = repository.get_required(run_id)['model_version_id']
        repository.create(run_id='active', model_version_id=model_id, mode='image', runtime='pt', sources=['a.jpg'], confidence=.25)
        repository.create(run_id='other', model_version_id=model_id, mode='image', runtime='pt', sources=['a.jpg'], confidence=.25)
        repository.update('other', 'completed', progress=100, message='completed')
        assert client.post('/api/inference-runs/active/archive').status_code == 409
        result = client.post('/api/inference-runs/batch-action', json={'ids': [run_id, 'active'], 'action': 'archive'}).json()
        assert result['succeeded'] == 1 and result['skipped'] == 1
        assert directory.exists() and upload.exists()
        assert client.get(f'/api/inference-runs/{run_id}').json()['archived_at'] is not None
        assert run_id not in [row['id'] for row in client.get('/api/inference-runs').json()]
        page = client.get('/api/inference-runs/page', params={'archived': 'true', 'status': 'completed'}).json()
        assert page['total'] == 1 and page['items'][0]['id'] == run_id
        assert client.post(f'/api/inference-runs/{run_id}/archive?archived=false').status_code == 200
        assert client.get('/api/inference-runs/page', params={'archived': 'true'}).json()['total'] == 0
        original = shutil.rmtree
        def fail(path, *args, **kwargs):
            if Path(path) == directory: raise OSError('locked')
            return original(path, *args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(shutil, 'rmtree', fail)
            result = client.post('/api/inference-runs/batch-action', json={'ids': [run_id, 'active', 'other'], 'action': 'delete'}).json()
        assert result['failed'] == 1 and result['skipped'] == 1 and result['succeeded'] == 1
        assert client.get(f'/api/inference-runs/{run_id}').status_code == 200
        result = client.post('/api/inference-runs/batch-action', json={'ids': [run_id], 'action': 'delete'}).json()
        assert result['succeeded'] == 1 and not directory.exists() and not upload.exists()
        assert client.post('/api/inference-runs/batch-action', json={'ids': [], 'action': 'archive'}).status_code == 422


def test_async_inference_returns_immediately_and_exposes_refresh_and_cancel(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    source = storage / "imports" / "inputs" / "sample.jpg"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    executor = AsyncInference(storage)
    with TestClient(create_app(storage_root=storage, training_engine="simulation", model_gate_executor=PassingGates(), inference_executor=executor)) as client:
        model_id = _published_model(client)
        started = client.post("/api/inference-runs", json={"model_version_id": model_id, "mode": "image", "runtime": "pt", "sources": [str(source)], "confidence": 0.25})
        run_id = started.json()["id"]
        refreshed = client.post(f"/api/inference-runs/{run_id}/refresh")
        cancelled = client.post(f"/api/inference-runs/{run_id}/cancel")

    assert started.status_code == 201
    assert started.json()["status"] == "running"
    assert refreshed.json()["status"] == "completed"
    assert cancelled.json()["status"] == "cancelled"


def test_cancel_inference_reports_process_identity_conflict(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    executor = RefusingInferenceCancellation(storage)
    with TestClient(create_app(storage_root=storage, training_engine="simulation", inference_executor=executor)) as client:
        response = client.post("/api/inference-runs/inference-reused-pid/cancel")

    assert response.status_code == 409
    assert "Refusing to terminate" in response.json()["detail"]


def test_runs_inference_with_unpublished_candidate_model(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    source = storage / "imports" / "inputs" / "sample.jpg"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    with TestClient(create_app(storage_root=storage, training_engine="simulation", inference_executor=PassingInference())) as client:
        candidate = client.post(
            "/api/model-versions",
            json={"training_run_id": "training-001", "name": "lights", "version": "1.0.0"},
        ).json()
        response = client.post("/api/inference-runs", json={
            "model_version_id": candidate["id"], "mode": "image", "runtime": "pt",
            "sources": [str(source)], "confidence": 0.25,
        })

    assert response.status_code == 201
    assert response.json()["model_version_id"] == candidate["id"]


def test_imports_reuses_and_protects_external_test_model(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    inspected_arguments = []

    def inspector(path, artifact_format, expected_task):
        inspected_arguments.append((path, artifact_format, expected_task))
        return {"task_type": "segment", "class_names": ["tag"]}

    with TestClient(create_app(
        storage_root=storage, training_engine="simulation", inference_executor=PassingInference(),
        imported_model_inspector=inspector,
    )) as client:
        imported_response = client.post(
            "/api/imported-models",
            data={"name": "external segmenter", "task_type": "segment", "class_names": "[]"},
            files={"file": ("best.pt", b"external-model", "application/octet-stream")},
        )
        assert imported_response.status_code == 201
        imported = imported_response.json()
        artifact = Path(imported["artifact"]["path"])
        assert artifact.is_file()
        assert artifact.is_relative_to(storage / "imported-models")
        assert imported["artifact"]["exists"] is True
        assert imported["artifact"]["sha256"]
        assert imported["class_names"] == ["tag"]
        assert inspected_arguments == [(artifact, "pt", "segment")]
        assert client.get("/api/imported-models").json()[0]["id"] == imported["id"]

        inference = client.post(
            "/api/inference-runs/upload",
            data={
                "imported_model_id": imported["id"], "mode": "image",
                "runtime": "pt", "confidence": "0.25",
            },
            files=[("files", ("sample.jpg", b"image", "image/jpeg"))],
        )
        blocked_delete = client.delete(f"/api/imported-models/{imported['id']}")

    assert inference.status_code == 201
    assert inference.json()["imported_model_id"] == imported["id"]
    assert blocked_delete.status_code == 409


def test_rejects_invalid_imported_model_extension(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        response = client.post(
            "/api/imported-models",
            data={"name": "bad", "task_type": "detect", "class_names": "[]"},
            files={"file": ("model.txt", b"bad", "text/plain")},
        )

    assert response.status_code == 422


def test_video_detail_can_skip_per_frame_items(tmp_path: Path) -> None:
    """视频结果可以只返回汇总：60 MB 的逐帧明细不该在每次打开时下载。"""
    storage = _storage(tmp_path)
    source = storage / "imports" / "inputs" / "clip.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"video")
    with TestClient(create_app(storage_root=storage, training_engine="simulation", model_gate_executor=PassingGates(), inference_executor=PassingInference())) as client:
        model_id = _published_model(client)
        run_id = client.post("/api/inference-runs", json={"model_version_id": model_id, "mode": "video", "runtime": "pt", "sources": [str(source)], "confidence": 0.25}).json()["id"]

        full = client.get(f"/api/inference-runs/{run_id}").json()
        assert len(full["result"]["items"]) == 1

        summary = client.get(f"/api/inference-runs/{run_id}", params={"include_items": "false"}).json()
        result = summary["result"]
        assert result["items_truncated"] is True
        assert result["items"] == []
        assert result["item_count"] == 1
        assert result["detection_count"] == 0
        assert result["average_inference_ms"] == pytest.approx(1.5)


def test_mixed_summary_and_source_item_pagination(tmp_path: Path, monkeypatch) -> None:
    storage = _storage(tmp_path)
    inputs = storage / 'imports' / 'inputs'
    inputs.mkdir(parents=True)
    paths = [inputs / 'a.jpg', inputs / 'b.mp4']
    for path in paths:
        path.write_bytes(b'input')
    with TestClient(create_app(storage_root=storage, training_engine='simulation', model_gate_executor=PassingGates(), inference_executor=PassingInference())) as client:
        model_id = _published_model(client)
        created = client.post('/api/inference-runs', json={'model_version_id': model_id, 'mode': 'mixed', 'runtime': 'pt', 'sources': list(map(str, paths)), 'confidence': .25}).json()
        path = Path(created['result_path'])
        items = [{'source': str(paths[0]), 'index': 0, 'detections': []}] + [
            {'source': str(paths[1]), 'index': i + 1, 'detections': [{'confidence': .5}], 'speed': {'inference': 2}} for i in range(7)]
        sources = [dict(index=i, kind='image' if i == 0 else 'video', source=str(source), status='completed', error=None,
                        item_indexes=[0] if i == 0 else list(range(1, 8)), detections_count=0 if i == 0 else 7,
                        frame_count=None if i == 0 else 7, media_path=None, duration_ms=1) for i, source in enumerate(paths)]
        path.write_text(json.dumps({'items': items, 'media': [], 'sources': sources}), encoding='utf-8')
        original_read_text = Path.read_text
        def guard_read_text(target, *args, **kwargs):
            if target == path:
                raise AssertionError('summary must not load the full result file')
            return original_read_text(target, *args, **kwargs)
        monkeypatch.setattr(Path, 'read_text', guard_read_text)
        summary = client.get(f"/api/inference-runs/{created['id']}", params={'include_items': 'false'})
        assert summary.status_code == 200, summary.text
        result = summary.json()['result']
        assert result['items'] == [] and result['item_count'] == 8 and result['detection_count'] == 7
        assert result['sources'][1]['item_indexes'] == [] and result['sources'][1]['item_count'] == 7
        page = client.get(f"/api/inference-runs/{created['id']}/items", params={'source_index': 1, 'offset': 2, 'limit': 2}).json()
        assert page['total'] == 7 and [item['index'] for item in page['items']] == [3, 4]
        assert client.get(f"/api/inference-runs/{created['id']}/items", params={'source_index': 2}).status_code == 404
        assert client.get(f"/api/inference-runs/{created['id']}/items", params={'source_index': 1, 'offset': 50}).json()['items'] == []
        assert client.get(f"/api/inference-runs/{created['id']}/items", params={'source_index': 1, 'limit': 101}).status_code == 422
        sources[1]['item_indexes'] = list(range(50000))
        path.write_text(json.dumps({'items': items, 'media': [], 'sources': sources}), encoding='utf-8')
        legacy = client.get(f"/api/inference-runs/{created['id']}", params={'include_items': 'false'})
        assert legacy.status_code == 200 and legacy.json()['result']['sources'][1]['item_count'] == 7
        assert len(legacy.content) < 10000
        items[0]['padding'] = 'x' * (1024 * 1024)
        path.write_text(json.dumps({'items': items, 'media': [], 'sources': sources}), encoding='utf-8')
        bounded = client.get(f"/api/inference-runs/{created['id']}", params={'include_items': 'true'})
        assert bounded.status_code == 200 and bounded.json()['result']['items_truncated'] is True
        assert len(bounded.content) < 10000
        items[0]['source'] = 'unrelated.jpg'
        path.write_text(json.dumps({'items': items, 'media': [], 'sources': sources}), encoding='utf-8')
        assert client.get(f"/api/inference-runs/{created['id']}", params={'include_items': 'false'}).status_code == 409
        path.write_text('{"items": [broken', encoding='utf-8')
        assert client.get(f"/api/inference-runs/{created['id']}", params={'include_items': 'false'}).status_code == 409


def test_history_page_paginates_filters_and_skips_results(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    inputs = storage / "imports" / "inputs"
    inputs.mkdir(parents=True)
    with TestClient(create_app(storage_root=storage, training_engine="simulation", model_gate_executor=PassingGates(), inference_executor=PassingInference())) as client:
        model_id = _published_model(client)
        created = []
        for index in range(3):
            source = inputs / f"sample-{index}.jpg"
            source.write_bytes(b"source")
            response = client.post("/api/inference-runs", json={"model_version_id": model_id, "mode": "image", "runtime": "pt", "sources": [str(source)], "confidence": 0.25})
            assert response.status_code == 201
            created.append(response.json()["id"])

        first = client.get("/api/inference-runs/page", params={"page": 1, "page_size": 2})
        assert first.status_code == 200
        payload = first.json()
        assert payload["total"] == 3
        assert payload["page"] == 1 and payload["page_size"] == 2
        assert len(payload["items"]) == 2
        # 最新一条排在最前，且列表不内联结果
        assert payload["items"][0]["id"] == created[-1]
        assert payload["items"][0]["result"] is None

        second = client.get("/api/inference-runs/page", params={"page": 2, "page_size": 2}).json()
        assert [item["id"] for item in second["items"]] == [created[0]]
        assert second["total"] == 3

        assert client.get("/api/inference-runs/page", params={"status": "failed"}).json()["total"] == 0
        assert client.get("/api/inference-runs/page", params={"mode": "video"}).json()["total"] == 0
        assert client.get("/api/inference-runs/page", params={"mode": "image"}).json()["total"] == 3
        assert client.get("/api/inference-runs/page", params={"page_size": 0}).status_code == 422
