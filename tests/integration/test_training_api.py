import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from yolo_factory.api.app import create_app
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import AnnotationExport, DatasetRelease, ImportedModelRecord, Task, TrainingRunRecord
from yolo_factory.inference.repository import InferenceRunRepository
from yolo_factory.training.models import TrainingRunSpec
from yolo_factory.training.repository import TrainingRunRepository
from yolo_factory.training.resource_cleanup import TrainingResourceCleanupResult
from yolo_factory.training.resource_policy import TrainingResourcePolicy
from yolo_factory.training.ultralytics_adapter import prepare_dataset_view
from yolo_factory.common.process_identity import ProcessOwnershipError


def _storage(tmp_path: Path) -> Path:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    release_path = storage / "dataset-releases" / "lights" / "dataset-v1.0.0"
    for split in ("train", "val"):
        (release_path / split / "images").mkdir(parents=True)
        (release_path / split / "labels").mkdir(parents=True)
        (release_path / split / "images" / f"{split}.jpg").write_bytes(b"jpg")
        (release_path / split / "labels" / f"{split}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (release_path / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: val/images\nnames: [light]\n",
        encoding="utf-8",
    )
    with session_scope(registry) as session:
        session.add(Task(id="lights", task_type="detect", annotation_format="yolo-detect", classes_json=json.dumps(["light"])))
    with session_scope(registry) as session:
        session.add(AnnotationExport(id="annotation-lights-rf-1", task_id="lights", provider_project="lights", provider_version="1", zip_path="annotations.zip", sha256="a" * 64))
    with session_scope(registry) as session:
        session.add(DatasetRelease(id="dataset-lights-1.0.0", task_id="lights", annotation_export_id="annotation-lights-rf-1", version="1.0.0", release_path=release_path.relative_to(storage).as_posix(), status="published"))
    return storage


def _request() -> dict:
    return {
        "name": "lights baseline",
        "task_type": "detect",
        "dataset_release_id": "dataset-lights-1.0.0",
        "base_model": "yolo11n.pt",
        "epochs": 5,
        "batch": 2,
        "image_size": 640,
        "device": "cuda:0",
    }


def test_cancel_reports_process_identity_conflict(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, training_engine="simulation")
    app.state.training_executor.cancel = lambda run_id: (_ for _ in ()).throw(
        ProcessOwnershipError(f"Refusing to terminate persisted PID for {run_id}")
    )

    with TestClient(app) as client:
        response = client.post("/api/training-runs/run-reused-pid/cancel")

    assert response.status_code == 409
    assert "Refusing to terminate" in response.json()["detail"]


def test_training_fixture_matches_production_layout_and_copies_labels(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    source_yaml = storage / "dataset-releases" / "lights" / "dataset-v1.0.0" / "data.yaml"

    derived_yaml = prepare_dataset_view(
        source_yaml,
        tmp_path / "run",
        selected_classes=["light"],
        class_aliases={"light": "indicator"},
    )

    derived_label = derived_yaml.parent / "train" / "labels" / "train.txt"
    assert derived_label.read_text(encoding="utf-8") == "0 0.5 0.5 0.2 0.2\n"


def _add_segment_release(storage: Path) -> None:
    registry = create_registry(storage / "registry" / "factory.db")
    release_path = storage / "dataset-releases" / "masks" / "dataset-v1.0.0"
    for split in ("train", "val"):
        (release_path / split / "images").mkdir(parents=True)
        (release_path / split / "labels").mkdir(parents=True)
        (release_path / split / "images" / f"{split}.jpg").write_bytes(b"jpg")
        (release_path / split / "labels" / f"{split}.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9\n", encoding="utf-8")
    (release_path / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: val/images\nnames: [mask]\n",
        encoding="utf-8",
    )
    with session_scope(registry) as session:
        session.add(Task(id="masks", task_type="segment", annotation_format="yolo-seg", classes_json=json.dumps(["mask"])))
    with session_scope(registry) as session:
        session.add(AnnotationExport(id="annotation-masks-1", task_id="masks", provider_project="masks", provider_version="1", zip_path="masks.zip", sha256="b" * 64))
    with session_scope(registry) as session:
        session.add(DatasetRelease(id="dataset-masks-1.0.0", task_id="masks", annotation_export_id="annotation-masks-1", version="1.0.0", release_path=release_path.relative_to(storage).as_posix(), status="published"))


def _assert_no_training_side_effects(app, storage: Path) -> None:
    assert app.state.training_repository.list() == []
    assert not (storage / "training-runs").exists()


def test_training_runs_page_reports_counts_and_paging(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, training_engine="simulation")
    repository = app.state.training_repository
    spec = TrainingRunSpec(
        name="page run",
        task_type="detect",
        dataset_release_id="dataset-lights-1.0.0",
        base_model="yolo11n.pt",
        epochs=1,
        batch=1,
        image_size=320,
        device="cpu",
    )
    for index in range(3):
        repository.create(spec, run_id=f"run-{index}")
    # These runs were inserted straight into the registry, so no executor process
    # owns them; a real refresh would (correctly) mark the "running" one
    # interrupted on the next page read and hide the ordering this test covers.
    app.state.training_executor.refresh = lambda run_id: repository.get_required(run_id)

    with TestClient(app) as client:
        # Start-up recovery marks stale runs interrupted, so set live states after it runs.
        repository.transition("run-0", "running")
        repository.transition("run-1", "cancelled")
        body = client.get("/api/training-runs/page?limit=1").json()
        assert body["total"] == 3
        assert [item["id"] for item in body["items"]] == ["run-0"]
        assert body["counts"] == {
            "all": 3,
            "active": 2,
            "done": 0,
            "problem": 1,
            "training": 1,
            "queued": 1,
        }
        assert body["latest_completed"] is None

        problem = client.get("/api/training-runs/page?group=problem").json()
        assert problem["total"] == 1
        assert [item["id"] for item in problem["items"]] == ["run-1"]
        assert problem["offset"] == 0


def test_watch_returns_active_runs_and_only_recent_completions(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, training_engine="simulation")
    repository = app.state.training_repository
    spec = TrainingRunSpec(
        name="watch run",
        task_type="detect",
        dataset_release_id="dataset-lights-1.0.0",
        base_model="yolo11n.pt",
        epochs=1,
        batch=1,
        image_size=320,
        device="cpu",
    )
    for run_id in ("run-queued", "run-active", "run-finished", "run-old"):
        repository.create(spec, run_id=run_id)
    # Runs inserted straight into the registry have no executor process; a real
    # refresh would mark them interrupted and hide what this test asserts.
    app.state.training_executor.refresh = lambda run_id: repository.get_required(run_id)

    with TestClient(app) as client:
        repository.transition("run-active", "running")
        repository.transition("run-finished", "running")
        repository.transition("run-finished", "failed")
        repository.transition("run-old", "running")
        repository.transition("run-old", "failed")
        # Completed two hours ago: outside the notifier window, so the browser
        # must not pop a "training finished" toast when it opens the app.
        with session_scope(app.state.registry) as session:
            record = session.get(TrainingRunRecord, "run-old")
            assert record is not None
            record.finished_at = datetime.now(timezone.utc) - timedelta(hours=2)

        body = client.get("/api/training-runs/watch").json()
        assert body["window_minutes"] == 15
        items = {item["id"]: item for item in body["items"]}
        assert set(items) == {"run-queued", "run-active", "run-finished"}
        assert items["run-active"]["status"] == "running"
        assert items["run-finished"]["status"] == "failed"
        assert items["run-finished"]["finished_at"] is not None
        # The poll only needs the fields the notification renders.
        assert {"id", "name", "status", "finished_at", "metrics"} <= set(items["run-finished"])

        narrow = client.get("/api/training-runs/watch?window_minutes=1").json()
        assert narrow["window_minutes"] == 1
        assert {item["id"] for item in narrow["items"]} == {"run-queued", "run-active", "run-finished"}


def test_note_endpoint_edits_and_clears_a_finished_run_note(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, training_engine="simulation")
    repository = app.state.training_repository
    spec = TrainingRunSpec(
        name="note run",
        task_type="detect",
        dataset_release_id="dataset-lights-1.0.0",
        base_model="yolo11n.pt",
        epochs=1,
        batch=1,
        image_size=320,
        device="cpu",
    )
    repository.create(spec, run_id="run-note")

    with TestClient(app) as client:
        # Notes exist for finished runs, so make it terminal before editing.
        repository.transition("run-note", "running")
        repository.transition("run-note", "evaluating")
        repository.transition("run-note", "exporting")
        repository.transition("run-note", "verifying")
        repository.transition("run-note", "completed")

        created = client.patch("/api/training-runs/run-note/note", json={"note": " 验证集最好的一版 "})
        assert created.status_code == 200
        assert created.json()["note"] == "验证集最好的一版"
        assert client.get("/api/training-runs/run-note").json()["note"] == "验证集最好的一版"
        assert [item["id"] for item in client.get("/api/training-runs/page?search=最好的一版").json()["items"]] == ["run-note"]

        assert client.patch("/api/training-runs/run-note/note", json={"note": "  "}).status_code == 200
        assert client.get("/api/training-runs/run-note").json()["note"] is None

        too_long = client.patch("/api/training-runs/run-note/note", json={"note": "x" * 2001})
        assert too_long.status_code == 422
        missing = client.patch("/api/training-runs/nope/note", json={"note": "x"})
        assert missing.status_code == 404


def test_training_run_response_never_exceeds_requested_epochs(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, training_engine="simulation")
    repository = app.state.training_repository
    spec = TrainingRunSpec(
        name="epoch clamp",
        task_type="detect",
        dataset_release_id="dataset-lights-1.0.0",
        base_model="yolo11n.pt",
        epochs=5,
        batch=1,
        image_size=320,
        device="cpu",
    )
    repository.create(spec, run_id="run-epoch")

    with TestClient(app) as client:
        repository.transition("run-epoch", "running")
        repository.update_runtime("run-epoch", epoch=6, total_epochs=5)

        body = client.get("/api/training-runs/run-epoch").json()

        assert body["epochs"] == 5
        assert body["epoch"] == 5


def test_rejects_unsafe_cpu_parameters_before_creating_run(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    _add_segment_release(storage)
    app = create_app(storage_root=storage, training_engine="simulation")

    with TestClient(app) as client:
        segment_response = client.post("/api/training-runs", json=_request() | {
            "task_type": "segment",
            "dataset_release_id": "dataset-masks-1.0.0",
            "batch": 3,
            "image_size": 320,
            "device": "cpu",
        })
        image_response = client.post("/api/training-runs", json=_request() | {
            "batch": 2,
            "image_size": 672,
            "device": "cpu",
        })

    assert segment_response.status_code == 422
    assert "batch must be at most 1" in segment_response.json()["detail"]
    assert image_response.status_code == 422
    assert "image size must be at most 640" in image_response.json()["detail"]
    _assert_no_training_side_effects(app, storage)


def test_named_preset_ignores_client_resource_overrides(tmp_path: Path) -> None:
    storage = _storage(tmp_path)

    with TestClient(create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.2)) as client:
        response = client.post("/api/training-runs", json=_request() | {
            "preset_id": "cpu-balanced",
            "device": "cpu",
            "epochs": 999,
            "batch": 999,
            "image_size": 4096,
            "patience": 299,
            "optimizer": "AdamW",
            "close_mosaic": 999,
        })
        manifest = json.loads((Path(response.json()["run_directory"]) / "manifest.json").read_text(encoding="utf-8"))
        client.post(f"/api/training-runs/{response.json()['id']}/cancel")

    assert response.status_code == 201
    assert (response.json()["epochs"], response.json()["batch"], response.json()["image_size"]) == (150, 2, 640)
    assert response.json()["preset_id"] == "cpu-balanced"
    assert manifest["spec"]["patience"] == 25
    assert manifest["spec"]["optimizer"] == "auto"
    assert manifest["spec"]["close_mosaic"] == 10
    assert manifest["spec"]["augment_profile"] == "conservative"


def test_validates_custom_training_strategy_parameters(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.2)

    with TestClient(app) as client:
        invalid_optimizer = client.post("/api/training-runs", json=_request() | {
            "preset_id": "custom",
            "optimizer": "NotAnOptimizer",
        })
        invalid_close_mosaic = client.post("/api/training-runs", json=_request() | {
            "preset_id": "custom",
            "epochs": 5,
            "close_mosaic": 6,
        })
        accepted = client.post("/api/training-runs", json=_request() | {
            "preset_id": "custom",
            "patience": 0,
            "optimizer": "AdamW",
            "close_mosaic": 5,
        })
        manifest = json.loads((Path(accepted.json()["run_directory"]) / "manifest.json").read_text(encoding="utf-8"))
        client.post(f"/api/training-runs/{accepted.json()['id']}/cancel")

    assert invalid_optimizer.status_code == 422
    assert invalid_close_mosaic.status_code == 422
    assert accepted.status_code == 201
    assert manifest["spec"]["patience"] == 0
    assert manifest["spec"]["optimizer"] == "AdamW"
    assert manifest["spec"]["close_mosaic"] == 5


def test_running_training_owns_the_compute_lane_until_it_ends(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.5)

    with TestClient(app) as client:
        response = client.post("/api/training-runs", json=_request() | {"device": "cpu", "image_size": 320})
        assert response.status_code == 201
        run_id = response.json()["id"]

        # The lane must stay taken while the runner is training, not just while
        # the request that spawned it was in flight.
        assert app.state.heavy_operation_guard.active_operation == f"training-run {run_id}"

        blocked = client.post("/api/dataset-releases", json={
            "task_id": "lights",
            "annotation_import_id": "annotation-lights-rf-1",
            "display_name": "Lights",
            "version": "1.0.0",
        })
        assert blocked.status_code == 409
        assert f"training-run {run_id}" in blocked.json()["detail"]

        client.post(f"/api/training-runs/{run_id}/cancel")

    assert app.state.heavy_operation_guard.active_operation is None


def test_rejects_low_disk_before_creating_run(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    app = create_app(
        storage_root=storage,
        training_engine="simulation",
        training_resource_policy=TrainingResourcePolicy.from_environment({}),
        training_disk_usage=lambda _: SimpleNamespace(total=100 * 1024**3, used=95 * 1024**3, free=5 * 1024**3),
    )

    with TestClient(app) as client:
        response = client.post("/api/training-runs", json=_request() | {"device": "cpu"})

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "code": "insufficient_training_storage",
        "message": "训练至少需要 8 GiB 可用空间且保持 10% 空闲；当前为 5.00 GiB（5.00%）",
        "free_gib": 5.0,
        "free_percent": 5.0,
        "required_gib": 8,
        "required_percent": 10,
        "failed_checks": ["absolute", "percentage"],
    }
    _assert_no_training_side_effects(app, storage)


def test_rejects_low_windows_memory_before_creating_run(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    app = create_app(
        storage_root=storage,
        training_engine="ultralytics",
        training_memory_snapshot=lambda: {
            "windows_available_commit_bytes": 2 * 1024**3,
            "windows_available_physical_bytes": 6 * 1024**3,
            "windows_leaspac_process_count": 30,
            "windows_leaspac_private_bytes": 31 * 1024**3,
        },
    )

    with TestClient(app) as client:
        response = client.post("/api/training-runs", json=_request())

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "insufficient_training_memory"
    assert response.json()["detail"]["failed_checks"] == ["commit"]
    assert response.json()["detail"]["leaspac_process_count"] == 30
    _assert_no_training_side_effects(app, storage)


def test_simulation_training_ignores_windows_memory_gate(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    app = create_app(
        storage_root=storage,
        training_engine="simulation",
        training_step_seconds=0.2,
        training_memory_snapshot=lambda: {
            "windows_available_commit_bytes": 2 * 1024**3,
            "windows_available_physical_bytes": 2 * 1024**3,
        },
    )

    with TestClient(app) as client:
        response = client.post("/api/training-runs", json=_request())
        if response.status_code == 201:
            client.post(f"/api/training-runs/{response.json()['id']}/cancel")

    assert response.status_code == 201


def test_manually_cleans_training_resources_when_idle_without_mutating_records(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    calls: list[Path] = []

    def cleanup(root: Path) -> TrainingResourceCleanupResult:
        calls.append(root)
        return TrainingResourceCleanupResult(
            released_bytes=4096,
            deleted_files=2,
            deleted_directories=1,
            skipped_symlinks=0,
            python_collected_objects=7,
            cuda_cache_cleared=False,
            disk_free_bytes=20 * 1024**3,
            disk_total_bytes=40 * 1024**3,
            resource_snapshot={"windows_available_commit_bytes": 9 * 1024**3},
        )

    app = create_app(
        storage_root=storage,
        training_engine="simulation",
        training_resource_cleanup=cleanup,
    )
    with TestClient(app) as client:
        runs_before = client.get("/api/training-runs").json()
        releases_before = client.get("/api/dataset-releases").json()
        response = client.post("/api/training-resources/cleanup")
        runs_after = client.get("/api/training-runs").json()
        releases_after = client.get("/api/dataset-releases").json()

    assert response.status_code == 200
    assert response.json()["released_bytes"] == 4096
    assert response.json()["resource_snapshot"]["windows_available_commit_bytes"] == 9 * 1024**3
    assert calls == [storage]
    assert runs_after == runs_before
    assert releases_after == releases_before


def test_rejects_manual_resource_cleanup_while_training_is_active(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repository = TrainingRunRepository(create_registry(storage / "registry" / "factory.db"))
    repository.create(
        TrainingRunSpec(
            "queued", "detect", "dataset-lights-1.0.0", "yolo11n.pt",
            10, 1, 320, "cpu", selected_classes=("light",),
        ),
        run_id="training-queued",
    )
    calls: list[Path] = []
    app = create_app(
        storage_root=storage,
        training_engine="simulation",
        training_resource_cleanup=lambda root: calls.append(root),
    )

    with TestClient(app) as client:
        response = client.post("/api/training-resources/cleanup")

    assert response.status_code == 409
    assert "training-queued" in response.json()["detail"]
    assert calls == []


def test_rejects_manual_resource_cleanup_while_inference_is_active(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(ImportedModelRecord(
            id="imported-active",
            name="active model",
            task_type="detect",
            format="pt",
            original_name="model.pt",
            artifact_path="models/model.pt",
            size_bytes=10,
            sha256="b" * 64,
            status="ready",
            class_names_json="[]",
        ))
    inference_repository = InferenceRunRepository(registry)
    calls: list[Path] = []
    app = create_app(
        storage_root=storage,
        training_engine="simulation",
        training_resource_cleanup=lambda root: calls.append(root),
    )

    with TestClient(app) as client:
        inference_repository.create(
            run_id="inference-active",
            imported_model_id="imported-active",
            mode="image",
            runtime="pt",
            sources=["input.jpg"],
            confidence=0.25,
        )
        response = client.post("/api/training-resources/cleanup")

    assert response.status_code == 409
    assert "inference-active" in response.json()["detail"]
    assert calls == []


def test_training_preflight_cleans_before_measuring_disk(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    calls: list[str] = []

    def cleanup(_root: Path):
        calls.append("cleanup")

    def usage(_root: Path):
        calls.append("measure")
        return SimpleNamespace(total=100 * 1024**3, used=80 * 1024**3, free=20 * 1024**3)

    app = create_app(
        storage_root=storage,
        training_engine="simulation",
        training_step_seconds=0.2,
        training_storage_cleanup=cleanup,
        training_disk_usage=usage,
    )

    with TestClient(app) as client:
        response = client.post("/api/training-runs", json=_request() | {"device": "cpu"})
        if response.status_code == 201:
            client.post(f"/api/training-runs/{response.json()['id']}/cancel")

    assert response.status_code == 201
    assert calls[:2] == ["cleanup", "measure"]


def test_dataset_quality_endpoint_and_structural_preflight_have_no_run_side_effects(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    release_path = storage / "dataset-releases" / "lights" / "dataset-v1.0.0"
    (release_path / "val" / "images" / "val.jpg").unlink()
    app = create_app(storage_root=storage, training_engine="simulation")

    with TestClient(app) as client:
        quality = client.get("/api/dataset-releases/dataset-lights-1.0.0/quality")
        response = client.post("/api/training-runs", json=_request())

    assert quality.status_code == 200
    assert "empty_val_split" in quality.json()["blockers"]
    assert response.status_code == 409
    assert "empty_val_split" in response.json()["detail"]
    _assert_no_training_side_effects(app, storage)


class _WarmModelRecorder:
    def __init__(self) -> None:
        self.unloads = 0

    def unload(self) -> None:
        self.unloads += 1


def test_starting_training_releases_warm_interactive_models(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    sam, detector = _WarmModelRecorder(), _WarmModelRecorder()
    app = create_app(
        storage_root=storage,
        training_engine="simulation",
        training_step_seconds=0.01,
        sam_executor=sam,
        detector_executor=detector,
    )

    with TestClient(app) as client:
        response = client.post("/api/training-runs", json=_request())

    assert response.status_code == 201, response.text
    assert sam.unloads == 1
    assert detector.unloads == 1


def test_creates_lists_and_reloads_training_run(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.01)) as client:
        created = client.post("/api/training-runs", json=_request())
        assert created.status_code == 201
        run_id = created.json()["id"]
        assert created.json()["status"] == "running"
        assert client.get("/api/training-runs").json()[0]["id"] == run_id
        details = client.get(f"/api/training-runs/{run_id}/details")
        assert details.status_code == 200
        assert details.json()["configuration"]["epochs"] == 5

    with TestClient(create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.01)) as client:
        assert client.get(f"/api/training-runs/{run_id}").status_code == 200


def test_local_training_creation_records_owner_and_audit(tmp_path: Path) -> None:
    from yolo_factory.auth.models import AuditEvent
    from sqlalchemy import select
    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.01)
    with TestClient(app) as client:
        response = client.post('/api/training-runs', json=_request())
        assert response.status_code == 201, response.text
        run_id = response.json()['id']
        with session_scope(app.state.registry) as session:
            record = session.get(TrainingRunRecord, run_id)
            assert record.created_by == record.updated_by == 'system'
            event = session.scalar(select(AuditEvent).where(AuditEvent.action == 'training.create', AuditEvent.target_id == run_id))
            assert event is not None and event.actor_username == 'system'


def test_refreshes_run_until_completed(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.01)) as client:
        run_id = client.post("/api/training-runs", json=_request()).json()["id"]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            response = client.post(f"/api/training-runs/{run_id}/refresh")
            if response.json()["status"] == "completed":
                break
            time.sleep(0.02)
        assert response.json()["status"] == "completed"
        assert response.json()["progress"] == 100.0


def test_cancels_running_training_run(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.2)) as client:
        run_id = client.post("/api/training-runs", json=_request()).json()["id"]
        response = client.post(f"/api/training-runs/{run_id}/cancel")
        assert response.status_code == 200
        assert response.json()["status"] == "cancelled"


def test_rejects_task_mismatch(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    payload = _request() | {"task_type": "segment"}
    with TestClient(create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.01)) as client:
        response = client.post("/api/training-runs", json=payload)
        assert response.status_code == 409


def test_persists_selected_dataset_classes_in_manifest(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    payload = _request() | {"selected_classes": ["light"], "class_aliases": {"light": "indicator"}}

    with TestClient(create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.2)) as client:
        response = client.post("/api/training-runs", json=payload)
        manifest = json.loads((Path(response.json()["run_directory"]) / "manifest.json").read_text(encoding="utf-8"))
        client.post(f"/api/training-runs/{response.json()['id']}/cancel")

    assert response.status_code == 201
    assert manifest["spec"]["selected_classes"] == ["light"]
    assert manifest["spec"]["class_aliases"] == {"light": "indicator"}


def test_persists_advanced_augmentation_in_manifest_and_response(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    augmentation = {
        "mosaic": 0.8, "mixup": 0.1, "copy_paste": 0.2,
        "degrees": 8.0, "translate": 0.12, "scale": 0.4,
        "fliplr": 0.25, "hsv_h": 0.01, "hsv_s": 0.6, "hsv_v": 0.3,
    }

    with TestClient(create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.2)) as client:
        response = client.post("/api/training-runs", json=_request() | {
            "preset_id": "custom",
            "augmentation": augmentation,
        })
        manifest = json.loads((Path(response.json()["run_directory"]) / "manifest.json").read_text(encoding="utf-8"))
        reloaded = client.get(f"/api/training-runs/{response.json()['id']}").json()
        client.post(f"/api/training-runs/{response.json()['id']}/cancel")

    assert response.status_code == 201
    assert response.json()["augmentation"] == augmentation
    assert reloaded["augmentation"] == augmentation
    assert manifest["spec"]["augmentation"] == augmentation


def test_rejects_class_not_present_in_dataset_task(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    payload = _request() | {"selected_classes": ["missing"]}

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        response = client.post("/api/training-runs", json=payload)

    assert response.status_code == 409


def test_serves_training_artifact_by_storage_relative_path(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    artifact_path = storage / "training-runs" / "training-preview" / "ultralytics" / "train_batch0.jpg"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_bytes(b"training-preview")
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"outside")

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        served = client.get("/api/artifacts", params={"path": "training-runs/training-preview/ultralytics/train_batch0.jpg"})
        rejected = client.get("/api/artifacts", params={"path": "../outside.jpg"})

    assert served.status_code == 200
    assert served.content == b"training-preview"
    assert rejected.status_code == 403


def test_marks_missing_runner_interrupted_on_restart(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repository = TrainingRunRepository(create_registry(storage / "registry" / "factory.db"))
    repository.create(
        TrainingRunSpec(
            name="orphaned run",
            task_type="detect",
            dataset_release_id="dataset-lights-1.0.0",
            base_model="yolo11n.pt",
            epochs=5,
            batch=2,
            image_size=640,
            device="cuda:0",
        ),
        run_id="training-orphaned",
    )
    repository.transition(
        "training-orphaned",
        "running",
        pid=999_999_999,
        run_directory=str(storage / "training-runs" / "training-orphaned"),
    )

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        response = client.get("/api/training-runs/training-orphaned")

    assert response.status_code == 200
    assert response.json()["status"] == "interrupted"
    assert response.json()["message"] == "Runner process is no longer available"


def test_failed_training_details_expose_diagnostic_without_fabricated_metrics(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repository = TrainingRunRepository(create_registry(storage / "registry" / "factory.db"))
    repository.create(
        TrainingRunSpec("failed", "detect", "dataset-lights-1.0.0", "yolo11n.pt", 100, 1, 320, "cpu"),
        run_id="training-failed",
    )
    run_directory = storage / "training-runs" / "training-failed"
    run_directory.mkdir(parents=True)
    (run_directory / "progress.jsonl").write_text(json.dumps({
        "status": "running", "phase": "training", "progress": 78,
        "message": "Epoch 78", "epoch": 78, "total_epochs": 100,
    }) + "\n", encoding="utf-8")
    repository.transition(
        "training-failed", "running", run_directory=str(run_directory), phase="training",
    )
    repository.transition(
        "training-failed", "failed", exit_code=137, phase="training",
        message="Runner exited with code 137", epoch=78, total_epochs=100,
    )

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        response = client.get("/api/training-runs/training-failed/details")

    assert response.status_code == 200
    payload = response.json()
    assert payload["failure_diagnostic"]["code"] == "resource_limit"
    assert payload["failure_diagnostic"]["last_successful_epoch"] == 78
    assert payload["recovery_options"]["can_safe_retry"] is True
    assert payload["recovery_options"]["can_evaluate_best"] is False
    assert payload["latest_metrics"] == {}


def test_safe_retry_is_idempotent_and_preserves_failed_source(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repository = TrainingRunRepository(create_registry(storage / "registry" / "factory.db"))
    source_spec = TrainingRunSpec(
        "failed CPU run", "detect", "dataset-lights-1.0.0", "yolo11n.pt",
        100, 2, 640, "cpu", selected_classes=("light",),
    )
    repository.create(source_spec, run_id="training-source")
    source_dir = storage / "training-runs" / "training-source"
    source_dir.mkdir(parents=True)
    best_weight = source_dir / "ultralytics" / "weights" / "best.pt"
    best_weight.parent.mkdir(parents=True)
    best_weight.write_bytes(b"recoverable-best-weight")
    repository.transition("training-source", "running", run_directory=str(source_dir), phase="training")
    repository.transition("training-source", "failed", exit_code=137, phase="training")
    (source_dir / "failure.json").write_text(json.dumps({
        "code": "resource_limit",
        "recoverability": {"can_safe_retry": True, "can_evaluate_best": False},
    }), encoding="utf-8")
    request = {"strategy": "safe", "request_id": "44fd6bd8-9a22-4fe7-954b-31bc2c39e98f"}

    with TestClient(create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.2)) as client:
        first = client.post("/api/training-runs/training-source/retry", json=request)
        second = client.post("/api/training-runs/training-source/retry", json=request)
        source = client.get("/api/training-runs/training-source")
        source_details = client.get("/api/training-runs/training-source/details")
        client.post(f"/api/training-runs/{first.json()['id']}/cancel")

    assert first.status_code == 201
    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]
    assert first.json()["batch"] == 1
    assert first.json()["image_size"] == 640
    assert source.json()["status"] == "failed"
    assert len(repository.related("training-source")) == 1
    assert source_details.json()["recovery_options"]["can_evaluate_best"] is True
    assert source_details.json()["related_runs"][0]["id"] == first.json()["id"]


def test_safe_retry_rejects_prerequisite_failure_without_creating_child(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repository = TrainingRunRepository(create_registry(storage / "registry" / "factory.db"))
    repository.create(
        TrainingRunSpec("disk failure", "detect", "dataset-lights-1.0.0", "yolo11n.pt", 5, 1, 320, "cpu"),
        run_id="training-disk-failed",
    )
    run_directory = storage / "training-runs" / "training-disk-failed"
    run_directory.mkdir(parents=True)
    repository.transition("training-disk-failed", "running", run_directory=str(run_directory))
    repository.transition("training-disk-failed", "failed", exit_code=1)
    (run_directory / "failure.json").write_text(json.dumps({
        "code": "disk_full", "recoverability": {"can_safe_retry": False},
    }), encoding="utf-8")

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        response = client.post("/api/training-runs/training-disk-failed/retry", json={
            "strategy": "safe", "request_id": "request-disk-full",
        })

    assert response.status_code == 409
    assert "磁盘" in response.json()["detail"]
    assert repository.related("training-disk-failed") == []


def test_recovers_independent_evaluation_as_immutable_child_run(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repository = TrainingRunRepository(create_registry(storage / "registry" / "factory.db"))
    repository.create(
        TrainingRunSpec(
            "recoverable", "detect", "dataset-lights-1.0.0", "yolo11n.pt",
            20, 1, 320, "cpu", selected_classes=("light",),
        ),
        run_id="training-recoverable",
    )
    source_dir = storage / "training-runs" / "training-recoverable"
    best = source_dir / "ultralytics" / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"best")
    repository.transition("training-recoverable", "running", run_directory=str(source_dir), phase="export")
    repository.transition("training-recoverable", "failed", exit_code=1, phase="export")

    with TestClient(create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.2)) as client:
        response = client.post("/api/training-runs/training-recoverable/recover-evaluation")
        source = client.get("/api/training-runs/training-recoverable")
        client.post(f"/api/training-runs/{response.json()['id']}/cancel")

    assert response.status_code == 201
    assert response.json()["source_run_id"] == "training-recoverable"
    assert response.json()["execution_mode"] == "evaluate_existing"
    assert response.json()["base_model"] == str(best.resolve())
    assert response.json()["dataset_release_id"] == "dataset-lights-1.0.0"
    assert response.json()["selected_classes"] == ["light"]
    assert response.json()["run_directory"] != str(source_dir)
    assert source.json()["status"] == "failed"


def test_deletes_terminal_training_run_but_preserves_artifacts_by_default(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repository = TrainingRunRepository(create_registry(storage / "registry" / "factory.db"))
    repository.create(
        TrainingRunSpec("terminal", "detect", "dataset-lights-1.0.0", "yolo11n.pt", 1, 1, 320, "cpu"),
        run_id="training-terminal",
    )
    run_directory = storage / "training-runs" / "training-terminal"
    run_directory.mkdir(parents=True)
    repository.transition("training-terminal", "cancelled", run_directory=str(run_directory))

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        response = client.delete("/api/training-runs/training-terminal")

        assert response.status_code == 204
        assert client.get("/api/training-runs/training-terminal").status_code == 404
        assert run_directory.is_dir()


def test_rejects_deleting_active_or_model_referenced_training_run(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repository = TrainingRunRepository(create_registry(storage / "registry" / "factory.db"))
    repository.create(
        TrainingRunSpec("active", "detect", "dataset-lights-1.0.0", "yolo11n.pt", 1, 1, 320, "cpu"),
        run_id="training-active",
    )

    repository.create(
        TrainingRunSpec("referenced", "detect", "dataset-lights-1.0.0", "yolo11n.pt", 1, 1, 320, "cpu"),
        run_id="training-referenced",
    )
    repository.transition("training-referenced", "cancelled")
    registry = create_registry(storage / "registry" / "factory.db")
    from yolo_factory.registry.models import ModelVersionRecord
    with session_scope(registry) as session:
        session.add(ModelVersionRecord(
            id="model-referenced",
            name="referenced",
            version="1.0.0",
            task_type="detect",
            training_run_id="training-referenced",
            dataset_release_id="dataset-lights-1.0.0",
            config_json=json.dumps({"selected_classes": [], "class_aliases": {}, "pt_path": "best.pt", "metrics": {}}),
            status="candidate",
            gates_json="{}",
        ))

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        active = client.delete("/api/training-runs/training-active")
        referenced = client.delete("/api/training-runs/training-referenced")

    assert active.status_code == 409
    assert "active" in active.json()["detail"].lower()
    assert referenced.status_code == 409
    assert "model" in referenced.json()["detail"].lower()


def test_resume_requires_a_failed_or_interrupted_run_with_last_weights(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repository = TrainingRunRepository(create_registry(storage / "registry" / "factory.db"))
    repository.create(
        TrainingRunSpec("queued run", "detect", "dataset-lights-1.0.0", "yolo11n.pt", 10, 1, 320, "cpu"),
        run_id="training-queued",
    )
    repository.create(
        TrainingRunSpec("crashed run", "detect", "dataset-lights-1.0.0", "yolo11n.pt", 10, 1, 320, "cpu"),
        run_id="training-crashed",
    )
    crashed_dir = storage / "training-runs" / "training-crashed"
    crashed_dir.mkdir(parents=True)
    repository.transition("training-crashed", "running", run_directory=str(crashed_dir), phase="training")
    repository.transition("training-crashed", "failed", exit_code=137, phase="training")
    request = {"request_id": "8a8bbce0-9c1e-4f2c-9a30-resume-request"}

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        unknown = client.post("/api/training-runs/training-unknown/resume", json=request)
        queued = client.post("/api/training-runs/training-queued/resume", json=request)
        no_weights = client.post("/api/training-runs/training-crashed/resume", json=request)

    assert unknown.status_code == 404
    assert queued.status_code == 409
    assert "interrupted" in queued.json()["detail"]
    assert no_weights.status_code == 409
    assert "last.pt" in no_weights.json()["detail"]
    assert repository.related("training-crashed") == []


def test_can_resume_and_recovery_options_follow_the_surviving_checkpoint(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repository = TrainingRunRepository(create_registry(storage / "registry" / "factory.db"))
    repository.create(
        TrainingRunSpec(
            "interrupted run", "detect", "dataset-lights-1.0.0", "yolo11n.pt",
            10, 1, 320, "cpu", selected_classes=("light",),
        ),
        run_id="training-interrupted",
    )
    interrupted_dir = storage / "training-runs" / "training-interrupted"
    last_weight = interrupted_dir / "ultralytics" / "weights" / "last.pt"
    last_weight.parent.mkdir(parents=True)
    last_weight.write_bytes(b"checkpoint")
    repository.transition("training-interrupted", "running", run_directory=str(interrupted_dir), phase="training")
    repository.transition(
        "training-interrupted", "interrupted", phase="training",
        message="Runner vanished", epoch=4, total_epochs=10,
    )
    repository.create(
        TrainingRunSpec(
            "failed without checkpoint", "detect", "dataset-lights-1.0.0", "yolo11n.pt",
            10, 1, 320, "cpu", selected_classes=("light",),
        ),
        run_id="training-no-checkpoint",
    )
    failed_dir = storage / "training-runs" / "training-no-checkpoint"
    failed_dir.mkdir(parents=True)
    repository.transition("training-no-checkpoint", "running", run_directory=str(failed_dir), phase="training")
    repository.transition("training-no-checkpoint", "failed", exit_code=1, phase="training")

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        listed = {run["id"]: run for run in client.get("/api/training-runs").json()}
        details = client.get("/api/training-runs/training-interrupted/details")
        missing_details = client.get("/api/training-runs/training-no-checkpoint/details")

    assert listed["training-interrupted"]["can_resume"] is True
    assert listed["training-no-checkpoint"]["can_resume"] is False
    assert listed["training-interrupted"]["execution_mode"] == "train"

    payload = details.json()
    assert payload["failure_diagnostic"] is None
    assert payload["recovery_options"]["can_resume"] is True
    # An interrupted run has no failure classification, so safe retry is not offered.
    assert payload["recovery_options"]["can_safe_retry"] is False
    assert "检查点" in payload["recovery_options"]["reason"]
    assert missing_details.json()["recovery_options"]["can_resume"] is False


def test_finished_checkpoint_is_not_offered_for_resume(tmp_path: Path) -> None:
    # A checkpoint whose results.csv covers every requested epoch has had its
    # optimizer state stripped; "resume" on it would start a new training.
    storage = _storage(tmp_path)
    repository = TrainingRunRepository(create_registry(storage / "registry" / "factory.db"))
    repository.create(
        TrainingRunSpec(
            "finished checkpoint", "detect", "dataset-lights-1.0.0", "yolo11n.pt",
            2, 1, 320, "cpu", selected_classes=("light",),
        ),
        run_id="training-finished",
    )
    run_dir = storage / "training-runs" / "training-finished"
    weights = run_dir / "ultralytics" / "weights"
    weights.mkdir(parents=True)
    (weights / "last.pt").write_bytes(b"checkpoint")
    (run_dir / "ultralytics" / "results.csv").write_text(
        "epoch,time,train/box_loss\n1,10.0,1.0\n2,20.0,0.9\n", encoding="utf-8",
    )
    repository.transition("training-finished", "running", run_directory=str(run_dir), phase="training")
    repository.transition(
        "training-finished", "interrupted", phase="training", message="Runner vanished", epoch=2, total_epochs=2,
    )

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        listed = {run["id"]: run for run in client.get("/api/training-runs").json()}
        resumed = client.post(
            "/api/training-runs/training-finished/resume",
            json={"request_id": "req-finished"},
        )

    assert listed["training-finished"]["can_resume"] is False
    assert resumed.status_code == 409
    assert "finished all epochs" in resumed.json()["detail"]


def test_resume_continues_from_last_weights_and_keeps_the_seed(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repository = TrainingRunRepository(create_registry(storage / "registry" / "factory.db"))
    source_spec = TrainingRunSpec(
        "interrupted CPU run", "detect", "dataset-lights-1.0.0", "yolo11n.pt",
        100, 2, 640, "cpu", selected_classes=("light",), seed=2024, deterministic=True,
    )
    repository.create(source_spec, run_id="training-interrupted")
    source_dir = storage / "training-runs" / "training-interrupted"
    last_weight = source_dir / "ultralytics" / "weights" / "last.pt"
    last_weight.parent.mkdir(parents=True)
    last_weight.write_bytes(b"last-weight")
    repository.transition("training-interrupted", "running", run_directory=str(source_dir), phase="training")
    repository.transition("training-interrupted", "interrupted", phase="training", message="Runner vanished")
    request = {"request_id": "3c0f4b9a-2f37-4bd8-8a41-resume-request"}

    with TestClient(create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.2)) as client:
        first = client.post("/api/training-runs/training-interrupted/resume", json=request)
        second = client.post("/api/training-runs/training-interrupted/resume", json=request)
        source = client.get("/api/training-runs/training-interrupted")
        child = client.get(f"/api/training-runs/{first.json()['id']}")
        client.post(f"/api/training-runs/{first.json()['id']}/cancel")

    assert first.status_code == 201
    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]
    payload = first.json()
    assert payload["execution_mode"] == "resume"
    assert payload["source_run_id"] == "training-interrupted"
    assert payload["seed"] == 2024
    assert payload["deterministic"] is True
    assert source.json()["status"] == "interrupted"
    assert len(repository.related("training-interrupted")) == 1
    manifest = json.loads(
        (storage / "training-runs" / payload["id"] / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["spec"]["execution_mode"] == "resume"
    assert manifest["spec"]["seed"] == 2024
    assert manifest["spec"]["deterministic"] is True
    assert manifest["spec"]["base_model"].endswith("last.pt")


def test_resume_does_not_reuse_a_retry_child_with_the_same_request_id(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repository = TrainingRunRepository(create_registry(storage / "registry" / "factory.db"))
    repository.create(
        TrainingRunSpec("crashed CPU run", "detect", "dataset-lights-1.0.0", "yolo11n.pt", 5, 2, 640, "cpu"),
        run_id="training-failed",
    )
    source_dir = storage / "training-runs" / "training-failed"
    last_weight = source_dir / "ultralytics" / "weights" / "last.pt"
    last_weight.parent.mkdir(parents=True)
    last_weight.write_bytes(b"last-weight")
    repository.transition("training-failed", "running", run_directory=str(source_dir), phase="training")
    repository.transition("training-failed", "failed", exit_code=137, phase="training")

    request_id = "cross-endpoint-request-0001"
    with TestClient(create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.2)) as client:
        retried = client.post(
            "/api/training-runs/training-failed/retry",
            json={"strategy": "safe", "request_id": request_id},
        )
        assert retried.status_code == 201
        client.post(f"/api/training-runs/{retried.json()['id']}/cancel")
        resumed = client.post(
            "/api/training-runs/training-failed/resume",
            json={"request_id": request_id},
        )

    # The retry child owns that request_id for /retry only; /resume must create
    # its own resume child instead of returning a retrain.
    assert resumed.status_code == 201
    assert resumed.json()["id"] != retried.json()["id"]
    assert resumed.json()["execution_mode"] == "resume"
    assert resumed.json()["retry_strategy"] == "resume"


def _two_class_storage(tmp_path: Path, *, val_rare: bool = False, test_rare: bool = False) -> Path:
    storage = _storage(tmp_path)
    release = storage / "dataset-releases" / "lights" / "dataset-v1.0.0"
    (release / "val" / "labels" / "val.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n" + ("1 0.5 0.5 0.2 0.2\n" if val_rare else ""),
        encoding="utf-8",
    )
    yaml_text = "path: .\ntrain: train/images\nval: val/images\nnames: [light, rare]\n"
    if test_rare:
        (release / "test" / "images").mkdir(parents=True)
        (release / "test" / "labels").mkdir(parents=True)
        (release / "test" / "images" / "test.jpg").write_bytes(b"jpg")
        (release / "test" / "labels" / "test.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        yaml_text = "path: .\ntrain: train/images\nval: val/images\ntest: test/images\nnames: [light, rare]\n"
    (release / "data.yaml").write_text(yaml_text, encoding="utf-8")
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.get(Task, "lights").classes_json = json.dumps({
            "classes": ["light", "rare"],
            "display_names": {"light": "灯", "rare": "稀有目标"},
        })
    return storage


def _add_history_candidate(app, storage: Path, run_id: str, classes: tuple[str, ...]) -> None:
    from yolo_factory.registry.models import TrainingRunRecord
    repository = app.state.training_repository
    spec = TrainingRunSpec("old", "detect", "dataset-lights-1.0.0", "yolo11n.pt", 5, 2, 640, "cpu", selected_classes=classes)
    repository.create(spec, run_id=run_id)
    weight = storage / "training-runs" / run_id / "best.pt"
    weight.parent.mkdir(parents=True, exist_ok=True)
    weight.write_bytes(b"weights")
    repository.update_runtime(run_id, artifacts={"best_pt": str(weight)})
    with session_scope(create_registry(storage / "registry" / "factory.db")) as session:
        session.get(TrainingRunRecord, run_id).status = "completed"


def test_class_coverage_and_zero_instance_warning_without_weight(tmp_path: Path) -> None:
    storage = _two_class_storage(tmp_path)
    app = create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.01)
    with TestClient(app) as client:
        assert client.get('/api/dataset-releases/missing/class-coverage').status_code == 404
        coverage = client.get('/api/dataset-releases/dataset-lights-1.0.0/class-coverage')
        assert coverage.status_code == 200
        assert coverage.json()['classes'][1]['splits']['train']['instance_count'] == 0
        response = client.post('/api/training-runs', json=_request() | {'selected_classes': ['rare'], 'device': 'cpu'})
        assert response.status_code == 201, response.text
        warnings = response.json()['warnings']
        assert any('训练集无实例' in item and '从零训练该类别学不到' in item for item in warnings)
        assert any('稀有目标' in item for item in warnings)


def test_zero_instance_guard_respects_base_weight_classes(tmp_path: Path) -> None:
    storage = _two_class_storage(tmp_path)
    app = create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.01)
    _add_history_candidate(app, storage, "source-rare", ("rare",))
    _add_history_candidate(app, storage, "source-light", ("light",))
    with TestClient(app) as client:
        # Base weight carries the class: allow continuing even though train is empty.
        continued = client.post('/api/training-runs', json=_request() | {
            'selected_classes': ['rare'], 'device': 'cpu',
            'base_weight_source': 'history_run', 'base_weight_ref': 'source-rare',
        })
        assert continued.status_code == 201, continued.text
        assert any('续训将沿用基础权重能力' in item for item in continued.json()['warnings'])
        manifest = json.loads((Path(continued.json()['run_directory']) / 'manifest.json').read_text(encoding='utf-8'))
        assert manifest['spec']['weight_mapping']['weight_classes'] == ['rare']
        assert any('续训将沿用基础权重能力' in item for item in manifest['spec']['warnings'])

    blocked_storage = _two_class_storage(tmp_path / 'blocked')
    blocked_app = create_app(storage_root=blocked_storage, training_engine="simulation", training_step_seconds=0.01)
    _add_history_candidate(blocked_app, blocked_storage, "source-light", ("light",))
    with TestClient(blocked_app) as client:
        blocked = client.post('/api/training-runs', json=_request() | {
            'selected_classes': ['rare'], 'device': 'cpu',
            'base_weight_source': 'history_run', 'base_weight_ref': 'source-light',
        })
        assert blocked.status_code == 409, blocked.text
        detail = blocked.json()['detail']
        assert '稀有目标' in detail
        assert '补标注后发布新版本' in detail
        assert '取消选择' in detail


def test_zero_train_instances_with_val_examples_is_warning_only(tmp_path: Path) -> None:
    storage = _two_class_storage(tmp_path, val_rare=True)
    app = create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.01)
    _add_history_candidate(app, storage, "source-light", ("light",))
    with TestClient(app) as client:
        created = client.post('/api/training-runs', json=_request() | {
            'selected_classes': ['rare'], 'device': 'cpu',
            'base_weight_source': 'history_run', 'base_weight_ref': 'source-light',
            'weight_mapping_confirmed': True,
        })
        assert created.status_code == 201, created.text
        warnings = created.json()['warnings']
        assert any('训练集无实例' in item and '验证/测试集有实例' in item for item in warnings)


def test_zero_train_instances_with_test_examples_is_warning_only(tmp_path: Path) -> None:
    storage = _two_class_storage(tmp_path, test_rare=True)
    app = create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.01)
    with TestClient(app) as client:
        created = client.post('/api/training-runs', json=_request() | {'selected_classes': ['rare'], 'device': 'cpu'})
        assert created.status_code == 201
        assert any('验证/测试集有实例' in item for item in created.json()['warnings'])


def test_upload_unknown_weight_classes_do_not_trigger_zero_instance_block(tmp_path: Path, monkeypatch) -> None:
    import importlib
    monkeypatch.setattr(importlib.import_module('yolo_factory.api.app'), 'inspect_weight_classes', lambda _: None)
    storage = _two_class_storage(tmp_path)
    app = create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.01)
    form = {key: str(value) for key, value in _request().items() if key != 'base_model'}
    form.update(base_weight_source='upload', close_mosaic='0', selected_classes='["rare"]', device='cpu', weight_mapping_confirmed='true')
    with TestClient(app) as client:
        created = client.post('/api/training-runs/upload', data=form, files={'base_model_file': ('model.pt', b'bad', 'application/octet-stream')})
        assert created.status_code == 201, created.text
        assert any('训练集无实例' in item for item in created.json()['warnings'])
        manifest = json.loads((Path(created.json()['run_directory']) / 'manifest.json').read_text(encoding='utf-8'))
        assert manifest['spec']['weight_mapping']['weight_classes'] is None


def test_weight_candidates_mapping_confirmation_and_manifest(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.01)
    repository = app.state.training_repository
    for run_id, classes, valid in [('source-good', ('light',), True), ('source-unknown', (), True), ('source-outside', ('light',), False)]:
        spec = TrainingRunSpec('source', 'detect', 'dataset-lights-1.0.0', 'yolo11n.pt', 5, 2, 640, 'cpu', selected_classes=classes)
        repository.create(spec, run_id=run_id)
        weight = (storage / 'training-runs' / run_id / 'best.pt') if valid else (tmp_path / 'outside.pt')
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(b'weights')
        repository.update_runtime(run_id, artifacts={'best_pt': str(weight)})
        with session_scope(create_registry(storage / 'registry' / 'factory.db')) as session:
            session.get(TrainingRunRecord, run_id).status = 'completed'
    _add_segment_release(storage)
    other_spec = TrainingRunSpec('other', 'segment', 'dataset-masks-1.0.0', 'yolo11n-seg.pt', 5, 2, 640, 'cpu', selected_classes=('mask',))
    repository.create(other_spec, run_id='source-other')
    other_weight = storage / 'training-runs' / 'source-other' / 'best.pt'
    other_weight.parent.mkdir(parents=True)
    other_weight.write_bytes(b'weights')
    repository.update_runtime('source-other', artifacts={'best_pt': str(other_weight)})
    with session_scope(create_registry(storage / 'registry' / 'factory.db')) as session:
        session.get(TrainingRunRecord, 'source-other').status = 'completed'
    from yolo_factory.registry.models import ModelVersionRecord
    with session_scope(create_registry(storage / 'registry' / 'factory.db')) as session:
        session.add(ModelVersionRecord(id='model-source', name='sample', version='1.0.0', task_type='detect', training_run_id='source-good', dataset_release_id='dataset-lights-1.0.0', status='candidate', gates_json='{}', config_json=json.dumps({'selected_classes': ['light'], 'class_aliases': {}, 'pt_path': str(storage / 'training-runs' / 'source-good' / 'best.pt'), 'metrics': {}})))
    with TestClient(app) as client:
        url = '/api/training-weight-candidates?dataset_release_id=dataset-lights-1.0.0'
        candidates = client.get(url)
        assert candidates.status_code == 200
        assert {item['id'] for item in candidates.json()} == {'source-good', 'source-unknown', 'model-source'}
        check = {'dataset_release_id': 'dataset-lights-1.0.0', 'base_weight_source': 'history_run', 'base_weight_ref': 'source-good', 'selected_classes': ['light']}
        assert client.post('/api/training-weight-mapping/check', json=check).json()['status'] == 'compatible'
        assert client.post('/api/training-weight-mapping/check', json=check | {'base_weight_ref': 'source-unknown'}).json()['status'] == 'needs_confirmation'
        assert client.post('/api/training-weight-mapping/check', json=check | {'base_weight_ref': 'source-outside'}).status_code == 409
        unknown = client.post('/api/training-runs', json=_request() | {'base_weight_source': 'history_run', 'base_weight_ref': 'source-unknown'})
        assert unknown.status_code == 409
        request = _request() | {'base_weight_source': 'history_run', 'base_weight_ref': 'source-good', 'selected_classes': ['light'], 'class_aliases': {'light': 'changed'}}
        blocked = client.post('/api/training-runs', json=request)
        assert blocked.status_code == 409
        assert '确认' in blocked.json()['detail']
        created = client.post('/api/training-runs', json=request | {'weight_mapping_confirmed': True})
        assert created.status_code == 201, created.text
        manifest = json.loads((Path(created.json()['run_directory']) / 'manifest.json').read_text(encoding='utf-8'))
        assert manifest['inputs']['base_model']['sha256']
        assert manifest['spec']['base_weight_source'] == 'history_run'
        assert manifest['spec']['base_weight_ref'] == 'source-good'
        assert manifest['spec']['weight_mapping_confirmed'] is True
        assert manifest['spec']['weight_mapping']['weight_classes'] == ['light']


def test_compatible_history_source_can_start_without_confirmation(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.01)
    repository = app.state.training_repository
    repository.create(TrainingRunSpec('old', 'detect', 'dataset-lights-1.0.0', 'yolo11n.pt', 5, 2, 640, 'cpu', selected_classes=('light',)), run_id='old-run')
    weight = storage / 'training-runs' / 'old-run' / 'best.pt'
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b'weights')
    repository.update_runtime('old-run', artifacts={'best_pt': str(weight)})
    with session_scope(create_registry(storage / 'registry' / 'factory.db')) as session:
        session.get(TrainingRunRecord, 'old-run').status = 'completed'
    with TestClient(app) as client:
        created = client.post('/api/training-runs', json={key: value for key, value in (_request() | {'base_weight_source': 'history_run', 'base_weight_ref': 'old-run'}).items() if key != 'base_model'})
        assert created.status_code == 201, created.text
        manifest = json.loads((Path(created.json()['run_directory']) / 'manifest.json').read_text(encoding='utf-8'))
        assert manifest['spec']['weight_mapping']['status'] == 'compatible'
        assert manifest['spec']['weight_mapping_confirmed'] is False


def test_explicit_upload_unknown_mapping_requires_confirmation(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, training_engine='simulation', training_step_seconds=0.01)
    form = {key: str(value) for key, value in _request().items() if key != 'base_model'}
    form.update(base_weight_source='upload', close_mosaic='0')
    with TestClient(app) as client:
        check = client.post('/api/training-weight-mapping/check', json={'dataset_release_id': 'dataset-lights-1.0.0', 'base_weight_source': 'upload'})
        assert check.json()['status'] == 'needs_confirmation'
        denied = client.post('/api/training-runs/upload', data=form, files={'base_model_file': ('model.pt', b'weights', 'application/octet-stream')})
        assert denied.status_code == 409
        _assert_no_training_side_effects(app, storage)
        created = client.post('/api/training-runs/upload', data=form | {'weight_mapping_confirmed': 'true'}, files={'base_model_file': ('model.pt', b'weights', 'application/octet-stream')})
        assert created.status_code == 201, created.text
        manifest = json.loads((Path(created.json()['run_directory']) / 'manifest.json').read_text(encoding='utf-8'))
        assert manifest['spec']['base_weight_source'] == 'upload'
        assert manifest['spec']['weight_mapping']['weight_classes'] is None


def test_uploaded_weight_inspection_check_and_create(tmp_path: Path, monkeypatch) -> None:
    import importlib
    api_module = importlib.import_module('yolo_factory.api.app')
    calls = []
    def inspect(path):
        calls.append(path.read_bytes())
        return ['light'] if path.read_bytes() == b'exact' else ['other'] if path.read_bytes() == b'mismatch' else None
    monkeypatch.setattr(api_module, 'inspect_weight_classes', inspect)
    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, training_engine='simulation', training_step_seconds=0.01)
    form = {'dataset_release_id': 'dataset-lights-1.0.0', 'selected_classes': '["light"]', 'class_aliases': '{}'}
    create_form = {key: str(value) for key, value in _request().items() if key != 'base_model'}
    create_form.update(base_weight_source='upload', close_mosaic='0', selected_classes='["light"]')
    with TestClient(app) as client:
        for content, expected in ((b'exact', 'compatible'), (b'mismatch', 'needs_confirmation'), (b'bad', 'needs_confirmation')):
            response = client.post('/api/training-weight-mapping/check-upload', data=form, files={'file': ('model.pt', content, 'application/octet-stream')})
            assert response.status_code == 200
            assert response.json()['status'] == expected
        denied = client.post('/api/training-runs/upload', data=create_form, files={'base_model_file': ('model.pt', b'mismatch', 'application/octet-stream')})
        assert denied.status_code == 409
        assert 'other' in denied.json()['detail']
        assert client.post('/api/training-runs/upload', data=create_form, files={'base_model_file': ('model.pt', b'bad', 'application/octet-stream')}).status_code == 409
        _assert_no_training_side_effects(app, storage)
        created = client.post('/api/training-runs/upload', data=create_form, files={'base_model_file': ('model.pt', b'exact', 'application/octet-stream')})
        assert created.status_code == 201, created.text
        manifest = json.loads((Path(created.json()['run_directory']) / 'manifest.json').read_text(encoding='utf-8'))
        assert manifest['spec']['weight_mapping']['weight_classes'] == ['light']
        assert calls.count(b'exact') == 2


def test_admin_upload_records_actor(tmp_path: Path, monkeypatch) -> None:
    import importlib
    from sqlalchemy import select
    from yolo_factory.auth.models import AuditEvent
    monkeypatch.setenv('AUTH_FORCE_PASSWORD_CHANGE', '0')
    monkeypatch.setattr(importlib.import_module('yolo_factory.api.app'), 'inspect_weight_classes', lambda _: ['light'])
    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, training_engine='simulation', training_step_seconds=0.01, auth_enabled=True)
    form = {key: str(value) for key, value in _request().items() if key != 'base_model'}
    form.update(base_weight_source='upload', close_mosaic='0', selected_classes='["light"]')
    with TestClient(app) as client:
        assert client.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'}).status_code == 200
        created = client.post('/api/training-runs/upload', data=form, files={'base_model_file': ('model.pt', b'exact', 'application/octet-stream')})
        assert created.status_code == 201, created.text
        with session_scope(app.state.registry) as session:
            event = session.scalar(select(AuditEvent).where(AuditEvent.action == 'training.create'))
            assert event is not None and event.actor_username == 'admin'


def test_mismatched_uploaded_weight_can_be_confirmed(tmp_path: Path, monkeypatch) -> None:
    import importlib
    monkeypatch.setattr(importlib.import_module('yolo_factory.api.app'), 'inspect_weight_classes', lambda _: ['other'])
    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, training_engine='simulation', training_step_seconds=0.01)
    form = {key: str(value) for key, value in _request().items() if key != 'base_model'}
    form.update(base_weight_source='upload', close_mosaic='0', weight_mapping_confirmed='true')
    with TestClient(app) as client:
        created = client.post('/api/training-runs/upload', data=form, files={'base_model_file': ('model.pt', b'mismatch', 'application/octet-stream')})
        assert created.status_code == 201, created.text
        manifest = json.loads((Path(created.json()['run_directory']) / 'manifest.json').read_text(encoding='utf-8'))
        assert manifest['spec']['weight_mapping']['weight_classes'] == ['other']


def test_upload_inspection_exception_degrades_to_confirmation(tmp_path: Path, monkeypatch) -> None:
    import importlib
    def fail(_):
        raise RuntimeError('inspection failed')
    monkeypatch.setattr(importlib.import_module('yolo_factory.api.app'), 'inspect_weight_classes', fail)
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine='simulation', training_step_seconds=0.01)) as client:
        response = client.post('/api/training-weight-mapping/check-upload', data={'dataset_release_id': 'dataset-lights-1.0.0'}, files={'file': ('model.pt', b'bad', 'application/octet-stream')})
        assert response.status_code == 200
        assert response.json()['status'] == 'needs_confirmation'
        assert response.json()['weight_classes'] is None
        form = {key: str(value) for key, value in _request().items() if key != 'base_model'}
        form.update(base_weight_source='upload', close_mosaic='0', selected_classes='["light"]')
        denied = client.post('/api/training-runs/upload', data=form, files={'base_model_file': ('model.pt', b'bad', 'application/octet-stream')})
        assert denied.status_code == 409
        created = client.post('/api/training-runs/upload', data=form | {'weight_mapping_confirmed': 'true'}, files={'base_model_file': ('model.pt', b'bad', 'application/octet-stream')})
        assert created.status_code == 201, created.text
        manifest = json.loads((Path(created.json()['run_directory']) / 'manifest.json').read_text(encoding='utf-8'))
        assert manifest['spec']['weight_mapping']['weight_classes'] is None


def test_reproduce_clones_completed_run_and_rejects_active(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation", training_step_seconds=0.05)) as client:
        original = client.post("/api/training-runs", json=_request()).json()["id"]
        assert client.post(f"/api/training-runs/{original}/reproduce").status_code == 409
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            run = client.post(f"/api/training-runs/{original}/refresh").json()
            if run["status"] == "completed":
                break
            time.sleep(0.05)
        assert run["status"] == "completed"
        clone = client.post(f"/api/training-runs/{original}/reproduce")
        assert clone.status_code == 201, clone.text
        assert clone.json()["id"] != original
        assert client.get(f"/api/training-runs/{clone.json()['id']}/reproducibility", params={"baseline": original}).status_code == 409


def test_reproducibility_endpoint_reports_matching_and_different_environment(tmp_path: Path) -> None:
    from yolo_factory.training.manifest import write_manifest

    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, training_engine="simulation")
    spec = TrainingRunSpec(name="baseline", task_type="detect", dataset_release_id="dataset-lights-1.0.0", base_model="yolo.pt", epochs=1, batch=1, image_size=320, device="cpu")
    environment = {"git_sha": "abc", "python": "3", "torch": "2", "ultralytics": "8", "platform": "test"}
    for run_id in ("left", "right"):
        app.state.training_repository.create(spec, run_id=run_id)
        directory = storage / "training-runs" / run_id
        directory.mkdir(parents=True)
        write_manifest(directory / "manifest.json", run_id, spec, engine="test", environment=environment)
        (directory / "ultralytics").mkdir()
        (directory / "ultralytics" / "results.csv").write_text("epoch,train/box_loss\n1,0.2\n", encoding="utf-8")
        with session_scope(app.state.registry) as session:
            record = session.get(TrainingRunRecord, run_id)
            record.status = "completed"
            record.run_directory = str(directory)
    with TestClient(app) as client:
        response = client.get("/api/training-runs/right/reproducibility", params={"baseline": "left"})
        assert response.status_code == 200
        assert response.json()["reproducible"] is True
        manifest_path = storage / "training-runs" / "right" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["environment"]["git_sha"] = "different"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        response = client.get("/api/training-runs/right/reproducibility", params={"baseline": "left"})
        assert response.json()["reason"] == "environment_mismatch"
        assert response.json()["reproducible"] is None
