import json
from pathlib import Path

from fastapi.testclient import TestClient

from yolo_factory.api.app import create_app
from yolo_factory.common.operation_guard import LANE_IO
from yolo_factory.config.loader import load_task_config
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import (
    AnnotationExport,
    DatasetRelease,
    Task,
    VideoAsset,
    VideoCollection,
)


def _client(tmp_path: Path) -> tuple[TestClient, Path]:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    video_path = storage / "raw-videos" / "lights" / "batch-1" / "videos" / "sample.mp4"
    video_path.parent.mkdir(parents=True)
    video_path.write_bytes(b"video-bytes")
    release_path = storage / "dataset-releases" / "lights" / "dataset-v1.0.0"
    release_path.mkdir(parents=True)

    with session_scope(registry) as session:
        session.add(
            Task(
                id="lights",
                task_type="detect",
                annotation_format="yolo-detect",
                classes_json=json.dumps(["red", "green"]),
            )
        )
    with session_scope(registry) as session:
        session.add(VideoCollection(id="batch-1", task_id="lights"))
        session.add(
            AnnotationExport(
                id="annotation-lights-rf-1",
                task_id="lights",
                provider_project="rf-lights",
                provider_version="1",
                zip_path="annotation-exports/lights/rf/1/original.zip",
                sha256="a" * 64,
            )
        )
    with session_scope(registry) as session:
        session.add(
            VideoAsset(
                id="video-lights-001",
                collection_id="batch-1",
                original_name="sample.mp4",
                stored_path=video_path.relative_to(storage).as_posix(),
                sha256="b" * 64,
                size_bytes=11,
            )
        )
        session.add(
            DatasetRelease(
                id="dataset-lights-1.0.0",
                task_id="lights",
                annotation_export_id="annotation-lights-rf-1",
                version="1.0.0",
                release_path=release_path.relative_to(storage).as_posix(),
                status="published",
            )
        )
    return TestClient(create_app(storage_root=storage)), storage


def test_dashboard_exposes_workflow_summary(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    response = client.get("/api/dashboard")
    assert response.status_code == 200
    assert response.json() == {
        "annotation_exports": 1,
        "dataset_releases": 1,
        "frame_batches": 0,
        "tasks": 1,
        "video_assets": 1,
        "video_collections": 1,
    }


def test_workspace_overview_returns_the_shell_payload_in_one_request(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    response = client.get("/api/workspace-overview")

    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["dataset_releases"] == 1
    assert [task["id"] for task in body["tasks"]] == ["lights"]
    assert body["collections"]["total"] == 1
    assert [item["id"] for item in body["collections"]["items"]] == ["batch-1"]
    assert body["releases"]["total"] == 1
    assert [item["id"] for item in body["releases"]["items"]] == ["dataset-lights-1.0.0"]
    assert body["training_runs"] == {"items": [], "total": 0, "limit": 50}
    assert body["models"] == {"items": [], "total": 0, "limit": 100}
    assert body["inference_runs"] == {"items": [], "total": 0, "limit": 50}
    assert body["health"]["status"] == "ok"


def test_workspace_overview_bounds_each_list(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    body = client.get("/api/workspace-overview?release_limit=1&collection_limit=1").json()
    assert body["releases"]["limit"] == 1
    assert body["collections"]["limit"] == 1
    assert len(body["releases"]["items"]) == 1
    assert body["releases"]["total"] == 1


def test_dataset_release_list_honours_limit_and_offset(tmp_path: Path) -> None:
    client, storage = _client(tmp_path)
    registry = create_registry(storage / "registry" / "factory.db")
    for index in (2, 3):
        release_dir = storage / "dataset-releases" / "lights" / f"dataset-v1.0.{index}"
        release_dir.mkdir(parents=True)
        with session_scope(registry) as session:
            session.add(
                DatasetRelease(
                    id=f"dataset-lights-1.0.{index}",
                    task_id="lights",
                    annotation_export_id="annotation-lights-rf-1",
                    version=f"1.0.{index}",
                    release_path=release_dir.relative_to(storage).as_posix(),
                    status="published",
                )
            )

    everything = client.get("/api/dataset-releases").json()
    first_page = client.get("/api/dataset-releases?limit=2&offset=0").json()
    second_page = client.get("/api/dataset-releases?limit=2&offset=2").json()

    assert len(everything) == 3
    assert len(first_page) == 2
    assert len(second_page) == 1
    assert {row["id"] for row in first_page + second_page} == {row["id"] for row in everything}


def test_video_collection_list_honours_limit_and_offset(tmp_path: Path) -> None:
    client, storage = _client(tmp_path)
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(VideoCollection(id="batch-2", task_id="lights"))

    assert len(client.get("/api/video-collections").json()) == 2
    first = client.get("/api/video-collections?limit=1&offset=0").json()
    second = client.get("/api/video-collections?limit=1&offset=1").json()
    beyond = client.get("/api/video-collections?limit=1&offset=2").json()
    assert len(first) == 1 and len(second) == 1
    assert {first[0]["id"], second[0]["id"]} == {"batch-1", "batch-2"}
    assert beyond == []


def test_cors_uses_configured_origins_without_credentials(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setenv(
        "CORS_ALLOWED_ORIGINS",
        "https://factory.example.com, http://localhost:5173",
    )
    app = create_app(storage_root=tmp_path / "storage", training_engine="simulation")
    with TestClient(app) as client:
        allowed = client.options("/api/health", headers={
            "Origin": "https://factory.example.com",
            "Access-Control-Request-Method": "GET",
        })
        rejected = client.options("/api/health", headers={
            "Origin": "https://untrusted.example.com",
            "Access-Control-Request-Method": "GET",
        })

    assert allowed.headers["access-control-allow-origin"] == "https://factory.example.com"
    assert "access-control-allow-credentials" not in allowed.headers
    assert "access-control-allow-origin" not in rejected.headers


def test_testclient_uses_lifespan_without_on_event_handlers(tmp_path: Path) -> None:
    app = create_app(storage_root=tmp_path / "storage", training_engine="simulation")

    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert app.state.lifecycle.running is True

    assert app.state.lifecycle.running is False
    assert not app.router.on_startup
    assert not app.router.on_shutdown


def test_detailed_health_exposes_injected_operational_snapshot(tmp_path: Path) -> None:
    class Collector:
        def collect(self):
            return {"active_work": {"training": 1, "inference": 1, "background_jobs": 0, "heavy_operation": "model-gates"}}

    app = create_app(
        storage_root=tmp_path / "storage",
        training_engine="simulation",
        operational_health_collector=Collector(),
    )

    with TestClient(app) as client:
        response = client.get("/api/health/details")

    assert response.status_code == 200
    assert response.json()["active_work"] == {
        "training": 1, "inference": 1, "background_jobs": 0, "heavy_operation": "model-gates",
    }


def test_creates_and_lists_verified_database_backups(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    app = create_app(storage_root=storage, training_engine="simulation")

    with TestClient(app) as client:
        created = client.post("/api/operations/database-backups")
        listed = client.get("/api/operations/database-backups")

    assert created.status_code == 201
    assert created.json()["integrity_check"] == "ok"
    assert created.json()["relative_path"].startswith("registry/backups/factory.backup-")
    assert created.json()["relative_path"].endswith(".db")
    assert listed.status_code == 200
    assert listed.json() == [created.json()]


def test_database_backup_runs_beside_a_locked_compute_operation(tmp_path: Path) -> None:
    app = create_app(storage_root=tmp_path / "storage", training_engine="simulation")

    with TestClient(app) as client, app.state.heavy_operation_guard.acquire("model-gates"):
        response = client.post("/api/operations/database-backups")

    assert response.status_code == 201
    assert response.json()["integrity_check"] == "ok"


def test_database_backup_takes_turns_with_other_io_operations(tmp_path: Path) -> None:
    app = create_app(storage_root=tmp_path / "storage", training_engine="simulation")

    with TestClient(app) as client, app.state.heavy_operation_guard.acquire(
        "training-resource-cleanup", lane=LANE_IO
    ):
        response = client.post("/api/operations/database-backups")

    assert response.status_code == 409
    assert "training-resource-cleanup" in response.json()["detail"]


def test_lists_tasks_collections_and_releases(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    assert client.get("/api/tasks").json() == [
        {
            "annotation_format": "yolo-detect",
            "class_display_names": {},
            "classes": ["red", "green"],
            "created_at": client.get("/api/tasks").json()[0]["created_at"],
            "display_name": None,
            "id": "lights",
            "task_type": "detect",
        }
    ]
    collections = client.get("/api/video-collections").json()
    assert collections[0]["asset_count"] == 1
    assert collections[0]["total_size_bytes"] == 11
    releases = client.get("/api/dataset-releases").json()
    assert releases[0]["display_name"] == "lights"
    assert releases[0]["version"] == "1.0.0"
    assert releases[0]["status"] == "published"


def test_creates_task_and_persists_loadable_config(tmp_path: Path) -> None:
    config_dir = tmp_path / "task-configs"
    client = TestClient(create_app(storage_root=tmp_path / "storage", task_config_dir=config_dir))

    response = client.post("/api/tasks", json={
        "id": "surface-defects",
        "task_type": "segment",
        "classes": ["scratch", "dent"],
        "class_display_names": {"scratch": "划痕", "dent": "凹痕"},
    })

    assert response.status_code == 201
    assert response.json()["annotation_format"] == "yolo-seg"
    assert response.json()["classes"] == ["scratch", "dent"]
    assert response.json()["class_display_names"] == {"scratch": "划痕", "dent": "凹痕"}
    config = load_task_config(config_dir / "surface-defects.yaml")
    assert config.task_id == "surface-defects"
    assert config.task_type == "segment"
    listed = client.get("/api/tasks").json()[0]
    assert listed["id"] == "surface-defects"
    assert listed["class_display_names"] == {"scratch": "划痕", "dent": "凹痕"}


def test_task_name_is_separate_from_the_system_identifier(tmp_path: Path) -> None:
    config_dir = tmp_path / "task-configs"
    client = TestClient(create_app(storage_root=tmp_path / "storage", task_config_dir=config_dir))

    created = client.post("/api/tasks", json={
        "id": "surface-defects",
        "display_name": "  表面缺陷检测  ",
        "task_type": "detect",
        "classes": ["scratch"],
    })

    assert created.status_code == 201
    assert created.json()["id"] == "surface-defects"
    assert created.json()["display_name"] == "表面缺陷检测"
    config = load_task_config(config_dir / "surface-defects.yaml")
    assert config.task_id == "surface-defects"
    assert config.display_name == "表面缺陷检测"

    renamed = client.patch("/api/tasks/surface-defects", json={"display_name": "钢板表面缺陷"})
    assert renamed.status_code == 200
    assert renamed.json()["display_name"] == "钢板表面缺陷"
    assert renamed.json()["id"] == "surface-defects"

    # An empty string clears the name; the UI then falls back to the identifier.
    cleared = client.patch("/api/tasks/surface-defects", json={"display_name": ""})
    assert cleared.status_code == 200
    assert cleared.json()["display_name"] is None
    assert client.get("/api/tasks").json()[0]["display_name"] is None


def test_task_config_directory_can_come_from_environment(tmp_path: Path, monkeypatch) -> None:
    config_dir = tmp_path / "persistent-task-configs"
    monkeypatch.setenv("YOLO_FACTORY_TASK_CONFIG_DIR", str(config_dir))
    client = TestClient(create_app(storage_root=tmp_path / "storage"))

    response = client.post("/api/tasks", json={
        "id": "cloud-defects",
        "task_type": "detect",
        "classes": ["scratch"],
    })

    assert response.status_code == 201
    assert load_task_config(config_dir / "cloud-defects.yaml").task_id == "cloud-defects"


def test_rejects_duplicate_task_id(tmp_path: Path) -> None:
    client = TestClient(create_app(storage_root=tmp_path / "storage", task_config_dir=tmp_path / "task-configs"))
    payload = {"id": "defects", "task_type": "detect", "classes": ["scratch"]}
    assert client.post("/api/tasks", json=payload).status_code == 201
    response = client.post("/api/tasks", json=payload)
    assert response.status_code == 409


def test_updates_existing_task_display_names_without_changing_classes(tmp_path: Path) -> None:
    config_dir = tmp_path / "task-configs"
    client = TestClient(create_app(storage_root=tmp_path / "storage", task_config_dir=config_dir))
    assert client.post("/api/tasks", json={
        "id": "elevator-signs",
        "task_type": "segment",
        "classes": ["elevator-id-tag", "entry-landing-indicator-light"],
    }).status_code == 201

    response = client.patch("/api/tasks/elevator-signs", json={
        "class_display_names": {
            "elevator-id-tag": "电梯编号标签",
            "entry-landing-indicator-light": "入口楼层指示灯",
        }
    })

    assert response.status_code == 200
    assert response.json()["classes"] == ["elevator-id-tag", "entry-landing-indicator-light"]
    assert response.json()["class_display_names"] == {
        "elevator-id-tag": "电梯编号标签",
        "entry-landing-indicator-light": "入口楼层指示灯",
    }
    assert load_task_config(config_dir / "elevator-signs.yaml").class_display_names == response.json()["class_display_names"]


def test_task_display_name_update_can_clear_mapping_and_rejects_unknown_class(tmp_path: Path) -> None:
    client = TestClient(create_app(storage_root=tmp_path / "storage", task_config_dir=tmp_path / "task-configs"))
    assert client.post("/api/tasks", json={
        "id": "defects",
        "task_type": "detect",
        "classes": ["scratch"],
        "class_display_names": {"scratch": "划痕"},
    }).status_code == 201

    cleared = client.patch("/api/tasks/defects", json={"class_display_names": {"scratch": ""}})
    rejected = client.patch("/api/tasks/defects", json={"class_display_names": {"dent": "凹痕"}})

    assert cleared.status_code == 200
    assert cleared.json()["class_display_names"] == {}
    assert rejected.status_code == 422
    assert client.get("/api/tasks").json()[0]["classes"] == ["scratch"]


def test_streams_only_registered_video_assets(tmp_path: Path) -> None:
    client, storage = _client(tmp_path)
    response = client.get("/api/video-assets/video-lights-001/content")
    assert response.status_code == 200
    assert response.content == b"video-bytes"
    assert client.get("/api/video-assets/unknown/content").status_code == 404
    (storage.parent / "secret.txt").write_text("secret", encoding="utf-8")
    assert client.get("/api/video-assets/../../secret/content").status_code == 404


def test_append_task_classes_and_reject_invalid_batch(tmp_path: Path) -> None:
    from yolo_factory.common.task_metadata import decode_task_classes

    config_dir = tmp_path / "task-configs"
    storage = tmp_path / "storage"
    client = TestClient(create_app(storage_root=storage, task_config_dir=config_dir))
    assert client.post("/api/tasks", json={"id": "defects", "task_type": "detect",
        "classes": ["scratch", "dent"], "class_display_names": {"scratch": "Scratch"}}).status_code == 201
    response = client.patch("/api/tasks/defects", json={"display_name": "Surface",
        "class_display_names": {"scratch": "Scratch revised"},
        "append_classes": [{"name": " rust ", "display_name": " Rust "}, {"name": "chip"}]})
    assert response.status_code == 200
    assert response.json()["classes"] == ["scratch", "dent", "rust", "chip"]
    assert response.json()["classes"].index("rust") == 2
    assert response.json()["class_display_names"] == {"scratch": "Scratch revised", "rust": "Rust"}
    config = load_task_config(config_dir / "defects.yaml")
    assert config.classes == response.json()["classes"]
    assert config.class_display_names == response.json()["class_display_names"]
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        assert decode_task_classes(session.get(Task, "defects").classes_json) == (config.classes, config.class_display_names)
    original = (config_dir / "defects.yaml").read_bytes()
    for entries in ([{"name": ""}], [{"name": "  "}], [{"name": "SCRATCH"}],
                    [{"name": "new"}, {"name": "NEW"}], [{"name": "new"}, {"name": "dent"}]):
        rejected = client.patch("/api/tasks/defects", json={"display_name": "changed", "append_classes": entries})
        assert rejected.status_code == 422
        assert (config_dir / "defects.yaml").read_bytes() == original
        assert client.get("/api/tasks").json()[0] == response.json()
    assert client.patch("/api/tasks/missing", json={"append_classes": [{"name": "new"}]}).status_code == 404


def test_task_lists_merge_missing_class_names_from_yaml_and_ignore_bad_configs(tmp_path: Path) -> None:
    from yolo_factory.common.task_metadata import encode_task_classes

    storage = tmp_path / "storage"
    configs = tmp_path / "configs"
    configs.mkdir()
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add_all([
            Task(id="legacy", task_type="detect", annotation_format="yolo-detect", classes_json=json.dumps(["red", "green"])),
            Task(id="partial", task_type="detect", annotation_format="yolo-detect", classes_json=encode_task_classes(["red", "green"], {"red": "数据库红"})),
            Task(id="bad", task_type="detect", annotation_format="yolo-detect", classes_json=json.dumps(["red"])),
        ])
    for task_id in ("legacy", "partial"):
        (configs / f"{task_id}.yaml").write_text(
            f"task_id: {task_id}\ntask_type: detect\nannotation_format: yolo-detect\nclasses: [red, green]\nclass_display_names:\n  red: 配置红\n  green: 配置绿\n",
            encoding="utf-8",
        )
    (configs / "bad.yaml").write_text("classes: [", encoding="utf-8")
    client = TestClient(create_app(storage_root=storage, task_config_dir=configs))
    for endpoint in ("/api/tasks", "/api/tasks/overview"):
        response = client.get(endpoint)
        assert response.status_code == 200
        tasks = {item["id"]: item for item in response.json()}
        assert tasks["legacy"]["class_display_names"] == {"red": "配置红", "green": "配置绿"}
        assert tasks["partial"]["class_display_names"] == {"red": "数据库红", "green": "配置绿"}
        assert tasks["bad"]["class_display_names"] == {}
    with session_scope(registry) as session:
        assert json.loads(session.get(Task, "legacy").classes_json) == ["red", "green"]
