from __future__ import annotations

import io
import json
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import func, select

from yolo_factory.api.app import create_app
from yolo_factory.auth.service import AuthService
from yolo_factory.migrations.task_class_examples import migrate_task_class_examples
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import AnnotationImageRecord, FrameAsset, Task, TaskClassExample

ADMIN = {"username": "admin", "password": "admin123"}
MEMBER = {"username": "annotator", "password": "annotator-pass-2026"}


def _png(color: str = "white", size: tuple[int, int] = (120, 90)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _wrong_format() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (40, 40), "red").save(buffer, format="JPEG")
    return buffer.getvalue()


def _storage(tmp_path: Path) -> Path:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json=json.dumps(["scratch", "dent"])))
        session.add(Task(id="shapes", task_type="segment", annotation_format="yolo-seg", classes_json=json.dumps(["hole"])))
    return storage


def _create(client: TestClient, task_id: str, class_key: str, *, shapes: object | None = None, caption: str | None = "示例说明", color: str = "white", filename: str = "example.png", content: bytes | None = None):
    box = [{"shape_type": "box", "points": [0.1, 0.2, 0.6, 0.7]}]
    polygon = [{"shape_type": "polygon", "points": [0.1, 0.1, 0.6, 0.1, 0.5, 0.6]}]
    payload_shapes = shapes if shapes is not None else (polygon if task_id == "shapes" else box)
    data = {"class_key": class_key, "shapes_json": json.dumps(payload_shapes)}
    if caption is not None:
        data["caption"] = caption
    files = {"file": (filename, content if content is not None else _png(color), "image/png")}
    return client.post(f"/api/tasks/{task_id}/class-examples", data=data, files=files)


def _client(tmp_path: Path, storage: Path) -> TestClient:
    return TestClient(create_app(storage_root=storage, task_config_dir=tmp_path / "task-configs", training_engine="simulation"))


def test_migration_is_reentrant(tmp_path: Path) -> None:
    database = tmp_path / "legacy.db"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE tasks (id VARCHAR(128) PRIMARY KEY, task_type VARCHAR(16) NOT NULL, annotation_format VARCHAR(32) NOT NULL, classes_json TEXT NOT NULL)")
        connection.commit()

    first = migrate_task_class_examples(database)
    second = migrate_task_class_examples(database)

    assert first.created_table is True
    assert first.created_indexes == 2
    assert second.created_table is False
    assert second.created_indexes == 0
    with sqlite3.connect(database) as connection:
        columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(task_class_examples)")}
    assert {"id", "task_id", "class_key", "storage_key", "thumb_key", "caption", "shapes_json", "sort_order", "created_at"} <= columns


def test_class_example_crud_media_and_cleanup(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    with _client(tmp_path, storage) as client:
        created = _create(client, "inspection", "scratch", caption=" 划痕示例 ")
        assert created.status_code == 201, created.text
        example = created.json()
        assert example["class_key"] == "scratch"
        assert example["caption"] == "划痕示例"
        assert example["shapes"] == [{"shape_type": "box", "points": [0.1, 0.2, 0.6, 0.7]}]
        assert example["thumbnail_url"].endswith(f"/api/task-class-examples/{example['id']}/thumbnail")

        listed = client.get("/api/tasks/inspection/class-examples")
        assert listed.status_code == 200
        assert [item["id"] for item in listed.json()] == [example["id"]]

        image = client.get(example["image_url"])
        assert image.status_code == 200
        assert image.headers["content-type"] == "image/png"
        thumb = client.get(example["thumbnail_url"])
        assert thumb.status_code == 200
        assert thumb.headers["content-type"] == "image/jpeg"
        with Image.open(io.BytesIO(thumb.content)) as opened:
            assert opened.size[0] <= 640 and opened.size[1] <= 480

        updated = client.patch(
            f"/api/tasks/inspection/class-examples/{example['id']}",
            data={
                "caption": "新说明",
                "shapes_json": json.dumps([{"shape_type": "box", "points": [0.0, 0.0, 1.0, 1.0]}]),
                "sort_order": "2",
            },
        )
        assert updated.status_code == 200, updated.text
        assert updated.json()["caption"] == "新说明"
        assert updated.json()["sort_order"] == 2
        assert updated.json()["shapes"][0]["points"] == [0.0, 0.0, 1.0, 1.0]

        replaced = client.patch(
            f"/api/tasks/inspection/class-examples/{example['id']}",
            files={"file": ("new.jpg", _wrong_format(), "image/jpeg")},
        )
        assert replaced.status_code == 200, replaced.text
        assert replaced.json()["image_url"].endswith("/image")
        assert client.get(replaced.json()["image_url"]).headers["content-type"] == "image/jpeg"
        assert len(list((storage / "task-class-examples" / "inspection").glob("*"))) == 1

        deleted = client.delete(f"/api/tasks/inspection/class-examples/{example['id']}")
        assert deleted.status_code == 204
        assert client.get("/api/tasks/inspection/class-examples").json() == []
        assert not (storage / "task-class-examples" / "inspection").exists() or not list((storage / "task-class-examples" / "inspection").glob("*"))
        assert not (storage / "thumbnails" / "task-class-examples" / f"{example['id']}.jpg").exists()
        assert client.get(replaced.json()["image_url"]).status_code == 404


def test_class_example_validation_limits_and_errors(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    with _client(tmp_path, storage) as client:
        assert client.get("/api/tasks/missing/class-examples").status_code == 404

        assert _create(client, "inspection", "unknown").status_code == 422
        assert _create(client, "inspection", "scratch", shapes=[]).status_code == 422
        assert _create(client, "inspection", "scratch", shapes=[{"shape_type": "polygon", "points": [0.1, 0.1, 0.5, 0.1, 0.5, 0.5]}]).status_code == 422
        assert _create(client, "inspection", "scratch", shapes=[{"shape_type": "box", "points": [0.1, 0.1, 0.5]}]).status_code == 422
        assert _create(client, "inspection", "scratch", shapes=[{"shape_type": "box", "points": [0.1, 0.1, 1.2, 0.5]}]).status_code == 422
        assert _create(client, "shapes", "hole", shapes=[{"shape_type": "box", "points": [0.1, 0.1, 0.5, 0.5]}]).status_code == 422
        assert _create(client, "shapes", "hole", shapes=[{"shape_type": "polygon", "points": [0.1, 0.1, 0.5, 0.5]}]).status_code == 422
        assert _create(client, "inspection", "scratch", caption="x" * 201).status_code == 422
        assert _create(client, "inspection", "scratch", filename="example.txt").status_code == 422
        assert _create(client, "inspection", "scratch", filename="example.png", content=b"").status_code == 422
        assert _create(client, "inspection", "scratch", filename="example.png", content=b"not an image").status_code == 422

        ok = _create(client, "shapes", "hole")
        assert ok.status_code == 201, ok.text
        polygon_example = ok.json()
        patched = client.patch(
            f"/api/tasks/shapes/class-examples/{polygon_example['id']}",
            data={"shapes_json": json.dumps([{"shape_type": "polygon", "points": [0.1, 0.1, 0.5, 0.1]}])},
        )
        assert patched.status_code == 422
        assert client.patch("/api/tasks/shapes/class-examples/missing", data={"caption": "x"}).status_code == 404

        for index in range(2):
            assert _create(client, "inspection", "scratch", color="red" if index else "blue").status_code == 201
        third = _create(client, "inspection", "scratch", color="green")
        assert third.status_code == 201, third.text
        fourth = _create(client, "inspection", "scratch", color="yellow")
        assert fourth.status_code == 422
        assert "at most 3" in fourth.json()["detail"]
        # A different class keeps its own quota.
        assert _create(client, "inspection", "dent", color="yellow").status_code == 201


def test_class_examples_do_not_touch_frames_and_are_removed_with_task(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    registry = create_registry(storage / "registry" / "factory.db")
    with _client(tmp_path, storage) as client:
        created = _create(client, "inspection", "dent")
        assert created.status_code == 201
        example_id = created.json()["id"]

    with session_scope(registry) as session:
        assert session.get(Task, "inspection") is not None
        assert session.get(TaskClassExample, example_id) is not None
        assert int(session.scalar(select(func.count()).select_from(FrameAsset)) or 0) == 0
        assert int(session.scalar(select(func.count()).select_from(AnnotationImageRecord)) or 0) == 0

    with _client(tmp_path, storage) as client:
        deleted = client.delete("/api/tasks/inspection")
        assert deleted.status_code == 204, deleted.text

    with session_scope(registry) as session:
        assert session.get(TaskClassExample, example_id) is None
    assert not (storage / "task-class-examples" / "inspection").exists()
    assert not (storage / "thumbnails" / "task-class-examples" / f"{example_id}.jpg").exists()


def test_class_example_permissions_with_auth_enabled(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AUTH_FORCE_PASSWORD_CHANGE", "0")
    storage = _storage(tmp_path)
    app = create_app(storage_root=storage, task_config_dir=tmp_path / "task-configs", training_engine="simulation", auth_enabled=True)
    service = AuthService(create_registry(storage / "registry" / "factory.db"))
    service.create_user(
        username=MEMBER["username"],
        display_name="Annotator",
        password=MEMBER["password"],
        actor=None,
        must_change_password=False,
    )

    anonymous = TestClient(app)
    assert anonymous.get("/api/tasks/inspection/class-examples").status_code == 401
    assert anonymous.post("/api/tasks/inspection/class-examples").status_code == 401

    member = TestClient(app)
    assert member.post("/api/auth/login", json=MEMBER).status_code == 200
    assert member.get("/api/tasks/inspection/class-examples").status_code == 200
    assert _create(member, "inspection", "scratch").status_code == 403

    admin = TestClient(app)
    assert admin.post("/api/auth/login", json=ADMIN).status_code == 200
    created = _create(admin, "inspection", "scratch")
    assert created.status_code == 201, created.text
    example_id = created.json()["id"]
    assert member.get(created.json()["thumbnail_url"]).status_code == 200
    assert member.delete(f"/api/tasks/inspection/class-examples/{example_id}").status_code == 403
    assert member.patch(f"/api/tasks/inspection/class-examples/{example_id}", data={"caption": "x"}).status_code == 403
    assert admin.delete(f"/api/tasks/inspection/class-examples/{example_id}").status_code == 204
