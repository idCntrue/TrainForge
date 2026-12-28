from __future__ import annotations

import io
import json
from pathlib import Path
import sqlite3
import pytest

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import func, select

from yolo_factory.api.app import create_app
from yolo_factory.auth.service import AuthService
from yolo_factory.migrations.task_class_examples import migrate_task_class_examples
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import AnnotationExport, AnnotationImageRecord, AnnotationShapeRecord, DatasetRelease, FrameAsset, FrameBatch, Task, TaskClassExample, VideoAsset, VideoCollection
from yolo_factory.auth.models import AuditEvent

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


def _release(storage: Path, task_id: str = 'inspection', status: str = 'published') -> Path:
    registry = create_registry(storage / 'registry' / 'factory.db')
    with session_scope(registry) as session:
        session.add(AnnotationExport(id='export-test', task_id=task_id, provider_project='p', provider_version='1', zip_path='x', sha256='x'))
        session.flush()
        session.add(DatasetRelease(id='release-test', task_id=task_id, annotation_export_id='export-test', version='v1', release_path='releases/test', status=status))
    directory = storage / 'releases' / 'test' / 'train' / 'images'
    directory.mkdir(parents=True)
    (directory / 'first.png').write_bytes(_png('red'))
    (directory / 'second.png').write_bytes(_png('blue'))
    return directory


def _dataset_payload(**overrides):
    return {'release_id': 'release-test', 'image_path': 'train/images/first.png', 'class_key': 'scratch',
            'shapes_json': [{'shape_type': 'box', 'points': [0.1, 0.2, 0.6, 0.7]}], 'caption': '划痕示例', **overrides}


def _annotation(storage: Path, task_id='inspection', status='reviewed') -> Path:
    path = storage / 'annotation-source.png'
    path.write_bytes(_png('green'))
    registry = create_registry(storage / 'registry' / 'factory.db')
    with session_scope(registry) as session:
        session.add(VideoCollection(id='collection', task_id=task_id)); session.flush()
        session.add(VideoAsset(id='video', collection_id='collection', original_name='image.png', stored_path='annotation-source.png', sha256='x', size_bytes=path.stat().st_size))
        session.add(FrameBatch(id='batch', collection_id='collection', manifest_path='manifest.json')); session.flush()
        session.add(FrameAsset(id='frame', batch_id='batch', video_id='video', stored_path='annotation-source.png', sha256='x', timestamp_ms=0, frame_index=0, status='selected')); session.flush()
        session.add(AnnotationImageRecord(frame_id='frame', task_id=task_id, image_path=str(path), width=120, height=90, status=status, revision=1)); session.flush()
        values = ([('a', 'scratch', 'box', [0.5, 0.5, 0.4, 0.2], 'confirmed'), ('b', 'scratch', 'box', [0.1, 0.2, 0.4, 0.4], 'confirmed'), ('other', 'dent', 'box', [0.5, 0.5, 0.2, 0.2], 'confirmed'), ('draft', 'scratch', 'box', [0.5, 0.5, 0.1, 0.1], 'draft'), ('rejected', 'scratch', 'box', [0.5, 0.5, 0.1, 0.1], 'rejected')]
                  if task_id == 'inspection' else [('poly', 'hole', 'polygon', [0.1, 0.2, 0.8, 0.2, 0.5, 0.8], 'confirmed')])
        session.add_all([AnnotationShapeRecord(id=id_, frame_id='frame', class_id=0, class_name=class_name, shape_type=kind, coordinates_json=json.dumps(coords), source='manual', status=shape_status) for id_, class_name, kind, coords, shape_status in values])
    return path


def test_example_from_reviewed_annotation_filters_and_copies(tmp_path: Path) -> None:
    storage = _storage(tmp_path); source = _annotation(storage); original = source.read_bytes()
    with _client(tmp_path, storage) as client:
        url = '/api/tasks/inspection/class-examples/from-annotation'
        payload = {'frame_id': 'frame', 'class_key': 'scratch', 'shape_ids': ['a'], 'caption': '划痕'}
        response = client.post(url, json=payload)
        assert response.status_code == 201, response.text
        assert response.json()['shapes'] == [{'shape_type': 'box', 'points': [0.3, 0.4, 0.7, 0.6]}]
        assert source.read_bytes() == original and client.get(response.json()['image_url']).content == original
        source.unlink()
        assert client.get(response.json()['image_url']).content == original
        assert client.post(url, json=payload).status_code == 422
        with session_scope(client.app.state.registry) as session:
            event = session.scalar(select(AuditEvent).where(AuditEvent.action == 'task.class_example_from_annotation'))
            assert event and event.actor_username == 'system'


def test_annotation_example_validations_and_quota(tmp_path: Path) -> None:
    storage = _storage(tmp_path); source = _annotation(storage)
    url = '/api/tasks/inspection/class-examples/from-annotation'
    payload = {'frame_id': 'frame', 'class_key': 'scratch', 'caption': '说明'}
    with _client(tmp_path, storage) as client:
        for ids in ([], ['a', 'a'], ['draft'], ['rejected'], ['other'], ['missing']):
            assert client.post(url, json={**payload, 'shape_ids': ids}).status_code == 422
        assert client.post(url, json={**payload, 'caption': ''}).status_code == 422
        assert client.post(url, json={**payload, 'caption': 'x' * 201}).status_code == 422
        assert client.post('/api/tasks/shapes/class-examples/from-annotation', json={**payload, 'class_key': 'hole'}).status_code == 422
        with session_scope(client.app.state.registry) as session:
            session.get(AnnotationImageRecord, 'frame').status = 'annotated'
        response = client.post(url, json=payload)
        assert response.status_code == 422 and '请先审核' in response.json()['detail']
        with session_scope(client.app.state.registry) as session:
            session.get(AnnotationImageRecord, 'frame').status = 'reviewed'
            session.get(AnnotationImageRecord, 'frame').image_path = str(tmp_path / 'outside.png')
        (tmp_path / 'outside.png').write_bytes(_png())
        assert client.post(url, json=payload).status_code == 422
        with session_scope(client.app.state.registry) as session:
            session.get(AnnotationImageRecord, 'frame').image_path = str(source)
        source.write_bytes(b'broken')
        assert client.post(url, json=payload).status_code == 422
        source.write_bytes(b'x' * (5 * 1024 * 1024 + 1))
        assert client.post(url, json=payload).status_code == 422
        source.write_bytes(_png())
        for _ in range(3):
            result = client.post(url, json=payload)
            assert result.status_code == 201, result.text
            assert len(result.json()['shapes']) == 2
        assert client.post(url, json=payload).status_code == 422


def test_annotation_segment_polygon_preserved(tmp_path: Path) -> None:
    storage = _storage(tmp_path); _annotation(storage, 'shapes')
    with _client(tmp_path, storage) as client:
        result = client.post('/api/tasks/shapes/class-examples/from-annotation', json={'frame_id': 'frame', 'class_key': 'hole', 'caption': '示例'})
        assert result.status_code == 201, result.text
        assert result.json()['shapes'] == [{'shape_type': 'polygon', 'points': [0.1, 0.2, 0.8, 0.2, 0.5, 0.8]}]


def test_annotation_review_change_during_copy_is_rejected(tmp_path: Path, monkeypatch) -> None:
    storage = _storage(tmp_path); _annotation(storage)
    with _client(tmp_path, storage) as client:
        service = client.app.state.class_examples
        original_create = service.create
        def revoke_then_create(*args, **kwargs):
            with session_scope(client.app.state.registry) as session:
                image = session.get(AnnotationImageRecord, 'frame')
                image.status = 'annotated'; image.revision += 1
            return original_create(*args, **kwargs)
        monkeypatch.setattr(service, 'create', revoke_then_create)
        response = client.post('/api/tasks/inspection/class-examples/from-annotation', json={'frame_id': 'frame', 'class_key': 'scratch', 'caption': '示例'})
        assert response.status_code == 422 and '状态已变化' in response.json()['detail']
        assert client.get('/api/tasks/inspection/class-examples').json() == []


def test_dataset_example_copy_replace_and_original_unchanged(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    directory = _release(storage)
    original = (directory / 'first.png').read_bytes()
    with _client(tmp_path, storage) as client:
        response = client.post('/api/tasks/inspection/class-examples/from-dataset', json=_dataset_payload())
        assert response.status_code == 201, response.text
        example = response.json()
        assert client.get(example['image_url']).content == original
        assert (directory / 'first.png').read_bytes() == original
        registry = create_registry(storage / 'registry' / 'factory.db')
        with session_scope(registry) as session:
            row = session.get(TaskClassExample, example['id'])
            old_image, old_thumb = storage / row.storage_key, storage / row.thumb_key
        replaced = client.patch(f"/api/tasks/inspection/class-examples/{example['id']}/from-dataset", json=_dataset_payload(image_path='train/images/second.png'))
        assert replaced.status_code == 200, replaced.text
        assert client.get(example['image_url']).content == (directory / 'second.png').read_bytes()
        assert not old_image.exists() and not old_thumb.exists()
        assert client.get(example['thumbnail_url']).status_code == 200
        (directory / 'second.png').unlink()
        assert client.get(example['image_url']).status_code == 200


def test_dataset_example_validation_and_quota(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    directory = _release(storage)
    (directory / 'broken.png').write_bytes(b'not an image')
    (directory / 'oversize.png').write_bytes(b'x' * (5 * 1024 * 1024 + 1))
    (directory / 'wrong.txt').write_bytes(_png())
    with _client(tmp_path, storage) as client:
        url = '/api/tasks/inspection/class-examples/from-dataset'
        for path in ['../outside.png', 'bad\u0000.png', str((directory / 'first.png').resolve()), 'train/images/missing.png', 'train/images/broken.png', 'train/images/oversize.png', 'train/images/wrong.txt']:
            assert client.post(url, json=_dataset_payload(image_path=path)).status_code == 422
        invalid_shapes = client.post(url, json=_dataset_payload(shapes_json=[]))
        assert invalid_shapes.status_code == 422 and '轮廓' in invalid_shapes.json()['detail']
        assert client.post(url, json=_dataset_payload(caption='')).status_code == 422
        assert client.post('/api/tasks/shapes/class-examples/from-dataset', json=_dataset_payload(class_key='hole')).status_code == 422
        for _ in range(3):
            assert client.post(url, json=_dataset_payload()).status_code == 201
        quota = client.post(url, json=_dataset_payload())
        assert quota.status_code == 422 and '最多' in quota.json()['detail']


def test_dataset_example_rejects_escaping_symlink(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    directory = _release(storage)
    outside = storage / 'outside.png'
    outside.write_bytes(_png())
    link = directory / 'link.png'
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip('当前系统不允许创建符号链接')
    with _client(tmp_path, storage) as client:
        response = client.post('/api/tasks/inspection/class-examples/from-dataset', json=_dataset_payload(image_path='train/images/link.png'))
        assert response.status_code == 422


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
    assert member.post('/api/tasks/inspection/class-examples/from-dataset', json=_dataset_payload()).status_code == 403
    assert member.post('/api/tasks/inspection/class-examples/from-annotation', json={'frame_id': 'frame', 'class_key': 'scratch', 'caption': '说明'}).status_code == 403
    assert member.patch('/api/tasks/inspection/class-examples/any/from-dataset', json=_dataset_payload()).status_code == 403

    admin = TestClient(app)
    assert admin.post("/api/auth/login", json=ADMIN).status_code == 200
    created = _create(admin, "inspection", "scratch")
    assert created.status_code == 201, created.text
    example_id = created.json()["id"]
    assert member.get(created.json()["thumbnail_url"]).status_code == 200
    assert member.delete(f"/api/tasks/inspection/class-examples/{example_id}").status_code == 403
    assert member.patch(f"/api/tasks/inspection/class-examples/{example_id}", data={"caption": "x"}).status_code == 403
    assert admin.delete(f"/api/tasks/inspection/class-examples/{example_id}").status_code == 204
