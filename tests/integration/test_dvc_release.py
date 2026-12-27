from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.unit.datasets.test_release import RecordingDvc, _arrange
from yolo_factory.api.app import create_app
from yolo_factory.datasets.release import release_dataset
from yolo_factory.registry.database import session_scope
from yolo_factory.registry.models import DatasetRelease


class FailingDvc(RecordingDvc):
    def add(self, path: Path) -> None:
        super().add(path)
        raise RuntimeError("DVC unavailable")


def test_dataset_release_rejects_overlapping_heavy_operation(tmp_path: Path) -> None:
    app = create_app(storage_root=tmp_path / "storage", training_engine="simulation")
    with TestClient(app) as client:
        with app.state.heavy_operation_guard.acquire("training-start"):
            response = client.post("/api/dataset-releases", json={
                "task_id": "lights",
                "annotation_import_id": "annotation-lights-1",
                "display_name": "Lights",
                "version": "1.0.0",
            })

    assert response.status_code == 409
    assert "heavy operation already active: training-start" in response.json()["detail"]


def test_dataset_release_records_creator_publisher_and_audit(tmp_path: Path, monkeypatch) -> None:
    import json
    import yaml
    from sqlalchemy import select
    from yolo_factory.auth.models import AuditEvent
    from yolo_factory.registry.models import AnnotationExport, Task
    import yolo_factory.integrations.dvc as dvc_module

    task, _, storage = _arrange(tmp_path)
    configs = tmp_path / 'configs'
    configs.mkdir()
    (configs / 'lights.yaml').write_text(yaml.safe_dump(task.model_dump()), encoding='utf-8')
    monkeypatch.setattr(dvc_module, 'DvcAdapter', lambda _root: RecordingDvc())
    app = create_app(storage_root=storage, task_config_dir=configs, training_engine='simulation')
    with session_scope(app.state.registry) as session:
        session.add(Task(id='lights', task_type='detect', annotation_format='yolo-detect', classes_json=json.dumps(['red'])))
    with session_scope(app.state.registry) as session:
        session.add(AnnotationExport(id='annotation-lights-rf-1', task_id='lights', provider_project='rf', provider_version='1', zip_path='annotation-exports/lights/rf/1/original.zip', sha256='a' * 64))
    with TestClient(app) as client:
        response = client.post('/api/dataset-releases', json={'task_id': 'lights', 'annotation_import_id': 'annotation-lights-rf-1', 'display_name': 'Lights', 'version': '1.0.0'})
        assert response.status_code == 200, response.text
        release_id = response.json()['release_id']
        with session_scope(app.state.registry) as session:
            release = session.get(DatasetRelease, release_id)
            assert release.created_by == release.updated_by == release.published_by == 'system'
            assert session.scalar(select(AuditEvent).where(AuditEvent.action == 'dataset.publish', AuditEvent.target_id == release_id)) is not None
            # Simulate a legacy failed publication with unknown original creator.
            release.created_by = None
            release.published_by = None
            release.status = 'dvc_failed'
        retry = client.post('/api/dataset-releases', json={'task_id': 'lights', 'annotation_import_id': 'annotation-lights-rf-1', 'display_name': 'Lights', 'version': '1.0.0'})
        assert retry.status_code == 200, retry.text
        with session_scope(app.state.registry) as session:
            release = session.get(DatasetRelease, release_id)
            assert release.created_by is None
            assert release.published_by == 'system'


def test_dvc_failure_preserves_release_and_can_resume(tmp_path: Path) -> None:
    task, registry, storage = _arrange(tmp_path)
    with pytest.raises(RuntimeError, match="DVC unavailable"):
        release_dataset(
            task,
            "annotation-lights-rf-1",
            "1.0.0",
            storage,
            registry,
            FailingDvc(),
            display_name="电梯灯数据集",
        )
    release_path = storage / "dataset-releases" / "lights" / "dataset-v1.0.0"
    assert release_path.exists()
    with session_scope(registry) as session:
        release = session.get(DatasetRelease, "dataset-lights-1.0.0")
        assert release.status == "dvc_failed"

    dvc = RecordingDvc()
    result = release_dataset(
        task,
        "annotation-lights-rf-1",
        "1.0.0",
        storage,
        registry,
        dvc,
        display_name="电梯灯数据集",
    )
    assert result.status == "published"
    assert dvc.paths == [release_path]


def test_failed_publication_preserves_creator_and_audits_failure(tmp_path: Path, monkeypatch) -> None:
    import json
    import yaml
    from sqlalchemy import select
    from yolo_factory.auth.models import AuditEvent
    from yolo_factory.registry.models import AnnotationExport, Task
    import yolo_factory.integrations.dvc as dvc_module

    task, _, storage = _arrange(tmp_path)
    configs = tmp_path / 'configs'
    configs.mkdir()
    (configs / 'lights.yaml').write_text(yaml.safe_dump(task.model_dump()), encoding='utf-8')
    monkeypatch.setattr(dvc_module, 'DvcAdapter', lambda _root: FailingDvc())
    app = create_app(storage_root=storage, task_config_dir=configs, training_engine='simulation')
    with session_scope(app.state.registry) as session:
        session.add(Task(id='lights', task_type='detect', annotation_format='yolo-detect', classes_json=json.dumps(['red'])))
    with session_scope(app.state.registry) as session:
        session.add(AnnotationExport(id='annotation-lights-rf-1', task_id='lights', provider_project='rf', provider_version='1', zip_path='annotation-exports/lights/rf/1/original.zip', sha256='a' * 64))
    with TestClient(app, raise_server_exceptions=False) as client:
        result = client.post('/api/dataset-releases', json={'task_id': 'lights', 'annotation_import_id': 'annotation-lights-rf-1', 'display_name': 'Lights', 'version': '1.0.0'})
        assert result.status_code == 500
        with session_scope(app.state.registry) as session:
            record = session.get(DatasetRelease, 'dataset-lights-1.0.0')
            assert record.status == 'dvc_failed'
            assert record.created_by == record.updated_by == 'system'
            assert record.published_by is None
            assert session.scalar(select(AuditEvent).where(AuditEvent.action == 'dataset.publish_failed', AuditEvent.target_id == record.id)) is not None
