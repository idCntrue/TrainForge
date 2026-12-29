import json
from pathlib import Path
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import yaml
from fastapi.testclient import TestClient

from yolo_factory.api.app import create_app
from yolo_factory.annotations.repository import AnnotationRepository
from yolo_factory.auth.models import AuditEvent
from yolo_factory.common.task_metadata import decode_task_classes, encode_task_classes
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import (
    AnnotationExport, AnnotationImageRecord, AnnotationShapeRecord, BackgroundJobRecord,
    DatasetRelease, FrameAsset, FrameBatch, ModelVersionRecord, Task, TaskClassExample,
    TrainingRunRecord, VideoAsset, VideoCollection,
)


def setup_task(tmp_path: Path, task_type: str = 'detect'):
    root = tmp_path / 'storage'
    registry = create_registry(root / 'registry/factory.db')
    configs = tmp_path / 'configs'
    configs.mkdir()
    (configs / 'comb-plate.yaml').write_text(yaml.safe_dump({'task_id': 'comb-plate', 'task_type': task_type, 'annotation_format': 'yolo-detect' if task_type == 'detect' else 'yolo-seg', 'classes': ['comb-plate'], 'class_display_names': {'comb-plate': '梳齿板'}, 'custom': 'preserve'}, allow_unicode=True), encoding='utf-8')
    with session_scope(registry) as session:
        session.add(Task(id='comb-plate', task_type=task_type, annotation_format='yolo-detect' if task_type == 'detect' else 'yolo-seg', classes_json=encode_task_classes(['comb-plate'], {'comb-plate': '梳齿板'})))
        session.add(VideoCollection(id='collection', task_id='comb-plate'))
    with session_scope(registry) as session:
        session.add(FrameBatch(id='batch', collection_id='collection', manifest_path='frame-batches/comb-plate/batch/manifest.json'))
        session.add(VideoAsset(id='video', collection_id='collection', original_name='video.mp4', stored_path='raw/video.mp4', sha256='a' * 64, size_bytes=1))
    with session_scope(registry) as session:
        session.add(FrameAsset(id='frame', batch_id='batch', video_id='video', stored_path='frame-batches/comb-plate/batch/selected/a.jpg', sha256='b' * 64, timestamp_ms=0, frame_index=0, status='selected'))
    with session_scope(registry) as session:
        session.add(AnnotationImageRecord(frame_id='frame', task_id='comb-plate', image_path=str(root / 'frame-batches/comb-plate/batch/selected/a.jpg'), width=10, height=10, status='pending'))
    client = TestClient(create_app(storage_root=root, task_config_dir=configs, training_engine='simulation', auth_enabled=False))
    return client, registry, configs


@pytest.mark.parametrize(('initial', 'target', 'expected_format'), [('detect', 'segment', 'yolo-seg'), ('segment', 'detect', 'yolo-detect')])
def test_switch_empty_annotations_and_sync_config(tmp_path, initial, target, expected_format):
    client, registry, configs = setup_task(tmp_path, initial)
    with client:
        response = client.patch('/api/tasks/comb-plate', json={'task_type': target})
        assert response.status_code == 200, response.text
        assert response.json()['task_type'] == target
        assert response.json()['classes'] == ['comb-plate']
        assert response.json()['class_display_names'] == {'comb-plate': '梳齿板'}
    with session_scope(registry) as session:
        task = session.get(Task, 'comb-plate')
        assert (task.task_type, task.annotation_format) == (target, expected_format)
        assert decode_task_classes(task.classes_json) == (['comb-plate'], {'comb-plate': '梳齿板'})
        assert session.get(AnnotationImageRecord, 'frame').status == 'pending'
        audit = session.query(AuditEvent).filter_by(action='task.update', target_id='comb-plate').order_by(AuditEvent.created_at.desc()).first()
        assert audit is not None and f'{initial} → {target}' in json.loads(audit.detail_json)['summary']
    config = yaml.safe_load((configs / 'comb-plate.yaml').read_text(encoding='utf-8'))
    assert config['task_type'] == target and config['annotation_format'] == expected_format
    assert config['custom'] == 'preserve'


def test_switch_shape_validation_and_noop(tmp_path):
    client, registry, configs = setup_task(tmp_path)
    with client:
        before = (configs / 'comb-plate.yaml').read_bytes()
        assert client.patch('/api/tasks/comb-plate', json={'task_type': 'detect'}).status_code == 200
        assert (configs / 'comb-plate.yaml').read_bytes() == before
        assert client.patch('/api/tasks/comb-plate', json={'task_type': 'pose'}).status_code == 422
        assert client.patch('/api/tasks/comb-plate', json={'task_type': 'segment'}).status_code == 200
        base = {'revision': 0, 'class_id': 0, 'class_name': 'comb-plate', 'source': 'manual'}
        rejected = client.post('/api/annotation-images/frame/shapes', json={**base, 'shape_type': 'box', 'coordinates': [0.5, 0.5, 0.2, 0.2]})
        assert rejected.status_code in (409, 422)
        accepted = client.post('/api/annotation-images/frame/shapes', json={**base, 'shape_type': 'polygon', 'coordinates': [0.1, 0.1, 0.9, 0.1, 0.9, 0.9]})
        assert accepted.status_code == 201, accepted.text
        blocked = client.patch('/api/tasks/comb-plate', json={'task_type': 'detect'})
        assert blocked.status_code == 409 and '标注形状' in blocked.json()['detail']


def test_switch_creates_missing_yaml_and_preserves_legacy_yaml_display_names(tmp_path):
    client, registry, configs = setup_task(tmp_path)
    config = configs / 'comb-plate.yaml'
    with session_scope(registry) as session:
        session.get(Task, 'comb-plate').classes_json = json.dumps(['comb-plate'])
    with client:
        assert client.patch('/api/tasks/comb-plate', json={'task_type': 'segment'}).status_code == 200
        with session_scope(registry) as session:
            assert decode_task_classes(session.get(Task, 'comb-plate').classes_json)[1] == {'comb-plate': '梳齿板'}
        config.unlink()
        assert client.patch('/api/tasks/comb-plate', json={'task_type': 'detect'}).status_code == 200
    payload = yaml.safe_load(config.read_text(encoding='utf-8'))
    assert payload['task_type'] == 'detect' and payload['class_display_names'] == {'comb-plate': '梳齿板'}


def test_switch_uses_alternate_named_task_config_for_legacy_display_names(tmp_path):
    client, registry, configs = setup_task(tmp_path)
    config = configs / 'comb-plate.yaml'
    content = yaml.safe_load(config.read_text(encoding='utf-8'))
    content.pop('custom')
    (configs / 'legacy.yaml').write_text(yaml.safe_dump(content, allow_unicode=True), encoding='utf-8')
    config.unlink()
    with session_scope(registry) as session:
        session.get(Task, 'comb-plate').classes_json = json.dumps(['comb-plate'])
    with client:
        result = client.patch('/api/tasks/comb-plate', json={'task_type': 'segment'})
        assert result.status_code == 200, result.text
        assert result.json()['class_display_names'] == {'comb-plate': '梳齿板'}
    assert yaml.safe_load(config.read_text(encoding='utf-8'))['class_display_names'] == {'comb-plate': '梳齿板'}


def test_shape_creation_and_switch_are_serialized(tmp_path, monkeypatch):
    client, registry, _ = setup_task(tmp_path)
    entered, release = threading.Event(), threading.Event()
    original = AnnotationRepository._mutable_image
    def pause_after_writer_lock(self, *args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(AnnotationRepository, '_mutable_image', pause_after_writer_lock)
    with client, ThreadPoolExecutor(max_workers=2) as pool:
        shape = pool.submit(client.post, '/api/annotation-images/frame/shapes', json={'revision': 0, 'class_id': 0, 'class_name': 'comb-plate', 'shape_type': 'box', 'coordinates': [0.5, 0.5, 0.2, 0.2], 'source': 'manual'})
        assert entered.wait(5)
        switching = pool.submit(client.patch, '/api/tasks/comb-plate', json={'task_type': 'segment'})
        release.set()
        assert shape.result(timeout=10).status_code == 201
        assert switching.result(timeout=10).status_code == 409
    with session_scope(registry) as session:
        assert session.get(Task, 'comb-plate').task_type == 'detect'


@pytest.mark.parametrize(('kind', 'message'), [('shape', '标注形状'), ('example', '示例图'), ('export', '标注导出'), ('release', '数据集版本'), ('training', '数据集版本'), ('model', '数据集版本'), ('job', '后台任务')])
def test_switch_refuses_existing_data_and_running_jobs(tmp_path, kind, message):
    client, registry, configs = setup_task(tmp_path)
    with client:
        with session_scope(registry) as session:
            if kind == 'shape':
                session.add(AnnotationShapeRecord(id='shape', frame_id='frame', class_id=0, class_name='comb-plate', shape_type='box', coordinates_json='[0.5,0.5,0.2,0.2]', source='manual', status='draft'))
            if kind == 'example':
                session.add(TaskClassExample(id='example', task_id='comb-plate', class_key='comb-plate', storage_key='example.jpg', shapes_json='[]'))
            if kind == 'job':
                session.add(BackgroundJobRecord(id='job', status='running', progress=0, message='busy'))
            if kind in {'export', 'release', 'training', 'model'}:
                session.add(AnnotationExport(id='export', task_id='comb-plate', provider_project='p', provider_version='1', zip_path='x', sha256='c' * 64))
                session.flush()
            if kind in {'release', 'training', 'model'}:
                session.add(DatasetRelease(id='release', task_id='comb-plate', annotation_export_id='export', version='1', release_path='x', status='draft'))
                session.flush()
            if kind in {'training', 'model'}:
                session.add(TrainingRunRecord(id='run', name='run', task_type='detect', dataset_release_id='release', base_model='x.pt', config_json='{}', status='completed', progress=1))
                session.flush()
            if kind == 'model':
                session.add(ModelVersionRecord(id='model', name='model', version='1', task_type='detect', training_run_id='run', dataset_release_id='release', config_json='{}', status='candidate'))
        before = (configs / 'comb-plate.yaml').read_bytes()
        response = client.patch('/api/tasks/comb-plate', json={'task_type': 'segment'})
        assert response.status_code == 409, response.text
        assert message in response.json()['detail']
        assert (configs / 'comb-plate.yaml').read_bytes() == before
        with session_scope(registry) as session:
            assert session.get(Task, 'comb-plate').task_type == 'detect'
