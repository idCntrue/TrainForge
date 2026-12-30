import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select

from yolo_factory.api.app import create_app
from yolo_factory.auth.models import AuditEvent
from yolo_factory.registry.database import session_scope
from yolo_factory.registry.models import AnnotationExport, AnnotationImageRecord, DatasetRelease, FrameBatch, HardExampleItem, Task
from yolo_factory.hard_examples import service as hard_service


class MemoryRepo:
    def __init__(self, records):
        self.records = records

    def get_required(self, item_id):
        return self.records[item_id]


@pytest.fixture
def setup(tmp_path):
    root = tmp_path / 'storage'
    app = create_app(storage_root=root, training_engine='simulation', auth_enabled=False)
    with session_scope(app.state.registry) as session:
        session.add(Task(id='task1', display_name='Task', task_type='detect', annotation_format='yolo', classes_json='["thing"]'))
    image = root / 'input.png'
    Image.new('RGB', (24, 16), (15, 32, 48)).save(image)
    result = root / 'inference-result.json'
    result.write_text(json.dumps({'items': [{'source': str(image), 'index': 0, 'detections': [{'class_name': 'thing', 'confidence': 0.8}]}]}), encoding='utf-8')
    run = {'id': 'run1', 'model_version_id': None, 'imported_model_id': 'model1', 'mode': 'image',
           'sources': [str(image)], 'confidence': 0.25, 'status': 'completed', 'result_path': str(result)}
    app.state.inference_repository = MemoryRepo({'run1': run})
    app.state.evaluation_repository = MemoryRepo({})
    with TestClient(app) as client:
        yield client, app, root, image, run


def feedback(client, **overrides):
    payload = {'inference_run_id': 'run1', 'source_index': 0, 'task_id': 'task1', 'feedback_type': 'false_positive'}
    payload.update(overrides)
    return client.post('/api/hard-examples', json=payload)


def test_feedback_dedup_filters_thumbnail_import_and_audit(setup):
    client, app, root, _, _ = setup
    response = feedback(client)
    assert response.status_code == 201, response.text
    item_id = response.json()['id']
    assert feedback(client).json() == {'id': item_id, 'duplicate': True}
    assert feedback(client, source_index=2).status_code == 422
    rows = client.get('/api/hard-examples', params={'task_id': 'task1', 'page_size': 1}).json()
    assert rows['total'] == 1 and rows['items'][0]['created_by'] == 'system'
    assert rows['items'][0]['source_ref']['detections'][0]['confidence'] == 0.8
    assert client.get(rows['items'][0]['thumbnail_url']).headers['content-type'] == 'image/jpeg'
    imported = client.post(f'/api/hard-examples/{item_id}/import', json={})
    assert imported.status_code == 200, imported.text
    payload = imported.json()
    assert payload['status'] == 'imported'
    with session_scope(app.state.registry) as session:
        batch = session.get(FrameBatch, payload['target_batch_id'])
        assert batch.origin_type == 'hard_example'
        assert (root / batch.manifest_path).is_file()
        assert Path(session.get(AnnotationImageRecord, payload['target_frame_id']).image_path).is_file()
        assert session.scalar(select(AuditEvent).where(AuditEvent.action == 'hard_example.import')).actor_username == 'system'


def test_failed_import_bulk_ignore_restore_and_no_partial_files(setup):
    client, app, root, image, _ = setup
    item_id = feedback(client).json()['id']
    image.unlink()
    result = client.post('/api/hard-examples/bulk', json={'ids': [item_id, 'missing'], 'action': 'import'}).json()
    assert result['succeeded'] == 0 and result['failed'] == 2
    assert not (root / 'frame-batches').exists()
    with session_scope(app.state.registry) as session:
        assert session.get(HardExampleItem, item_id).status == 'pending'
    result = client.post('/api/hard-examples/bulk', json={'ids': [item_id, 'missing'], 'action': 'ignore'}).json()
    assert result['succeeded'] == 1 and result['failed'] == 1
    assert client.post('/api/hard-examples/bulk', json={'ids': [item_id], 'action': 'restore'}).json()['succeeded'] == 1
    assert client.get(f'/api/hard-examples/{item_id}/thumbnail').status_code == 404


def test_external_source_rejected_and_no_queue_record(setup):
    client, app, root, _, run = setup
    outside = root.parent / 'outside.png'
    Image.new('RGB', (24, 16)).save(outside)
    result = root / 'external.json'
    result.write_text(json.dumps({'items': [{'source': str(outside), 'detections': []}]}), encoding='utf-8')
    run.update(sources=[str(outside)], result_path=str(result))
    assert feedback(client).status_code == 409
    assert client.get('/api/hard-examples').json()['total'] == 0


def test_bulk_restore_conflicting_duplicate_is_reported(setup):
    client, app, _, _, _ = setup
    first = feedback(client).json()['id']
    assert client.post(f'/api/hard-examples/{first}/ignore', json={'reason': 'duplicate'}).status_code == 200
    second = feedback(client).json()['id']
    assert first != second
    result = client.post('/api/hard-examples/bulk', json={'ids': [first], 'action': 'restore'}).json()
    assert result['failed'] == 1 and '相同' in result['results'][0]['error']
    with session_scope(app.state.registry) as session:
        assert session.get(HardExampleItem, first).status == 'ignored'


def test_import_assigns_task_to_unassigned_example(setup):
    client, app, _, _, _ = setup
    item_id = feedback(client, task_id=None).json()['id']
    response = client.post(f'/api/hard-examples/{item_id}/import', json={'target_task_id': 'task1'})
    assert response.status_code == 200, response.text
    with session_scope(app.state.registry) as session:
        assert session.get(HardExampleItem, item_id).task_id == 'task1'


def test_video_frame_feedback_and_import(setup):
    client, app, root, _, run = setup
    video = root / 'input.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 5, (32, 24))
    if not writer.isOpened():
        pytest.skip('OpenCV video writer unavailable')
    writer.write(np.full((24, 32, 3), 20, dtype=np.uint8))
    writer.write(np.full((24, 32, 3), 180, dtype=np.uint8))
    writer.release()
    result = root / 'video-result.json'
    result.write_text(json.dumps({'items': [{'source': str(video), 'index': i, 'detections': []} for i in range(2)]}), encoding='utf-8')
    run.update(mode='video', sources=[str(video)], result_path=str(result))
    response = feedback(client, frame_index=1)
    assert response.status_code == 201, response.text
    item_id = response.json()['id']
    assert feedback(client, frame_index=2).status_code == 422
    assert client.get(f'/api/hard-examples/{item_id}/thumbnail').status_code == 200
    assert client.post(f'/api/hard-examples/{item_id}/import', json={}).json()['status'] == 'imported'


def test_mixed_video_frame_indices_use_per_source_order(setup):
    client, app, root, image, run = setup
    video = root / 'video.avi'
    video.write_bytes(b'video')
    result = root / 'mixed.json'
    result.write_text(json.dumps({'items': [
        {'index': 0, 'source': str(image), 'detections': []},
        {'index': 1, 'source': str(video), 'detections': [{'confidence': 0.1}]},
        {'index': 2, 'source': str(video), 'detections': [{'confidence': 0.9}]},
    ]}), encoding='utf-8')
    run.update(mode='mixed', sources=[str(image), str(video)], result_path=str(result))
    response = feedback(client, source_index=1, frame_index=1)
    assert response.status_code == 201, response.text
    item = client.get('/api/hard-examples').json()['items'][0]
    assert item['frame_index'] == 1
    assert item['source_ref']['detections'][0]['confidence'] == 0.9


def test_import_to_existing_yaml_manifest_and_deduplicate_by_image(setup):
    client, app, root, image, _ = setup
    first = feedback(client).json()['id']
    original = client.post(f'/api/hard-examples/{first}/import', json={}).json()
    batch_id = original['target_batch_id']
    with session_scope(app.state.registry) as session:
        batch = session.get(FrameBatch, batch_id)
        json_path = root / batch.manifest_path
        data = json.loads(json_path.read_text(encoding='utf-8'))
        yaml_path = json_path.with_suffix('.yaml')
        yaml_path.write_text(yaml.safe_dump(data), encoding='utf-8')
        batch.manifest_path = yaml_path.relative_to(root).as_posix()
    Image.new('RGB', (24, 16), (90, 20, 15)).save(image)
    next_id = feedback(client).json()['id']
    response = client.post(f'/api/hard-examples/{next_id}/import', json={'target_batch_id': batch_id})
    assert response.status_code == 200, response.text
    assert response.json()['target_batch_id'] == batch_id
    assert len(yaml.safe_load(yaml_path.read_text(encoding='utf-8'))['frames']) == 2
    duplicate_id = feedback(client, feedback_type='other').json()['id']
    response = client.post(f'/api/hard-examples/{duplicate_id}/import', json={})
    assert response.json()['status'] == 'linked'
    assert response.json()['target_frame_id'] == client.get('/api/hard-examples', params={'feedback_type': 'false_positive'}).json()['items'][0]['target_frame_id']


def test_evaluation_threshold_and_false_alarm_ingestion(setup):
    client, app, root, image, run = setup
    release_dir = root / 'release'
    release_dir.mkdir()
    target = release_dir / 'image.png'
    target.write_bytes(image.read_bytes())
    output = root / 'evaluation'
    output.mkdir()
    (output / 'threshold-errors.json').write_text(json.dumps({'images': [{'image_relpath': 'image.png', 'false_negative': 1}]}), encoding='utf-8')
    with session_scope(app.state.registry) as session:
        session.add(AnnotationExport(id='export', task_id='task1', provider_project='p', provider_version='1', zip_path='x', sha256='x'))
        session.flush()
        session.add(DatasetRelease(id='release', task_id='task1', annotation_export_id='export', version='1', release_path='release', status='ready'))
    app.state.evaluation_repository.records['eval1'] = {'id': 'eval1', 'kind': 'threshold', 'status': 'completed', 'dataset_release_id': 'release', 'output_directory': str(output)}
    response = client.post('/api/hard-examples/from-evaluation/eval1', json={})
    assert response.status_code == 201, response.text
    assert response.json()['total'] == 1
    video = root / 'video.avi'
    video.write_bytes(b'video')
    run.update(mode='video', sources=[str(video)])
    result = output / 'result.json'
    result.write_text(json.dumps({'result': {'alarm_frames': [{'frame_index': 4, 'class_name': 'thing'}]}}), encoding='utf-8')
    app.state.evaluation_repository.records['alarm'] = {'id': 'alarm', 'kind': 'false_alarm', 'status': 'completed', 'inference_run_id': 'run1', 'result_path': str(result)}
    response = client.post('/api/hard-examples/from-evaluation/alarm', json={'task_id': 'task1'})
    assert response.status_code == 201, response.text
    assert response.json()['total'] == 1


def test_existing_frame_is_linked_without_copy_and_atomic_failure(setup, monkeypatch):
    client, app, root, image, run = setup
    first = feedback(client).json()['id']
    original = client.post(f'/api/hard-examples/{first}/import', json={}).json()
    second = feedback(client, feedback_type='false_negative').json()['id']
    with session_scope(app.state.registry) as session:
        item = session.get(HardExampleItem, second)
        ref = json.loads(item.source_ref_json)
        ref['frame_id'] = original['target_frame_id']
        item.source_ref_json = json.dumps(ref)
    image.unlink()
    linked = client.post(f'/api/hard-examples/{second}/import', json={}).json()
    assert linked['status'] == 'linked' and linked['target_frame_id'] == original['target_frame_id']

    Image.new('RGB', (24, 16), (80, 40, 30)).save(image)
    third = feedback(client, feedback_type='wrong_class').json()['id']
    old_directories = set((root / 'frame-batches' / 'task1').iterdir())
    monkeypatch.setattr(hard_service.os, 'replace', lambda *args: (_ for _ in ()).throw(OSError('disk error')))
    response = client.post(f'/api/hard-examples/{third}/import', json={})
    assert response.status_code == 409
    assert set((root / 'frame-batches' / 'task1').iterdir()) == old_directories
    with session_scope(app.state.registry) as session:
        assert session.get(HardExampleItem, third).status == 'pending'


def test_link_rejects_missing_existing_frame_file(setup):
    client, app, _, _, _ = setup
    first = feedback(client).json()['id']
    original = client.post(f'/api/hard-examples/{first}/import', json={}).json()
    second = feedback(client, feedback_type='false_negative').json()['id']
    with session_scope(app.state.registry) as session:
        annotation = session.get(AnnotationImageRecord, original['target_frame_id'])
        Path(annotation.image_path).unlink()
        item = session.get(HardExampleItem, second)
        ref = json.loads(item.source_ref_json)
        ref['frame_id'] = original['target_frame_id']
        item.source_ref_json = json.dumps(ref)
    response = client.post(f'/api/hard-examples/{second}/import', json={})
    assert response.status_code == 409
    with session_scope(app.state.registry) as session:
        assert session.get(HardExampleItem, second).status == 'pending'


def test_authenticated_member_feedback_and_operator_guard(tmp_path, monkeypatch):
    monkeypatch.setenv('AUTH_FORCE_PASSWORD_CHANGE', '0')
    root = tmp_path / 'auth-storage'
    app = create_app(storage_root=root, training_engine='simulation', auth_enabled=True)
    with session_scope(app.state.registry) as session:
        session.add(Task(id='task1', display_name='Task', task_type='detect', annotation_format='yolo', classes_json='["thing"]'))
    app.state.auth.create_user(username='member', display_name='Member', password='member12345', actor=None, must_change_password=False)
    image = root / 'input.png'
    Image.new('RGB', (24, 16)).save(image)
    result = root / 'result.json'
    result.write_text(json.dumps({'items': [{'source': str(image), 'detections': []}]}), encoding='utf-8')
    app.state.inference_repository = MemoryRepo({'run1': {'id': 'run1', 'model_version_id': None, 'imported_model_id': 'model', 'mode': 'image', 'sources': [str(image)], 'confidence': 0.25, 'status': 'completed', 'result_path': str(result)}})
    with TestClient(app) as client:
        assert client.get('/api/hard-examples').status_code == 401
        assert client.post('/api/auth/login', json={'username': 'member', 'password': 'member12345'}).status_code == 200
        response = feedback(client)
        assert response.status_code == 201, response.text
        item_id = response.json()['id']
        assert client.post(f'/api/hard-examples/{item_id}/import', json={}).status_code == 403
        with session_scope(app.state.registry) as session:
            item = session.get(HardExampleItem, item_id)
            event = session.scalar(select(AuditEvent).where(AuditEvent.action == 'hard_example.create'))
            assert item.created_by == event.actor_user_id and event.actor_username == 'member'


def test_low_confidence_mining_background_dedup_and_limits(setup):
    client, app, root, image, run = setup
    video = root / 'video.avi'
    video.write_bytes(b'video-content')
    result = root / 'mixed.json'
    result.write_text(json.dumps({'items': [
        {'source': str(image), 'index': 0, 'detections': [{'confidence': .4, 'class_name': 'a'}, {'confidence': .05, 'class_name': 'a-low'}]},
        {'source': str(video), 'index': 1, 'detections': [{'confidence': .2, 'class_name': 'b'}]},
        {'source': str(video), 'index': 2, 'detections': [{'confidence': .8, 'class_name': 'c'}]},
        {'source': str(video), 'index': 3, 'detections': [{'confidence': .3, 'class_name': 'd'}]},
    ]}), encoding='utf-8')
    run.update(mode='mixed', sources=[str(image), str(video)], result_path=str(result))
    assert client.post('/api/inference-runs/run1/low-confidence-mining', json={'low': .5, 'high': .5}).status_code == 422
    assert client.post('/api/inference-runs/run1/low-confidence-mining', json={'max_items': 201}).status_code == 422
    def launch(limit=3):
        response = client.post('/api/inference-runs/run1/low-confidence-mining', json={'task_id': 'task1', 'max_items': limit})
        assert response.status_code == 202, response.text
        for _ in range(100):
            job = app.state.job_tracker.get_job(response.json()['job_id'])
            if job.status in ('completed', 'failed'):
                return job
            time.sleep(.05)
        pytest.fail('mining did not finish')
    job = launch(2)
    assert job.status == 'completed' and job.payload['created'] == 2
    first_rows = client.get('/api/hard-examples', params={'source_type': 'low_confidence'}).json()['items']
    assert {row['class_name'] for row in first_rows} == {'b', 'd'}
    assert launch().payload['created'] == 1
    rows = client.get('/api/hard-examples', params={'source_type': 'low_confidence'}).json()['items']
    assert {row['frame_index'] for row in rows} == {None, 0, 2}
    assert next(row for row in rows if row['frame_index'] is None)['class_name'] == 'a'
    assert all(row['status'] == 'pending' and row['target_frame_id'] is None for row in rows)
    assert launch().payload['duplicates'] == 3
    assert client.get(f"/api/hard-examples/{rows[0]['id']}/lineage").json()['reason'] == '尚无批次'
