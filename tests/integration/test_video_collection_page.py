from datetime import datetime, timedelta

from yolo_factory.api.queries import video_collection_overviews, video_collection_overviews_page
from yolo_factory.migrations.video_collection_indexes import migrate_video_collection_indexes
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import Task, VideoCollection, VideoAsset, FrameBatch, FrameAsset, AnnotationImageRecord


def test_page_stages_filters_and_migration(tmp_path):
    path = tmp_path / 'factory.db'
    registry = create_registry(path)
    names = ['empty', 'need-extract', 'need-screen', 'all-rejected', 'ready', 'annotating', 'done', 'zero']
    with session_scope(registry) as session:
        session.add(Task(id='task', display_name='My Task', task_type='detect', annotation_format='yolo', classes_json='[]'))
        session.flush()
        for i, name in enumerate(names):
            session.add(VideoCollection(id=name, task_id='task', created_at=datetime(2024, 1, 1) + timedelta(days=i)))
            session.flush()
            if name == 'empty':
                continue
            session.add(VideoAsset(id='v'+name, collection_id=name, original_name=name+'.jpg', stored_path='x', sha256='x', size_bytes=1))
            session.flush()
            if name == 'need-extract':
                continue
            session.add(FrameBatch(id='b'+name, collection_id=name, manifest_path='x'))
            session.flush()
            if name == 'zero':
                continue
            status = {'need-screen': 'candidate', 'all-rejected': 'rejected'}.get(name, 'selected')
            session.add(FrameAsset(id='f'+name, batch_id='b'+name, video_id='v'+name, stored_path='x', sha256='x', timestamp_ms=0, frame_index=0, status=status))
            session.flush()
            if name in ('annotating', 'done'):
                session.add(AnnotationImageRecord(frame_id='f'+name, task_id='task', image_path='x', width=1, height=1, status='annotated' if name == 'annotating' else 'reviewed'))
    result = video_collection_overviews_page(registry, page_size=3, sort='recent_created')
    assert result['total'] == 8
    assert [x.id for x in result['items']] == ['zero', 'done', 'annotating']
    assert result['stage_counts'] == {'empty': 1, 'need-extract': 2, 'need-screen': 1, 'ready': 1, 'annotating': 1, 'done': 1, 'all-rejected': 1}
    assert video_collection_overviews_page(registry, page=9)['items'] == []
    assert video_collection_overviews_page(registry, q='My Task')['total'] == 8
    assert video_collection_overviews_page(registry, q='zero.jpg')['total'] == 1
    assert video_collection_overviews_page(registry, task_id='missing')['total'] == 0
    for stage in result['stage_counts']:
        assert video_collection_overviews_page(registry, stage=stage)['total'] == result['stage_counts'][stage]
    assert len(video_collection_overviews(registry)) == 8
    migrate_video_collection_indexes(path)
    migrate_video_collection_indexes(path)
    import sqlite3
    with sqlite3.connect(path) as connection:
        indexes = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {'ix_frame_collection_page', 'ix_frame_video_active', 'ix_annotation_status_frame', 'ix_video_collection_name'} <= indexes


def test_page_http_contract(tmp_path):
    from fastapi.testclient import TestClient
    from yolo_factory.api.app import create_app

    with TestClient(create_app(storage_root=tmp_path / 'storage', training_engine='simulation')) as client:
        response = client.get('/api/video-collections/overview/page')
        assert response.status_code == 200
        assert response.json() == {'items': [], 'total': 0, 'page': 1, 'page_size': 12,
                                   'stage_counts': dict.fromkeys(('empty', 'need-extract', 'need-screen', 'ready', 'annotating', 'done', 'all-rejected'), 0)}
        assert client.get('/api/video-collections/overview').json() == []
        for params in ({'page': 0}, {'page_size': 101}, {'stage': 'bad'}, {'sort': 'bad'}):
            assert client.get('/api/video-collections/overview/page', params=params).status_code == 422
