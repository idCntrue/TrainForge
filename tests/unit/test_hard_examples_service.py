import pytest

from yolo_factory.hard_examples.service import add_example, evidence_hash, managed_source
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import HardExampleItem


def test_managed_source_rejects_escape_and_missing_file(tmp_path):
    root = tmp_path / 'storage'
    root.mkdir()
    image = root / 'image.jpg'
    image.write_bytes(b'image')
    assert managed_source(root, 'image.jpg') == (image.resolve(), 'image.jpg')
    with pytest.raises(ValueError):
        managed_source(root, '../outside.jpg')
    with pytest.raises(ValueError):
        managed_source(root, 'missing.jpg')


def test_deduplication_is_scoped_to_task_and_feedback_and_ignores_closed(tmp_path):
    registry = create_registry(tmp_path / 'registry.db')
    path = tmp_path / 'input'
    path.write_bytes(b'example')
    digest = evidence_hash(path, frame_index=None)
    assert evidence_hash(path, frame_index=1) != evidence_hash(path, frame_index=2)
    params = dict(task_id='task', source_type='inference_feedback', source_ref={},
                  media_type='image', source_path='input', frame_index=None,
                  image_sha256=digest, class_name=None, feedback_type='other',
                  note=None, actor='system')
    first, duplicate = add_example(registry, **params)
    assert not duplicate
    assert add_example(registry, **params) == (first, True)
    with session_scope(registry) as session:
        session.get(HardExampleItem, first).status = 'ignored'
    second, duplicate = add_example(registry, **params)
    assert not duplicate and second != first
    other, duplicate = add_example(registry, **{**params, 'task_id': 'other-task'})
    assert not duplicate and other != second
