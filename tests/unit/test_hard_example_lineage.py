import json
from types import SimpleNamespace

from yolo_factory.hard_examples.lineage import _compare


def test_metrics_comparison_requires_same_release_and_compatible_test(tmp_path):
    first, second = tmp_path / 'a', tmp_path / 'b'
    first.mkdir()
    second.mkdir()
    data = {'schema_version': 1, 'split': 'test', 'task_type': 'detect',
            'overall': {'map50': .4}, 'per_class': [{'class_name': 'x'}]}
    (first / 'test-metrics.json').write_text(json.dumps(data), encoding='utf-8')
    data['overall']['map50'] = .6
    (second / 'test-metrics.json').write_text(json.dumps(data), encoding='utf-8')
    config = json.dumps({'image_size': 640, 'selected_classes': ['x'], 'class_aliases': {}})
    a = SimpleNamespace(status='completed', dataset_release_id='release', run_directory=str(first), config_json=config)
    b = SimpleNamespace(status='completed', dataset_release_id='release', run_directory=str(second), config_json=config)
    result = _compare(tmp_path, a, b)
    assert result['comparable'] and abs(result['difference']['map50'] - .2) < 1e-8
    b.dataset_release_id = 'other'
    assert not _compare(tmp_path, a, b)['comparable']
    b.dataset_release_id = 'release'
    b.status = 'running'
    assert not _compare(tmp_path, a, b)['comparable']
    assert not _compare(tmp_path, None, b)['comparable']
