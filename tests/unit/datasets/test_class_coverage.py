import json
from pathlib import Path

from yolo_factory.datasets.class_coverage import class_coverage


def test_class_coverage_counts_and_unknown_groups(tmp_path: Path):
    (tmp_path / 'data.yaml').write_text('names: [cat, dog]\ntrain: train/images\ntest: test/images\n', encoding='utf-8')
    for split in ('train', 'test'):
        (tmp_path / split / 'images').mkdir(parents=True)
        (tmp_path / split / 'labels').mkdir()
        (tmp_path / split / 'images' / 'a.jpg').write_bytes(b'x')
    (tmp_path / 'train' / 'labels' / 'a.txt').write_text('0 0 0 1 1\n0 0 0 1 1\n', encoding='utf-8')
    (tmp_path / 'test' / 'labels' / 'a.txt').write_text('1 0 0 1 1\n', encoding='utf-8')
    result = class_coverage(tmp_path)
    assert result['classes'][0]['splits']['train'] == {'instance_count': 2, 'image_count': 1, 'source_group_count': None, 'zero_instances': False}
    assert result['classes'][1]['splits']['train']['zero_instances']
    assert result['classes'][1]['splits']['test']['image_count'] == 1
    assert not result['split_available']['val']
    (tmp_path / 'split-index.json').write_text(json.dumps({'samples': [{'split': 'train', 'image_name': 'a.jpg', 'source_group': 'video1'}]}), encoding='utf-8')
    result = class_coverage(tmp_path)
    assert result['classes'][0]['splits']['train']['source_group_count'] == 1
    assert result['classes'][1]['splits']['test']['source_group_count'] is None


def test_missing_label_is_marked_unavailable(tmp_path: Path):
    (tmp_path / 'data.yaml').write_text('names: [cat]\ntrain: train/images\n', encoding='utf-8')
    images = tmp_path / 'train' / 'images'
    images.mkdir(parents=True)
    (images / 'a.jpg').write_bytes(b'x')
    result = class_coverage(tmp_path)
    assert not result['labels_available']['train']
    assert result['classes'][0]['splits']['train']['instance_count'] == 0
