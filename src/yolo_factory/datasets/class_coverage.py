from __future__ import annotations

import json
from pathlib import Path

import yaml

from yolo_factory.datasets.quality import _IMAGE_SUFFIXES, _inside, _label_path


def class_coverage(release_root: Path) -> dict:
    root = release_root.resolve()
    payload = yaml.safe_load((root / 'data.yaml').read_text(encoding='utf-8')) or {}
    raw_names = payload.get('names', [])
    names = [str(v) for _, v in sorted(raw_names.items(), key=lambda item: int(item[0]))] if isinstance(raw_names, dict) else list(raw_names)
    data_root = _inside(root, root / str(payload.get('path', '.')))
    if data_root is None:
        raise ValueError('dataset path is outside release')
    index_path = root / 'split-index.json'
    groups = None
    if index_path.is_file():
        try:
            data = json.loads(index_path.read_text(encoding='utf-8'))
            samples = data['samples']
            if not isinstance(samples, list):
                raise ValueError('invalid samples')
            groups = {(str(s['split']), str(s['image_name'])): str(s['source_group']) for s in samples if s.get('source_group') and s.get('image_name') and s.get('split')}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            groups = None
    classes = [{'class_id': i, 'class_name': name, 'splits': {}} for i, name in enumerate(names)]
    split_available = {}
    labels_available = {}
    for split in ('train', 'val', 'test'):
        refs = payload.get(split)
        refs = refs if isinstance(refs, list) else [refs] if refs else []
        images = []
        for ref in refs:
            path = _inside(root, data_root / str(ref))
            if path is None:
                raise ValueError('dataset split path is outside release')
            if path.is_dir():
                images.extend(p for p in path.rglob('*') if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES)
            elif path.is_file() and path.suffix.lower() == '.txt':
                for line in path.read_text(encoding='utf-8').splitlines():
                    image = _inside(root, data_root / line.strip())
                    if image and image.is_file() and image.suffix.lower() in _IMAGE_SUFFIXES:
                        images.append(image)
        split_available[split] = bool(refs) and all((_inside(root, data_root / str(ref)) or root / '__missing__').exists() for ref in refs)
        labels_available[split] = split_available[split] and all(_label_path(image).is_file() for image in images)
        counts = [0] * len(names)
        image_counts = [0] * len(names)
        source_groups = [set() for _ in names]
        group_complete = [groups is not None for _ in names]
        for image in set(images):
            label = _label_path(image)
            if not label.is_file():
                continue
            seen = set()
            for line in label.read_text(encoding='utf-8', errors='replace').splitlines():
                try:
                    i = int(line.split()[0])
                except (ValueError, IndexError):
                    continue
                if 0 <= i < len(names):
                    counts[i] += 1
                    seen.add(i)
            for i in seen:
                image_counts[i] += 1
                group = groups.get((split, image.name)) if groups is not None else None
                if group is None:
                    group_complete[i] = False
                else:
                    source_groups[i].add(group)
        for i, item in enumerate(classes):
            item['splits'][split] = {'instance_count': counts[i], 'image_count': image_counts[i], 'source_group_count': len(source_groups[i]) if group_complete[i] else None, 'zero_instances': counts[i] == 0}
    return {'classes': classes, 'split_available': split_available, 'labels_available': labels_available}
