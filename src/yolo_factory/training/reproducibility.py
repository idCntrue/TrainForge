"""Compare the evidence from two independently completed training runs."""
from __future__ import annotations

import json
import math
from pathlib import Path

from yolo_factory.training.telemetry import COLUMN_MAP, parse_epoch_history

_ENV_KEYS = ('git_sha', 'python', 'torch', 'ultralytics', 'platform')
_SPEC_KEYS = ('task_type', 'dataset_release_id', 'base_model', 'epochs', 'batch', 'image_size', 'device', 'selected_classes', 'class_aliases', 'patience', 'optimizer', 'close_mosaic', 'augment_profile', 'augmentation', 'lr0', 'seed', 'deterministic')


def compare_runs(left: Path, right: Path) -> dict:
    manifests = [json.loads((directory / 'manifest.json').read_text(encoding='utf-8')) for directory in (left, right)]
    envs = [item.get('environment') or {} for item in manifests]
    differences = sorted({key for key in set(_ENV_KEYS) | set(envs[0]) | set(envs[1]) if (key in _ENV_KEYS and not envs[0].get(key)) or envs[0].get(key) != envs[1].get(key)})
    result = {'reproducible': None, 'environment_match': not differences, 'environment_differences': differences, 'parameter_differences': [], 'max_abs_diff': None, 'first_drift_epoch': None, 'columns': {}}
    if differences:
        result['reason'] = 'environment_mismatch'
        return result
    specs = [item.get('spec') or {} for item in manifests]
    changed = [key for key in _SPEC_KEYS if key not in specs[0] or key not in specs[1] or specs[0][key] != specs[1][key]]
    if manifests[0].get('engine') != manifests[1].get('engine'):
        changed.append('engine')
    if manifests[0].get('execution') != manifests[1].get('execution'):
        changed.append('execution')
    hashes = [((item.get('inputs') or {}).get('base_model') or {}).get('sha256') for item in manifests]
    if hashes[0] != hashes[1]:
        changed.append('base_model_sha256')
    result['parameter_differences'] = changed
    if changed:
        result['reason'] = 'parameter_mismatch'
        return result
    histories = [parse_epoch_history(directory / 'ultralytics' / 'results.csv') for directory in (left, right)]
    if not all(histories):
        raise ValueError('results.csv 缺失或没有 epoch 数据')
    rows = [{int(row['epoch']): row for row in history} for history in histories]
    if any(len(rows[i]) != len(histories[i]) for i in range(2)):
        raise ValueError('results.csv 存在重复 epoch')
    if rows[0].keys() != rows[1].keys():
        result['reason'] = 'epoch_mismatch'
        result['reproducible'] = False
        result['first_drift_epoch'] = min(rows[0].keys() ^ rows[1].keys())
        return result
    allowed = set(COLUMN_MAP.values())
    keys = {key for history in histories for row in history for key in row if key in allowed or key.startswith(('train/', 'val/', 'metrics/'))} - {'epoch', 'time', 'lr_pg0', 'lr_pg1', 'lr_pg2'}
    if not keys:
        raise ValueError('results.csv 没有可比较的训练指标')
    for key in sorted(keys):
        maximum = 0.0
        for epoch in sorted(rows[0]):
            a, b = rows[0][epoch].get(key), rows[1][epoch].get(key)
            if a is None or b is None:
                result['reason'] = 'column_mismatch'
                return result
            if not math.isfinite(float(a)) or not math.isfinite(float(b)):
                raise ValueError('results.csv 含非有限指标值')
            delta = abs(float(a) - float(b))
            maximum = max(maximum, delta)
            if delta and (result['first_drift_epoch'] is None or epoch < result['first_drift_epoch']):
                result['first_drift_epoch'] = epoch
        result['columns'][key] = maximum
    result['max_abs_diff'] = max(result['columns'].values())
    result['reproducible'] = result['first_drift_epoch'] is None
    result['reason'] = 'match' if result['reproducible'] else 'drift'
    return result
