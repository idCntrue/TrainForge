"""Read-only lineage and conservative comparison of test metrics."""
from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import select

from yolo_factory.registry.database import session_scope
from yolo_factory.registry.models import DatasetRelease, EvaluationRunRecord, FrameAsset, HardExampleItem, InferenceRunRecord, ModelVersionRecord, TrainingRunRecord


def _json_in_root(root: Path, path: Path):
    try:
        path.resolve().relative_to(root.resolve())
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return None


def _compare(root: Path, baseline, candidate) -> dict:
    def no(reason):
        return {'comparable': False, 'reason': reason, 'baseline': None, 'new': None, 'difference': None}
    if baseline is None:
        return no('缺少可追溯的基线训练')
    if baseline.status != 'completed' or candidate.status != 'completed':
        return no('基线或新训练尚未完成')
    if baseline.dataset_release_id != candidate.dataset_release_id:
        return no('评估数据集版本不同，不能直接比较')
    try:
        first_config = json.loads(baseline.config_json)
        second_config = json.loads(candidate.config_json)
    except (AttributeError, TypeError, ValueError):
        return no('缺少评估参数，无法确认指标口径')
    if not first_config.get('image_size') or not second_config.get('image_size'):
        return no('缺少评估图片尺寸，无法确认指标口径')
    if any(first_config.get(key) != second_config.get(key) for key in ('image_size', 'selected_classes', 'class_aliases')):
        return no('评估图片尺寸或类别配置不同，不能直接比较')
    if not baseline.run_directory or not candidate.run_directory:
        return no('缺少训练结果目录')
    first = _json_in_root(root, Path(baseline.run_directory) / 'test-metrics.json')
    second = _json_in_root(root, Path(candidate.run_directory) / 'test-metrics.json')
    if not isinstance(first, dict) or not isinstance(second, dict):
        return no('缺少独立测试指标')
    if first.get('split') != 'test' or second.get('split') != 'test' or not first.get('task_type') or first.get('task_type') != second.get('task_type') or first.get('schema_version') != second.get('schema_version'):
        return no('评估指标口径不一致')
    a, b = first.get('overall'), second.get('overall')
    if not isinstance(a, dict) or not isinstance(b, dict):
        return no('缺少可比较的测试指标')
    first_classes = [x.get('class_name') for x in first.get('per_class', [])]
    second_classes = [x.get('class_name') for x in second.get('per_class', [])]
    if not first_classes or first_classes != second_classes:
        return no('评估类别或顺序不一致')
    differences = {key: b[key] - a[key] for key in a.keys() & b.keys()
                   if isinstance(a[key], (int, float)) and not isinstance(a[key], bool)
                   and isinstance(b[key], (int, float)) and not isinstance(b[key], bool)}
    if not differences:
        return no('没有可比较的数值指标')
    return {'comparable': True, 'reason': '同一数据集测试集及一致指标口径', 'baseline': a, 'new': b, 'difference': differences}


def lineage(registry, root: Path, item_id: str) -> dict:
    with session_scope(registry) as session:
        item = session.get(HardExampleItem, item_id)
        if item is None:
            raise KeyError(item_id)
        ref = json.loads(item.source_ref_json)
        evaluation = session.get(EvaluationRunRecord, ref.get('evaluation_id')) if ref.get('evaluation_id') else None
        inference_id = ref.get('inference_run_id') or (evaluation.inference_run_id if evaluation else None)
        inference = session.get(InferenceRunRecord, inference_id) if inference_id else None
        model_id = ref.get('model_version_id') or (evaluation.model_version_id if evaluation else None) or (inference.model_version_id if inference else None)
        imported_id = ref.get('imported_model_id') or (inference.imported_model_id if inference else None)
        model = session.get(ModelVersionRecord, model_id) if model_id else None
        baseline = session.get(TrainingRunRecord, model.training_run_id) if model else None
        frames = list(session.scalars(select(FrameAsset.id).where(FrameAsset.batch_id == item.target_batch_id))) if item.target_batch_id else []
        frame_set = set(frames)
        releases = list(session.scalars(select(DatasetRelease).where(DatasetRelease.status == 'published', DatasetRelease.task_id == item.task_id))) if frames and item.task_id else []
        included = []
        for release in releases:
            index = _json_in_root(root, root / release.release_path / 'split-index.json')
            if not isinstance(index, dict):
                continue
            matches = [sample for sample in index.get('samples', []) if sample.get('frame_id') in frame_set]
            if not matches:
                continue
            runs = list(session.scalars(select(TrainingRunRecord).where(TrainingRunRecord.dataset_release_id == release.id).order_by(TrainingRunRecord.created_at.desc())))
            included.append({'id': release.id, 'version': release.version, 'frames': matches,
                'training_runs': [{'id': run.id, 'name': run.name, 'status': run.status,
                    'dataset_release_id': run.dataset_release_id, 'comparison': _compare(root, baseline, run)} for run in runs]})
        return {'item_id': item.id, 'target_batch_id': item.target_batch_id, 'target_frame_id': item.target_frame_id,
                'frame_ids': frames, 'source_model_version_id': model_id,
                'source_imported_model_id': imported_id,
                'baseline_training_run_id': baseline.id if baseline else None, 'dataset_releases': included,
                'reason': None if included else ('尚无批次' if not item.target_batch_id else '尚无包含该批次帧的已发布数据集，或缺少切分索引')}
