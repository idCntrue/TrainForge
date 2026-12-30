"""Best-effort audit of successful business mutations, without request payloads."""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone

from fastapi import HTTPException, Request
from fastapi.routing import APIRoute

from yolo_factory.auth.models import AuditEvent
from yolo_factory.registry.database import session_scope
from yolo_factory.registry.models import DatasetRelease, InferenceRunRecord, ModelVersionRecord, Task, TrainingRunRecord

log = logging.getLogger(__name__)

# Method and route templates are an explicit allow-list. Never persist bodies,
# filenames, cookies, request headers, tokens, annotations, or error messages.
ROUTES = {
    ('POST', '/api/tasks/{task_id}/class-examples/from-annotation'): ('task.class_example_from_annotation', 'task', '从已审核标注添加类别示例图'),
    ('POST', '/api/tasks/{task_id}/class-examples/from-dataset'): ('task.class_example_from_dataset', 'task', '从数据集添加类别示例图'),
    ('PATCH', '/api/tasks/{task_id}/class-examples/{example_id}/from-dataset'): ('task.class_example_from_dataset', 'task', '从数据集替换类别示例图'),
    ('POST', '/api/inference-runs/{run_id}/low-confidence-mining'): ('hard_example.mining', 'inference_run', '挖掘低置信难例'),
    ('POST', '/api/hard-examples'): ('hard_example.create', 'hard_example', '创建难例'),
    ('POST', '/api/hard-examples/from-evaluation/{evaluation_id}'): ('hard_example.create_from_evaluation', 'hard_example', '从评估创建难例'),
    ('POST', '/api/hard-examples/{item_id}/import'): ('hard_example.import', 'hard_example', '难例转入标注'),
    ('POST', '/api/hard-examples/{item_id}/ignore'): ('hard_example.ignore', 'hard_example', '忽略难例'),
    ('POST', '/api/hard-examples/bulk'): ('hard_example.bulk', 'hard_example', '批量处理难例'),
    ('POST', '/api/tasks'): ('task.create', 'task', '创建任务'),
    ('PATCH', '/api/tasks/{task_id}'): ('task.update', 'task', '更新任务及类别'),
    ('POST', '/api/video-collections'): ('collection.create', 'collection', '创建素材组'),
    ('POST', '/api/video-collections/upload'): ('collection.upload', 'collection', '提交素材上传任务'),
    ('POST', '/api/image-imports'): ('batch.image_import', 'batch', '导入图片批次'),
    ('POST', '/api/frame-batches'): ('batch.create', 'batch', '提交抽帧任务'),
    ('POST', '/api/frame-batches/{batch_id}/images'): ('batch.append_images', 'batch', '追加图片'),
    ('POST', '/api/frame-batches/{batch_id}/videos'): ('batch.append_videos', 'batch', '提交追加视频任务'),
    ('POST', '/api/frame-batches/{batch_id}/selection'): ('frame.selection', 'batch', '保存筛选结果'),
    ('POST', '/api/frame-batches/{batch_id}/bulk-selection'): ('frame.bulk_selection', 'batch', '提交批量筛选任务'),
    ('POST', '/api/frame-batches/{batch_id}/frames/trash'): ('frame.trash', 'batch', '移入回收站'),
    ('POST', '/api/recycle-bin/frames/restore'): ('frame.restore', 'frame', '提交恢复图片请求'),
    ('DELETE', '/api/recycle-bin/frames'): ('frame.delete', 'frame', '提交永久删除图片请求'),
    ('POST', '/api/recycle-bin/purge-expired'): ('frame.purge_expired', 'recycle_bin', '清理过期图片'),
    ('POST', '/api/frame-batches/{batch_id}/rejected-frames/purge'): ('frame.purge_rejected', 'batch', '清理已排除图片'),
    ('POST', '/api/annotation-images/{frame_id}/shapes'): ('annotation.create', 'annotation', '创建标注'),
    ('PUT', '/api/annotation-images/{frame_id}/shapes/{shape_id}'): ('annotation.update', 'annotation', '修改标注'),
    ('DELETE', '/api/annotation-images/{frame_id}/shapes/{shape_id}'): ('annotation.delete', 'annotation', '删除标注'),
    ('POST', '/api/annotation-images/{frame_id}/shapes/{shape_id}/status'): ('annotation.shape_status', 'annotation', '确认或拒绝标注'),
    ('POST', '/api/annotation-images/{frame_id}/status'): ('annotation.review', 'annotation', '变更审核状态'),
    ('POST', '/api/annotation-images/{frame_id}/drafts/confirm'): ('annotation.confirm', 'annotation', '采纳标注草稿'),
    ('POST', '/api/annotation-images/{frame_id}/sam'): ('annotation.sam', 'annotation', '创建分割标注'),
    ('POST', '/api/annotation-images/{frame_id}/detect'): ('annotation.detect', 'annotation', '生成模型草稿'),
    ('POST', '/api/annotation-imports'): ('annotation.import', 'annotation_import', '导入标注'),
    ('POST', '/api/annotation-imports/upload'): ('annotation.import', 'annotation_import', '上传标注'),
    ('POST', '/api/annotation-exports/native'): ('annotation.export', 'annotation_export', '导出标注'),
    ('POST', '/api/frame-batches/{batch_id}/prelabel'): ('annotation.prelabel', 'batch', '启动预标注'),
    ('POST', '/api/dataset-releases'): ('dataset.publish', 'dataset_release', '发布数据集版本'),
    ('DELETE', '/api/dataset-releases/{release_id}'): ('dataset.delete', 'dataset_release', '删除数据集版本'),
    ('POST', '/api/training-runs'): ('training.create', 'training_run', '创建训练'),
    ('POST', '/api/training-runs/upload'): ('training.create', 'training_run', '上传权重并创建训练'),
    ('POST', '/api/training-weight-mapping/check-upload'): ('training.weight_inspect', 'training_weight', '检查上传权重类别'),
    ('POST', '/api/training-runs/{run_id}/cancel'): ('training.cancel', 'training_run', '取消训练'),
    ('POST', '/api/training-runs/{run_id}/retry'): ('training.retry', 'training_run', '重试训练'),
    ('POST', '/api/training-runs/{run_id}/resume'): ('training.resume', 'training_run', '断点续训'),
    ('POST', '/api/training-runs/{run_id}/reproduce'): ('training.reproduce', 'training_run', '复跑验证'),
    ('POST', '/api/model-versions'): ('model.create', 'model_version', '注册模型'),
    ('POST', '/api/model-versions/{model_id}/gates'): ('model.gates', 'model_version', '运行模型门禁'),
    ('POST', '/api/model-versions/{model_id}/publish'): ('model.publish', 'model_version', '发布模型'),
    ('POST', '/api/model-versions/{model_id}/archive'): ('model.archive', 'model_version', '归档模型'),
    ('POST', '/api/inference-runs'): ('inference.create', 'inference_run', '创建推理'),
    ('POST', '/api/inference-runs/upload'): ('inference.create', 'inference_run', '上传并创建推理'),
    ('POST', '/api/inference-runs/{run_id}/archive'): ('inference.archive', 'inference_run', '归档推理'),
    ('DELETE', '/api/inference-runs/{run_id}'): ('inference.delete', 'inference_run', '删除推理'),
    ('POST', '/api/inference-runs/batch-action'): ('inference.batch', 'inference_run', '批量处理推理记录'),
    ('POST', '/api/evaluations'): ('evaluation.create', 'evaluation', '创建评估'),
    ('POST', '/api/evaluations/{run_id}/negative-samples'): ('batch.negative_samples', 'batch', '导入误报帧作为负样本'),
    ('POST', '/api/operations/database-backups'): ('backup.create', 'backup', '创建数据库备份'),
}

OWNERSHIP = {
    'task.create': (Task, ('created_by', 'updated_by')),
    'task.update': (Task, ('updated_by',)),
    'training.create': (TrainingRunRecord, ('created_by', 'updated_by')),
    'training.cancel': (TrainingRunRecord, ('updated_by',)),
    'training.retry': (TrainingRunRecord, ('created_by', 'updated_by')),
    'training.resume': (TrainingRunRecord, ('created_by', 'updated_by')),
    'training.reproduce': (TrainingRunRecord, ('created_by', 'updated_by')),
    'model.create': (ModelVersionRecord, ('created_by', 'updated_by')),
    'model.gates': (ModelVersionRecord, ('updated_by',)),
    'model.publish': (ModelVersionRecord, ('updated_by', 'published_by')),
    'model.archive': (ModelVersionRecord, ('updated_by',)),
    'inference.create': (InferenceRunRecord, ('created_by', 'updated_by')),
    'inference.archive': (InferenceRunRecord, ('updated_by',)),
    'inference.unarchive': (InferenceRunRecord, ('updated_by',)),
}


class BusinessAuditRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()
        template = self.path

        async def audited(request: Request):
            request_data = {}
            release_existed = None
            if (request.method, template) in ROUTES and 'application/json' in request.headers.get('content-type', ''):
                try:
                    raw = await request.body()
                    if len(raw) <= 1_000_000:
                        value = json.loads(raw)
                        if isinstance(value, dict):
                            request_data = value
                except (ValueError, UnicodeDecodeError):
                    pass
            if (request.method, template) == ('POST', '/api/dataset-releases'):
                task_id, version = request_data.get('task_id'), request_data.get('version')
                if isinstance(task_id, str) and isinstance(version, str):
                    try:
                        with session_scope(request.app.state.registry) as session:
                            release_existed = session.get(DatasetRelease, f'dataset-{task_id}-{version}') is not None
                    except Exception:  # noqa: BLE001 - do not block the business request
                        log.exception('could not check prior dataset ownership')
            try:
                response = await handler(request)
            except Exception as error:
                # Publishing may persist a dvc_failed release before returning
                # an error. Preserve its creator without claiming publication.
                if template == '/api/dataset-releases' and release_existed is False and not isinstance(error, HTTPException):
                    try:
                        actor = getattr(request.state, 'auth_user', None)
                        if not request.app.state.auth_enabled or actor is not None:
                            actor_id = actor.id if actor else 'system'
                            release_id = f"dataset-{request_data['task_id']}-{request_data['version']}"
                            with session_scope(request.app.state.registry) as session:
                                release = session.get(DatasetRelease, release_id)
                                if release is not None and release.status == 'dvc_failed' and release.created_by == actor_id:
                                    session.add(AuditEvent(id=uuid.uuid4().hex, actor_user_id=actor.id if actor else None,
                                        actor_username=actor.username if actor else 'system', action='dataset.publish_failed',
                                        target_type='dataset_release', target_id=release_id[:160],
                                        detail_json=json.dumps({'summary': '数据集发布失败，保留待恢复记录'}, ensure_ascii=False),
                                        created_at=datetime.now(timezone.utc)))
                    except Exception:  # noqa: BLE001
                        log.exception('could not audit failed dataset publication')
                raise
            entry = ROUTES.get((request.method, template))
            if entry and 200 <= response.status_code < 300:
                try:
                    actor = getattr(request.state, 'auth_user', None)
                    if request.app.state.auth_enabled and actor is None:
                        raise RuntimeError('authenticated actor unavailable')
                    actor_id = actor.id if actor else 'system'
                    actor_name = actor.username if actor else 'system'
                    body = getattr(response, 'body', b'')
                    payload = json.loads(body) if body else {}
                    if not isinstance(payload, dict):
                        payload = {}
                    action, target_type, summary = entry
                    additional_actions = []
                    if target_type == 'annotation':
                        target_type = 'annotation_shape' if request.path_params.get('shape_id') or getattr(request.state, 'audit_shape_id', None) else 'annotation_image'
                    if action == 'frame.bulk_selection':
                        target_status = request_data.get('target_status')
                        if isinstance(target_status, str) and target_status.startswith('rejected/'):
                            action, summary = 'frame.bulk_reject', '提交批量拒收任务'
                    if action == 'frame.selection':
                        selections = request_data.get('selections')
                        if isinstance(selections, dict) and any(isinstance(value, str) and value.startswith('rejected/') for value in selections.values()):
                            action, summary = 'frame.reject', '保存筛选及拒收结果'
                    if action == 'task.update' and request_data.get('append_classes'):
                        action, summary = 'task.classes_append', '追加任务类别'
                        if any(key in request_data and request_data[key] is not None for key in ('display_name', 'class_display_names')):
                            additional_actions.append(('task.update', '更新任务信息'))
                    type_change = getattr(request.state, 'task_type_change', None)
                    if type_change:
                        type_summary = f'切换任务类型 {type_change[0]} → {type_change[1]}'
                        if action == 'task.update':
                            summary = type_summary
                        else:
                            additional_actions.append(('task.update', type_summary))
                    if action == 'annotation.shape_status':
                        status = request_data.get('status')
                        if status in {'confirmed', 'rejected'}:
                            action = 'annotation.' + str(status)
                            summary = '确认标注' if status == 'confirmed' else '拒绝标注'
                    if action == 'annotation.review':
                        status = request_data.get('status')
                        if status in {'reviewed', 'annotated', 'pending'}:
                            action = 'annotation.' + str(status)
                            summary = {'reviewed': '审核通过', 'annotated': '退回标注', 'pending': '退回待标注'}[status]
                    if action == 'dataset.publish' and request_data.get('split_mode') == 'incremental_train_only':
                        action, summary = 'dataset.incremental_publish', '增量发布数据集版本'
                    if action == 'inference.archive' and request.query_params.get('archived', 'true').lower() == 'false':
                        action, summary = 'inference.unarchive', '取消归档推理'
                    if action == 'inference.batch':
                        operation = request_data.get('action')
                        if operation in {'archive', 'unarchive', 'delete'}:
                            action = 'inference.' + str(operation)
                            summary = {'archive': '归档推理', 'unarchive': '取消归档推理', 'delete': '删除推理'}[operation]
                    if action == 'hard_example.bulk':
                        operation = request_data.get('action')
                        if operation in {'import', 'ignore', 'restore'}:
                            action = 'hard_example.' + operation
                            summary = {'import': '批量转入标注', 'ignore': '批量忽略难例', 'restore': '批量恢复难例'}[operation]
                    # Creation/retry results identify the new object; otherwise
                    # use the explicit target in the matched route.
                    new_child = action in {'training.retry', 'training.resume', 'training.reproduce'}
                    path_target = request.path_params.get('shape_id') or next(iter(request.path_params.values()), None)
                    if action == 'annotation.create':
                        path_target = getattr(request.state, 'audit_shape_id', None) or path_target
                    target_id = (payload.get('id') if new_child else path_target)
                    if action == 'batch.negative_samples':
                        target_id = payload.get('batch_id')
                    if not target_id and target_type == 'collection':
                        target_id = payload.get('collection_id') or request_data.get('collection_id')
                    target_id = target_id or payload.get('release_id') or payload.get('import_id') or payload.get('export_id') or payload.get('id') or payload.get('batch_id') or payload.get('collection_id')
                    if action == 'frame.purge_expired':
                        target_id = 'expired'
                    if target_id is None and target_type == 'batch':
                        target_id = request_data.get('batch_id')
                    target_id = str(target_id)[:160] if target_id is not None else None
                    targets = [target_id]
                    if template == '/api/inference-runs/batch-action':
                        targets = [str(item['id'])[:160] for item in payload.get('results', []) if isinstance(item, dict) and item.get('ok') and item.get('id')]
                    if template == '/api/hard-examples/bulk':
                        targets = [str(item['id'])[:160] for item in payload.get('results', []) if isinstance(item, dict) and item.get('ok') and item.get('id')]
                    if template == '/api/hard-examples/from-evaluation/{evaluation_id}':
                        targets = [str(item['id'])[:160] for item in payload.get('results', []) if isinstance(item, dict) and item.get('id')]
                    if template in {'/api/recycle-bin/frames/restore', '/api/recycle-bin/frames'}:
                        ids = list(dict.fromkeys(str(item)[:160] for item in request_data.get('ids', []) if isinstance(item, str)))
                        if ids:
                            targets = ids
                    detail = {'summary': summary}
                    if target_type == 'annotation_shape' and request.path_params.get('frame_id'):
                        detail['frame_id'] = str(request.path_params['frame_id'])[:160]
                    for key in ('affected_count', 'deleted_count', 'succeeded', 'skipped', 'failed'):
                        if isinstance(payload.get(key), int) and not isinstance(payload[key], bool):
                            detail[key] = payload[key]
                    if isinstance(payload.get('failed_keys'), list):
                        detail['failed_file_count'] = len(payload['failed_keys'])
                    if isinstance(payload.get('job_id'), str):
                        detail['job_id'] = payload['job_id'][:160]
                    if new_child and path_target:
                        detail['source_run_id'] = str(path_target)[:160]
                    with session_scope(request.app.state.registry) as session:
                        owner_action = {'task.classes_append': 'task.update', 'dataset.incremental_publish': 'dataset.publish'}.get(action, action)
                        if owner_action in OWNERSHIP:
                            model, columns = OWNERSHIP[owner_action]
                            for owner_target in targets:
                                if owner_target is None:
                                    continue
                                record = session.get(model, owner_target)
                                if record is None:
                                    continue
                                if owner_action in {'training.retry', 'training.resume'} and response.status_code != 201:
                                    continue
                                for column in columns:
                                    if column == 'created_by':
                                        if record.created_by is not None:
                                            continue
                                        if owner_action == 'dataset.publish' and release_existed is not False:
                                            continue
                                    setattr(record, column, actor_id)
                        for target in targets:
                            session.add(AuditEvent(id=uuid.uuid4().hex, actor_user_id=actor.id if actor else None,
                                actor_username=actor_name, action=action, target_type=target_type,
                                target_id=target, detail_json=json.dumps(detail, ensure_ascii=False),
                                created_at=datetime.now(timezone.utc)))
                            for extra_action, extra_summary in additional_actions:
                                session.add(AuditEvent(id=uuid.uuid4().hex, actor_user_id=actor.id if actor else None,
                                    actor_username=actor_name, action=extra_action, target_type=target_type,
                                    target_id=target, detail_json=json.dumps({'summary': extra_summary}, ensure_ascii=False),
                                    created_at=datetime.now(timezone.utc)))
                        if template == '/api/video-collections/upload' and payload.get('batch_id'):
                            session.add(AuditEvent(id=uuid.uuid4().hex, actor_user_id=actor.id if actor else None,
                                actor_username=actor_name, action='batch.create', target_type='batch',
                                target_id=str(payload['batch_id'])[:160], detail_json=json.dumps({'summary': '提交上传并抽帧任务'}, ensure_ascii=False),
                                created_at=datetime.now(timezone.utc)))
                except Exception:  # noqa: BLE001 - auditing must never fail business operations
                    log.exception('business audit failed for %s %s', request.method, template)
            return response
        return audited
