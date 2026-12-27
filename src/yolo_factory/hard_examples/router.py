"""Hard-example queue endpoints. Evidence always comes from stored run results."""
from __future__ import annotations

import io
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from PIL import Image
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError

from yolo_factory.auth.dependencies import require_operator
from yolo_factory.evaluation.false_alarm import iter_result_items
from yolo_factory.hard_examples.service import add_example, evidence_hash, import_example, managed_source, read_evidence
from yolo_factory.hard_examples.mining import mine
from yolo_factory.hard_examples.lineage import lineage
from yolo_factory.registry.database import session_scope
from yolo_factory.registry.models import DatasetRelease, HardExampleItem, ModelVersionRecord, Task


Feedback = Literal['false_positive', 'false_negative', 'wrong_class', 'low_confidence', 'other']
log = logging.getLogger(__name__)


class CreateFeedback(BaseModel):
    inference_run_id: str
    source_index: int = Field(ge=0)
    frame_index: int | None = Field(default=None, ge=0)
    task_id: str | None = None
    feedback_type: Feedback
    class_name: str | None = Field(default=None, max_length=160)
    note: str | None = Field(default=None, max_length=500)


class EvaluationFeedback(BaseModel):
    task_id: str | None = None
    frame_indices: list[int] | None = Field(default=None, max_length=200)
    image_relpaths: list[str] | None = Field(default=None, max_length=200)


class ImportRequest(BaseModel):
    target_task_id: str | None = None
    target_batch_id: str | None = None


class IgnoreRequest(BaseModel):
    reason: str | None = Field(default=None, max_length=500)


class BulkRequest(ImportRequest):
    ids: list[str] = Field(min_length=1, max_length=200)
    action: Literal['import', 'ignore', 'restore']
    reason: str | None = Field(default=None, max_length=500)


class MiningRequest(BaseModel):
    low: float = Field(default=0.15, ge=0, le=1)
    high: float = Field(default=0.50, ge=0, le=1)
    max_items: int = Field(default=50, ge=1, le=200)
    task_id: str | None = None


def _actor(request: Request) -> str:
    user = getattr(request.state, 'auth_user', None)
    return user.id if user else 'system'


def _read_json(root: Path, path: str | Path) -> dict:
    try:
        target, _ = managed_source(root, str(path))
        with target.open(encoding='utf-8') as stream:
            result = json.load(stream)
        if not isinstance(result, dict):
            raise ValueError('结果格式无效')
        return result
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(409, '结果文件不存在或无法读取') from exc


def _task_for_run(registry, run: dict) -> str | None:
    if not run.get('model_version_id'):
        return None
    with session_scope(registry) as session:
        model = session.get(ModelVersionRecord, run['model_version_id'])
        release = session.get(DatasetRelease, model.dataset_release_id) if model else None
        return release.task_id if release else None


def _serialize(item: HardExampleItem) -> dict:
    ref = json.loads(item.source_ref_json)
    return {'id': item.id, 'task_id': item.task_id, 'source_type': item.source_type,
            'source_ref': ref, 'source_summary': f"{item.source_type} · {Path(item.source_path).name}",
            'media_type': item.media_type, 'source_path': item.source_path, 'frame_index': item.frame_index,
            'image_sha256': item.image_sha256, 'class_name': item.class_name,
            'feedback_type': item.feedback_type, 'note': item.note, 'status': item.status,
            'dismiss_reason': item.dismiss_reason, 'target_batch_id': item.target_batch_id,
            'target_frame_id': item.target_frame_id, 'created_by': item.created_by,
            'updated_by': item.updated_by, 'created_at': item.created_at, 'updated_at': item.updated_at,
            'thumbnail_url': f'/api/hard-examples/{item.id}/thumbnail'}


def register_hard_example_routes(app: FastAPI) -> None:
    registry, root = app.state.registry, app.state.storage_root

    @app.post('/api/inference-runs/{run_id}/low-confidence-mining', status_code=202, dependencies=[Depends(require_operator)])
    def start_mining(run_id: str, req: MiningRequest, request: Request):
        if not req.low < req.high:
            raise HTTPException(422, '置信度下限必须小于上限')
        try:
            run = app.state.inference_repository.get_required(run_id)
        except KeyError as exc:
            raise HTTPException(404, '推理记录不存在') from exc
        if run['status'] != 'completed' or not run.get('result_path'):
            raise HTTPException(409, '推理尚未完成或结果不存在')
        try:
            managed_source(root, run['result_path'])
        except (OSError, ValueError) as exc:
            raise HTTPException(409, '推理结果不存在或无法读取') from exc
        run_task = _task_for_run(registry, run)
        if req.task_id and run_task and req.task_id != run_task:
            raise HTTPException(409, '任务与推理模型所属任务不一致')
        task_id = req.task_id or run_task
        if task_id:
            with session_scope(registry) as session:
                if not session.get(Task, task_id):
                    raise HTTPException(404, '任务不存在')
        actor, tracker = _actor(request), app.state.job_tracker
        def work(job_id, _):
            result = mine(registry, root, run, task_id, actor, req.low, req.high, req.max_items)
            tracker.update_job(job_id, status='completed', progress=100, payload=result,
                message=f"挖掘完成：新增 {result['created']} 条，重复 {result['duplicates']} 条，失败 {result['failed']} 条")
        job_id = tracker.start_background_task(work, message='正在挖掘低置信难例')
        return {'job_id': job_id}

    def enqueue(*, task_id, source_type, ref, media_type, source, frame_index, feedback_type, class_name, note, actor, digest_cache=None):
        if task_id:
            with session_scope(registry) as session:
                if session.get(Task, task_id) is None:
                    raise HTTPException(404, '任务不存在')
        try:
            path, relative = managed_source(root, source)
            source_digest = None
            if digest_cache is not None:
                stat = path.stat()
                key = (str(path), stat.st_size, stat.st_mtime_ns)
                if key not in digest_cache:
                    digest_cache[key] = evidence_hash(path, frame_index=None)
                source_digest = digest_cache[key]
            digest = evidence_hash(path, frame_index=frame_index, source_digest=source_digest)
            item_id, duplicate = add_example(registry, task_id=task_id, source_type=source_type,
                source_ref=ref, media_type=media_type, source_path=relative, frame_index=frame_index,
                image_sha256=digest, class_name=class_name, feedback_type=feedback_type, note=note, actor=actor)
            return {'id': item_id, 'duplicate': duplicate}
        except (OSError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get('/api/hard-examples')
    def list_examples(task_id: str | None = None, source_type: str | None = None,
                      feedback_type: str | None = None, status: str | None = None,
                      class_name: str | None = None, keyword: str | None = None,
                      page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100)):
        conditions = []
        for key, value in [('task_id', task_id), ('source_type', source_type), ('feedback_type', feedback_type),
                           ('status', status), ('class_name', class_name)]:
            if value is not None:
                conditions.append(getattr(HardExampleItem, key) == value)
        if keyword:
            pattern = f'%{keyword}%'
            conditions.append(or_(HardExampleItem.source_path.ilike(pattern), HardExampleItem.note.ilike(pattern),
                                  HardExampleItem.class_name.ilike(pattern)))
        with session_scope(registry) as session:
            total = session.scalar(select(func.count()).select_from(HardExampleItem).where(*conditions)) or 0
            rows = session.scalars(select(HardExampleItem).where(*conditions).order_by(
                HardExampleItem.created_at.desc(), HardExampleItem.id.desc()).offset((page-1)*page_size).limit(page_size))
            return {'items': [_serialize(row) for row in rows], 'total': total, 'page': page, 'page_size': page_size}

    @app.post('/api/hard-examples', status_code=201)
    def create_feedback(req: CreateFeedback, request: Request):
        try:
            run = app.state.inference_repository.get_required(req.inference_run_id)
        except KeyError as exc:
            raise HTTPException(404, '推理记录不存在') from exc
        if run['status'] != 'completed' or not run.get('result_path'):
            raise HTTPException(409, '推理尚未完成或结果不存在')
        sources = run.get('sources') or []
        if req.source_index >= len(sources):
            raise HTTPException(422, '素材不属于该推理记录')
        source = sources[req.source_index]
        kind = 'video' if Path(source).suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv', '.m4v'} else 'image'
        if (kind == 'video') != (req.frame_index is not None):
            raise HTTPException(422, '素材类型与帧序号不匹配')
        try:
            result_path, _ = managed_source(root, run['result_path'])
            position = req.frame_index if kind == 'video' else 0
            evidence = next((item for n, item in enumerate(
                value for value in iter_result_items(result_path) if value.get('source') == source
            ) if n == position), None)
        except (OSError, ValueError) as exc:
            raise HTTPException(409, '推理结果不存在或无法读取') from exc
        if evidence is None:
            raise HTTPException(422, '素材或视频帧不属于该推理结果')
        run_task = _task_for_run(registry, run)
        if req.task_id and run_task and req.task_id != run_task:
            raise HTTPException(409, '任务与推理模型所属任务不一致')
        ref = {'inference_run_id': run['id'], 'source_index': req.source_index,
               'model_version_id': run.get('model_version_id'), 'imported_model_id': run.get('imported_model_id'),
               'confidence_threshold': run.get('confidence'), 'detections': (evidence.get('detections') or [])[:100]}
        return enqueue(task_id=req.task_id or run_task, source_type='inference_feedback', ref=ref,
            media_type=kind, source=source, frame_index=req.frame_index, feedback_type=req.feedback_type,
            class_name=req.class_name, note=req.note, actor=_actor(request))

    @app.post('/api/hard-examples/from-evaluation/{evaluation_id}', status_code=201)
    def from_evaluation(evaluation_id: str, req: EvaluationFeedback, request: Request):
        try:
            evaluation = app.state.evaluation_repository.get_required(evaluation_id)
        except KeyError as exc:
            raise HTTPException(404, '评估记录不存在') from exc
        if evaluation['status'] != 'completed':
            raise HTTPException(409, '评估尚未完成')
        results = []
        digest_cache = {}
        if evaluation['kind'] == 'threshold':
            with session_scope(registry) as session:
                release = session.get(DatasetRelease, evaluation.get('dataset_release_id'))
                if not release:
                    raise HTTPException(409, '评估数据集不存在')
                task_id, release_path = release.task_id, release.release_path
            if req.task_id and req.task_id != task_id:
                raise HTTPException(409, '任务与评估数据集不一致')
            if not evaluation.get('output_directory'):
                raise HTTPException(409, '评估结果目录不存在')
            data = _read_json(root, Path(evaluation['output_directory']) / 'threshold-errors.json')
            release_root = (root / release_path).resolve()
            wanted = set(req.image_relpaths) if req.image_relpaths is not None else None
            for image in (data.get('images') or []):
                if wanted is not None and image.get('image_relpath') not in wanted:
                    continue
                if len(results) >= 200:
                    break
                try:
                    path = (release_root / image['image_relpath']).resolve()
                    path.relative_to(release_root)
                    kinds = [kind for kind in ('wrong_class', 'false_negative', 'false_positive') if image.get(kind)]
                    for feedback in kinds or ['other']:
                        if len(results) >= 200:
                            break
                        results.append(enqueue(task_id=task_id, source_type='threshold_error',
                            ref={'evaluation_id': evaluation_id, 'frame_id': image.get('frame_id'),
                                 'image_relpath': image.get('image_relpath'),
                                 'false_positives': (image.get('false_positives') or [])[:100],
                                 'false_negatives': (image.get('false_negatives') or [])[:100]},
                            media_type='image', source=str(path), frame_index=None, feedback_type=feedback,
                            class_name=None, note=None, actor=_actor(request), digest_cache=digest_cache))
                except (HTTPException, KeyError, TypeError, ValueError) as exc:
                    results.append({'ok': False, 'error': str(getattr(exc, 'detail', exc))})
        elif evaluation['kind'] == 'false_alarm':
            try:
                run = app.state.inference_repository.get_required(evaluation['inference_run_id'])
            except (KeyError, TypeError) as exc:
                raise HTTPException(409, '关联推理记录不存在') from exc
            sources = run.get('sources') or []
            if run['mode'] != 'video' or len(sources) != 1:
                raise HTTPException(409, '误报评估没有可用的视频来源')
            task_id = _task_for_run(registry, run)
            if req.task_id and task_id and req.task_id != task_id:
                raise HTTPException(409, '任务与推理模型所属任务不一致')
            if not evaluation.get('result_path'):
                raise HTTPException(409, '评估结果不存在')
            data = _read_json(root, evaluation['result_path'])
            data = data.get('result', data)
            wanted = set(req.frame_indices) if req.frame_indices is not None else None
            for frame in (data.get('alarm_frames') or [])[:200]:
                index = frame.get('frame_index')
                if not isinstance(index, int) or index < 0 or (wanted is not None and index not in wanted):
                    continue
                try:
                    results.append(enqueue(task_id=req.task_id or task_id, source_type='false_alarm',
                        ref={'evaluation_id': evaluation_id, 'inference_run_id': run['id'], 'alarm': frame},
                        media_type='video', source=sources[0], frame_index=index, feedback_type='false_positive',
                        class_name=frame.get('class_name'), note=None, actor=_actor(request), digest_cache=digest_cache))
                except HTTPException as exc:
                    results.append({'ok': False, 'error': str(exc.detail)})
        else:
            raise HTTPException(409, '该评估类型不支持错例入队')
        return {'results': results, 'total': len(results)}

    def change_status(item_id: str, action: str, actor: str, reason: str | None = None):
        try:
            with session_scope(registry) as session:
                item = session.get(HardExampleItem, item_id)
                if not item:
                    raise ValueError('难例不存在')
                if action == 'ignore' and item.status == 'pending':
                    item.status, item.dismiss_reason = 'ignored', reason
                elif action == 'restore' and item.status == 'ignored':
                    item.status, item.dismiss_reason = 'pending', None
                else:
                    raise ValueError('当前状态不能执行该操作')
                item.updated_by = actor
                session.flush()
                return {'id': item.id, 'status': item.status}
        except IntegrityError as exc:
            raise ValueError('已有相同的未关闭难例，无法恢复') from exc

    @app.post('/api/hard-examples/bulk', dependencies=[Depends(require_operator)])
    def bulk(req: BulkRequest, request: Request):
        results = []
        for item_id in dict.fromkeys(req.ids):
            try:
                value = import_example(registry, root, item_id, req.target_task_id, req.target_batch_id, _actor(request)) if req.action == 'import' else change_status(item_id, req.action, _actor(request), req.reason)
                results.append({**value, 'ok': True})
            except OSError:
                results.append({'id': item_id, 'ok': False, 'error': '文件读写失败，请检查源文件和磁盘后重试'})
            except ValueError as exc:
                results.append({'id': item_id, 'ok': False, 'error': str(exc)})
            except Exception:  # keep other items independent and avoid leaking database details
                log.exception('hard example bulk operation failed')
                results.append({'id': item_id, 'ok': False, 'error': '处理失败，请检查服务日志并重试'})
        return {'results': results, 'succeeded': sum(r['ok'] for r in results), 'failed': sum(not r['ok'] for r in results)}

    @app.post('/api/hard-examples/{item_id}/import', dependencies=[Depends(require_operator)])
    def import_item(item_id: str, req: ImportRequest, request: Request):
        try:
            return import_example(registry, root, item_id, req.target_task_id, req.target_batch_id, _actor(request))
        except IntegrityError as exc:
            raise HTTPException(409, '目标任务已有相同的未关闭难例') from exc
        except OSError as exc:
            raise HTTPException(409, '文件读写失败，请检查源文件和磁盘后重试') from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post('/api/hard-examples/{item_id}/ignore', dependencies=[Depends(require_operator)])
    def ignore_item(item_id: str, req: IgnoreRequest, request: Request):
        try:
            return change_status(item_id, 'ignore', _actor(request), req.reason)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get('/api/hard-examples/{item_id}/thumbnail')
    def thumbnail(item_id: str):
        with session_scope(registry) as session:
            item = session.get(HardExampleItem, item_id)
            if not item:
                raise HTTPException(404, '难例不存在')
            source, kind, frame = item.source_path, item.media_type, item.frame_index
        try:
            content, _, _, _ = read_evidence(root, source, kind, frame)
            with Image.open(io.BytesIO(content)) as image:
                image.thumbnail((320, 320))
                output = io.BytesIO()
                image.convert('RGB').save(output, format='JPEG', quality=75)
            return Response(output.getvalue(), media_type='image/jpeg')
        except (ValueError, OSError) as exc:
            raise HTTPException(404, '素材无法预览') from exc

    @app.get('/api/hard-examples/{item_id}/lineage')
    def get_lineage(item_id: str):
        try:
            return lineage(registry, root, item_id)
        except KeyError as exc:
            raise HTTPException(404, '难例不存在') from exc
