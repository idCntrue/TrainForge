"""Shared safety and deduplication primitives for hard-example evidence."""
from __future__ import annotations

import hashlib
import json
import uuid
import io
import shutil
import warnings
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from PIL import Image
import yaml

from yolo_factory.registry.database import Registry, session_scope
from yolo_factory.registry.models import (HardExampleItem, Task, VideoCollection, VideoAsset,
                                           FrameBatch, FrameAsset, AnnotationImageRecord)
from yolo_factory.frames.image_validation import MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS
from yolo_factory.common.path_safety import validate_path_component

_IMPORT_LOCK = threading.RLock()


def managed_source(root: Path, source: str) -> tuple[Path, str]:
    root = root.resolve()
    candidate = Path(source)
    path = (candidate if candidate.is_absolute() else root / candidate).resolve()
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError('素材路径不在存储根目录内') from exc
    if not relative.parts or not path.is_file():
        raise ValueError('源素材不存在或无法读取')
    return path, relative.as_posix()


def evidence_hash(path: Path, *, frame_index: int | None, source_digest: str | None = None) -> str:
    if source_digest is None:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        source_digest = digest.hexdigest()
    if frame_index is None:
        return source_digest
    return hashlib.sha256(f'video:{source_digest}:{frame_index}'.encode('ascii')).hexdigest()


def add_example(registry: Registry, *, task_id: str | None, source_type: str,
                source_ref: dict, media_type: str, source_path: str,
                frame_index: int | None, image_sha256: str, class_name: str | None,
                feedback_type: str, note: str | None, actor: str) -> tuple[str, bool]:
    def existing(session):
        return session.scalar(select(HardExampleItem).where(
            HardExampleItem.task_id == task_id,
            HardExampleItem.image_sha256 == image_sha256,
            HardExampleItem.feedback_type == feedback_type,
            HardExampleItem.status.in_(['pending', 'imported', 'linked']),
        ).limit(1))

    try:
        with session_scope(registry) as session:
            duplicate = existing(session)
            if duplicate:
                return duplicate.id, True
            item_id = f'hard-{uuid.uuid4().hex}'
            session.add(HardExampleItem(id=item_id, task_id=task_id, source_type=source_type,
                source_ref_json=json.dumps(source_ref, ensure_ascii=False), media_type=media_type,
                source_path=source_path, frame_index=frame_index, image_sha256=image_sha256,
                class_name=class_name, feedback_type=feedback_type, note=note, status='pending',
                created_by=actor, updated_by=actor))
            session.flush()
        return item_id, False
    except IntegrityError:
        # A concurrent insert may have won the partial unique index.
        with session_scope(registry) as session:
            duplicate = existing(session)
            if duplicate:
                return duplicate.id, True
        raise


def read_evidence(root: Path, source_path: str, media_type: str, frame_index: int | None) -> tuple[bytes, str, int, int]:
    """Decode the original image or exactly one frame without modifying the source."""
    path, _ = managed_source(root, source_path)
    if media_type == 'video':
        if frame_index is None or frame_index < 0:
            raise ValueError('视频帧序号无效')
        import cv2
        try:
            capture = cv2.VideoCapture(str(path))
        except cv2.error as exc:
            raise ValueError('无法打开源视频') from exc
        try:
            if not capture.isOpened():
                raise ValueError('无法打开源视频')
            width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            if width > 0 and height > 0 and width * height > MAX_IMAGE_PIXELS:
                raise ValueError('视频帧像素超过安全上限')
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError('无法读取指定视频帧')
            next_position = capture.get(cv2.CAP_PROP_POS_FRAMES)
            if next_position > 0 and round(next_position) != frame_index + 1:
                raise ValueError('源视频无法准确定位到指定帧')
            if frame.shape[0] * frame.shape[1] > 20_000_000:
                raise ValueError('视频帧像素超过安全上限')
            ok, encoded = cv2.imencode('.jpg', frame)
            if not ok:
                raise ValueError('视频帧编码失败')
            content = encoded.tobytes()
        except cv2.error as exc:
            raise ValueError('无法读取或编码指定视频帧') from exc
        finally:
            capture.release()
        name = 'frame.jpg'
    else:
        with path.open('rb') as stream:
            content = stream.read(MAX_IMAGE_BYTES + 1)
        name = path.name
    if not content or len(content) > MAX_IMAGE_BYTES:
        raise ValueError('图片为空或超过 50 MB 上限')
    formats = {'.jpg': 'JPEG', '.jpeg': 'JPEG', '.png': 'PNG', '.bmp': 'BMP',
               '.webp': 'WEBP', '.tif': 'TIFF', '.tiff': 'TIFF'}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(content)) as image:
                width, height = image.size
                if image.format != formats.get(Path(name).suffix.lower()):
                    raise ValueError('图片格式与扩展名不一致')
                if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                    raise ValueError('图片像素超过安全上限')
                image.verify()
            with Image.open(io.BytesIO(content)) as image:
                image.load()
    except (OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError('图片损坏或无法安全解码') from exc
    return content, Path(name).suffix.lower(), width, height


def import_example(registry: Registry, root: Path, item_id: str, target_task_id: str | None,
                   target_batch_id: str | None, actor: str) -> dict:
    from yolo_factory.frames.selection import batch_lock
    with _IMPORT_LOCK:
        if target_batch_id:
            with batch_lock(root, target_batch_id):
                return _import_example(registry, root, item_id, target_task_id, target_batch_id, actor)
        return _import_example(registry, root, item_id, target_task_id, target_batch_id, actor)


def _import_example(registry: Registry, root: Path, item_id: str, target_task_id: str | None,
                    target_batch_id: str | None, actor: str) -> dict:
    """Import one item; database changes and filesystem writes succeed together."""
    new_directory = None
    new_file = None
    previous_manifest = None
    manifest_path = None
    try:
        with session_scope(registry) as session:
            item = session.get(HardExampleItem, item_id)
            if item is None:
                raise ValueError('难例不存在')
            if item.status != 'pending':
                raise ValueError('只有待处理的难例可以转入标注')
            task_id = target_task_id or item.task_id
            if not task_id or session.get(Task, task_id) is None:
                raise ValueError('目标任务不存在')
            validate_path_component(task_id, 'task_id')
            if task_id != item.task_id:
                duplicate = session.scalar(select(HardExampleItem.id).where(
                    HardExampleItem.id != item.id, HardExampleItem.task_id == task_id,
                    HardExampleItem.image_sha256 == item.image_sha256,
                    HardExampleItem.feedback_type == item.feedback_type,
                    HardExampleItem.status.in_(['pending', 'imported', 'linked'])).limit(1))
                if item.image_sha256 and duplicate:
                    raise ValueError('目标任务已有相同的未关闭难例')
                item.task_id = task_id
            ref = json.loads(item.source_ref_json)
            frame_id = ref.get('frame_id')
            if frame_id:
                frame = session.get(FrameAsset, frame_id)
                annotation = session.get(AnnotationImageRecord, frame_id)
                collection_id = session.get(FrameBatch, frame.batch_id).collection_id if frame and session.get(FrameBatch, frame.batch_id) else None
                collection = session.get(VideoCollection, collection_id) if collection_id else None
                if frame and collection and collection.task_id == task_id and frame.lifecycle_status == 'active':
                    if annotation and annotation.task_id != task_id:
                        raise ValueError('原帧标注所属任务不一致')
                    content, _, width, height = read_evidence(root, frame.stored_path, 'image', None)
                    del content
                    if not annotation:
                        frame_path, _ = managed_source(root, frame.stored_path)
                        session.add(AnnotationImageRecord(frame_id=frame.id, task_id=task_id,
                            image_path=str(frame_path), width=width, height=height, status='pending', revision=0))
                    item.status, item.target_batch_id, item.target_frame_id = 'linked', frame.batch_id, frame.id
                    item.updated_by = actor
                    return {'id': item.id, 'status': item.status, 'target_batch_id': frame.batch_id, 'target_frame_id': frame.id}
            content, extension, width, height = read_evidence(root, item.source_path, item.media_type, item.frame_index)
            digest = hashlib.sha256(content).hexdigest()
            existing = session.execute(select(FrameAsset, FrameBatch, VideoCollection).join(
                FrameBatch, FrameAsset.batch_id == FrameBatch.id).join(
                VideoCollection, FrameBatch.collection_id == VideoCollection.id).where(
                VideoCollection.task_id == task_id, FrameAsset.sha256 == digest,
                FrameAsset.lifecycle_status == 'active').limit(1)).first()
            if existing:
                frame = existing[0]
                annotation = session.get(AnnotationImageRecord, frame.id)
                if annotation and annotation.task_id != task_id:
                    raise ValueError('已有帧标注所属任务不一致')
                existing_content, _, _, _ = read_evidence(root, frame.stored_path, 'image', None)
                if hashlib.sha256(existing_content).hexdigest() != digest:
                    raise ValueError('已有帧文件与记录不一致，无法安全关联')
                if not annotation:
                    frame_path, _ = managed_source(root, frame.stored_path)
                    session.add(AnnotationImageRecord(frame_id=frame.id, task_id=task_id, image_path=str(frame_path),
                        width=width, height=height, status='pending', revision=0))
                item.status, item.target_batch_id, item.target_frame_id = 'linked', frame.batch_id, frame.id
                item.updated_by = actor
                return {'id': item.id, 'status': item.status, 'target_batch_id': frame.batch_id, 'target_frame_id': frame.id}
            batch = session.get(FrameBatch, target_batch_id) if target_batch_id else None
            if target_batch_id:
                collection = session.get(VideoCollection, batch.collection_id) if batch else None
                if not collection or collection.task_id != task_id:
                    raise ValueError('目标批次不存在或不属于目标任务')
                manifest_path, _ = managed_source(root, batch.manifest_path)
                expected = (root / 'frame-batches' / task_id / batch.id).resolve()
                if manifest_path.parent != expected:
                    raise ValueError('目标批次路径无效')
                previous_manifest = manifest_path.read_bytes()
                try:
                    manifest = (yaml.safe_load(previous_manifest) if manifest_path.suffix.lower() in {'.yaml', '.yml'}
                                else json.loads(previous_manifest)) or {}
                except (json.JSONDecodeError, yaml.YAMLError) as exc:
                    raise ValueError('目标批次清单无法读取') from exc
                if not isinstance(manifest, dict):
                    raise ValueError('目标批次清单格式无效')
            else:
                batch_id = f'hard-examples-{datetime.now(timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:8]}'
                collection_id = f'hard-collection-{uuid.uuid4().hex}'
                new_directory = (root / 'frame-batches' / task_id / batch_id).resolve()
                try:
                    new_directory.relative_to(root.resolve())
                except ValueError as exc:
                    raise ValueError('目标目录不在存储根目录内') from exc
                new_directory.mkdir(parents=True, exist_ok=False)
                manifest_path = new_directory / 'manifest.json'
                collection = VideoCollection(id=collection_id, task_id=task_id)
                session.add(collection)
                session.flush()
                batch = FrameBatch(id=batch_id, collection_id=collection_id,
                    manifest_path=manifest_path.relative_to(root).as_posix(), origin_type='hard_example',
                    origin_ref=json.dumps({'hard_example_id': item.id}, ensure_ascii=False))
                session.add(batch)
                session.flush()
                manifest = {'task_id': task_id, 'batch_id': batch_id, 'source': 'hard_example', 'frames': []}
            selected = manifest_path.parent / 'selected'
            if selected.resolve().parent != manifest_path.parent.resolve():
                raise ValueError('目标目录无效')
            selected.mkdir(exist_ok=True)
            frame_id = f'frame-{uuid.uuid4().hex}'
            new_file = selected / f'{frame_id}{extension}'
            new_file.write_bytes(content)
            relpath = new_file.relative_to(root).as_posix()
            video_id = f'image-source-{uuid.uuid4().hex}'
            session.add(VideoAsset(id=video_id, collection_id=batch.collection_id, original_name=new_file.name,
                stored_path=relpath, sha256=digest, size_bytes=len(content)))
            session.flush()
            next_index = (session.scalar(select(func.max(FrameAsset.frame_index)).where(FrameAsset.batch_id == batch.id)) or 0) + 1
            session.add(FrameAsset(id=frame_id, batch_id=batch.id, video_id=video_id, stored_path=relpath,
                sha256=digest, timestamp_ms=0, frame_index=next_index, status='selected', storage_key=relpath, size_bytes=len(content)))
            session.flush()
            session.add(AnnotationImageRecord(frame_id=frame_id, task_id=task_id, image_path=str(new_file),
                width=width, height=height, status='pending', revision=0))
            entry = {'id': frame_id, 'stored_path': relpath, 'status': 'selected', 'frame_index': next_index,
                     'source': 'hard_example', 'hard_example_id': item.id}
            manifest.setdefault('appended_images', []).append(entry)
            if manifest.get('source') in {'hard_example', 'image-upload'}:
                manifest.setdefault('frames', []).append(entry)
            serialized = (yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False)
                          if manifest_path.suffix.lower() in {'.yaml', '.yml'}
                          else json.dumps(manifest, ensure_ascii=False, indent=2))
            temporary_manifest = manifest_path.with_name(f'.{manifest_path.name}.{uuid.uuid4().hex}.tmp')
            try:
                temporary_manifest.write_text(serialized, encoding='utf-8')
                os.replace(temporary_manifest, manifest_path)
            finally:
                temporary_manifest.unlink(missing_ok=True)
            item.status, item.target_batch_id, item.target_frame_id, item.updated_by = 'imported', batch.id, frame_id, actor
            session.flush()
            return {'id': item.id, 'status': item.status, 'target_batch_id': batch.id, 'target_frame_id': frame_id}
    except Exception:
        if new_directory is not None:
            shutil.rmtree(new_directory, ignore_errors=True)
        else:
            if new_file is not None:
                new_file.unlink(missing_ok=True)
            if previous_manifest is not None and manifest_path is not None:
                manifest_path.write_bytes(previous_manifest)
        raise
