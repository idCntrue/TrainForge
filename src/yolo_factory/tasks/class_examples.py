from __future__ import annotations

import io
import json
import math
from pathlib import Path
import uuid
import warnings
from pathlib import PureWindowsPath, PurePosixPath

from PIL import Image, ImageOps
from sqlalchemy import delete, func, select

from yolo_factory.common.task_metadata import decode_task_classes
from yolo_factory.registry.database import Registry, session_scope
from yolo_factory.registry.models import AnnotationImageRecord, AnnotationShapeRecord, DatasetRelease, Task, TaskClassExample

MAX_EXAMPLES_PER_CLASS = 3
MAX_CAPTION_LENGTH = 200
MAX_IMAGE_BYTES = 5 * 1024 * 1024
ALLOWED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
EXAMPLE_DIR = "task-class-examples"
THUMBNAIL_DIR = "thumbnails/task-class-examples"
THUMBNAIL_SIZE = (640, 480)


def validate_shapes(shapes_json: str | list, task_type: str) -> list[dict]:
    """Parse and validate hand-drawn outlines for a class example.

    Coordinates are normalized 0..1 in image space. Detect tasks only accept
    rectangles; segment tasks only accept polygons with at least 3 points.
    Every example must carry at least one shape.
    """
    if isinstance(shapes_json, str):
        try:
            raw = json.loads(shapes_json)
        except json.JSONDecodeError as exc:
            raise ValueError("shapes_json must be valid JSON") from exc
    else:
        raw = shapes_json
    if not isinstance(raw, list) or not raw:
        raise ValueError("at least one outline is required")
    if len(raw) > 32:
        raise ValueError("too many outlines on one example image")
    expected = "box" if task_type == "detect" else "polygon"
    normalized: list[dict] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"outline {index + 1} must be an object")
        shape_type = item.get("shape_type")
        if shape_type != expected:
            raise ValueError(f"{task_type} tasks only accept {expected} outlines")
        points = item.get("points")
        if not isinstance(points, list) or not points:
            raise ValueError(f"outline {index + 1} must include points")
        if shape_type == "box":
            if len(points) != 4:
                raise ValueError("box outlines require exactly 2 points (4 numbers)")
        else:
            if len(points) < 6 or len(points) % 2 != 0:
                raise ValueError("polygon outlines require at least 3 points")
        numbers: list[float] = []
        for value in points:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("outline coordinates must be numbers")
            number = float(value)
            if not math.isfinite(number) or number < 0 or number > 1:
                raise ValueError("outline coordinates must be between 0 and 1")
            numbers.append(round(number, 6))
        normalized.append({"shape_type": shape_type, "points": numbers})
    return normalized


def _normalize_caption(caption: str | None) -> str | None:
    if caption is None:
        return None
    value = caption.strip()
    if not value:
        return None
    if len(value) > MAX_CAPTION_LENGTH:
        raise ValueError(f"caption must be at most {MAX_CAPTION_LENGTH} characters")
    return value


def _decode_image(content: bytes) -> Image.Image:
    if not content:
        raise ValueError("example image must not be empty")
    if len(content) > MAX_IMAGE_BYTES:
        raise ValueError(f"example image must be at most {MAX_IMAGE_BYTES} bytes")
    try:
        with Image.open(io.BytesIO(content)) as probe:
            probe.load()
            return ImageOps.exif_transpose(probe).copy()
    except Exception as exc:  # Pillow raises several unrelated types here.
        raise ValueError("example image is not a readable image") from exc


class TaskClassExamplesService:
    def __init__(self, registry: Registry, storage_root: Path) -> None:
        self.registry = registry
        self.root = storage_root.resolve()

    def _task(self, session, task_id: str) -> Task:
        task = session.get(Task, task_id)
        if task is None:
            raise KeyError(task_id)
        return task

    def create_from_annotation(self, task_id: str, *, frame_id: str, class_key: str,
                               shape_ids: list[str] | None, caption: str) -> TaskClassExample:
        if not caption.strip():
            raise ValueError('请填写示例图说明')
        if len(caption.strip()) > MAX_CAPTION_LENGTH:
            raise ValueError('示例图说明不能超过 200 字')
        if shape_ids is not None and len(shape_ids) > 32:
            raise ValueError('示例图最多包含 32 个轮廓')
        if shape_ids is not None and len(shape_ids) != len(set(shape_ids)):
            raise ValueError('不能重复选择轮廓')
        with session_scope(self.registry) as session:
            task = self._task(session, task_id)
            image = session.get(AnnotationImageRecord, frame_id)
            if image is None or image.task_id != task_id:
                raise ValueError('标注图片不存在或不属于当前任务')
            if image.status != 'reviewed':
                raise ValueError('请先审核通过这张图片再设为示例图')
            reviewed_revision = image.revision
            classes, _ = decode_task_classes(task.classes_json)
            if class_key not in classes:
                raise ValueError('所选类别不属于当前任务')
            shapes = list(session.scalars(select(AnnotationShapeRecord).where(
                AnnotationShapeRecord.frame_id == frame_id,
                AnnotationShapeRecord.class_name == class_key,
                AnnotationShapeRecord.status == 'confirmed',
            ).order_by(AnnotationShapeRecord.created_at, AnnotationShapeRecord.id)))
            if shape_ids is not None:
                wanted = set(shape_ids)
                if not wanted or not wanted.issubset({shape.id for shape in shapes}):
                    raise ValueError('所选轮廓不存在、未确认或不属于该类别')
                shapes = [shape for shape in shapes if shape.id in wanted]
            if not shapes:
                raise ValueError('该类没有可用的已确认标注')
            if len(shapes) > 32:
                raise ValueError('示例图最多包含 32 个轮廓')
            normalized = []
            for shape in shapes:
                expected = 'box' if task.task_type == 'detect' else 'polygon'
                if shape.shape_type != expected:
                    raise ValueError('所选轮廓类型与任务不匹配')
                try:
                    coordinates = json.loads(shape.coordinates_json)
                    if not isinstance(coordinates, list) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in coordinates):
                        raise ValueError('invalid coordinates')
                    if expected == 'box':
                        if len(coordinates) != 4:
                            raise ValueError('invalid box')
                        cx, cy, width, height = coordinates
                        if width <= 0 or height <= 0:
                            raise ValueError('invalid box')
                        clamp = lambda value: max(0.0, min(1.0, value))
                        points = [clamp(cx-width/2), clamp(cy-height/2), clamp(cx+width/2), clamp(cy+height/2)]
                        if points[0] >= points[2] or points[1] >= points[3]:
                            raise ValueError('invalid box')
                    else:
                        points = coordinates
                    normalized.append({'shape_type': expected, 'points': points})
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    raise ValueError('标注轮廓数据无效') from exc
            try:
                validate_shapes(normalized, task.task_type)
            except ValueError as exc:
                raise ValueError('标注轮廓数据无效') from exc
            try:
                source = Path(image.image_path)
                path = (source if source.is_absolute() else self.root / source).resolve()
                path.relative_to(self.root)
            except (OSError, ValueError) as exc:
                raise ValueError('标注图片路径无效') from exc
            extension = path.suffix.lower()
            if extension not in ALLOWED_EXTENSIONS:
                raise ValueError('仅支持 JPG、PNG、WebP 图片')
            try:
                with path.open('rb') as stream:
                    content = stream.read(MAX_IMAGE_BYTES + 1)
            except (OSError, ValueError) as exc:
                raise ValueError('标注图片不存在或无法读取') from exc
            if not content or len(content) > MAX_IMAGE_BYTES:
                raise ValueError('标注图片为空或超过 5 MB')
            expected_format = {'.jpg': 'JPEG', '.jpeg': 'JPEG', '.png': 'PNG', '.webp': 'WEBP'}[extension]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('error', Image.DecompressionBombWarning)
                    with Image.open(io.BytesIO(content)) as source_image:
                        if source_image.format != expected_format or source_image.width * source_image.height > 20_000_000:
                            raise ValueError('标注图片格式不匹配或像素超过安全上限')
                        source_image.verify()
                    with Image.open(io.BytesIO(content)) as source_image:
                        source_image.load()
            except ValueError:
                raise
            except Exception as exc:
                raise ValueError('标注图片损坏或无法解码') from exc
        return self.create(task_id, class_key=class_key, caption=caption, shapes_json=json.dumps(normalized), extension=extension, content=content,
                           expected_annotation=(frame_id, reviewed_revision))

    def dataset_image(self, task_id: str, release_id: str, image_path: str) -> tuple[str, bytes]:
        """Read a published release image without allowing paths to escape the release."""
        with session_scope(self.registry) as session:
            self._task(session, task_id)
            release = session.get(DatasetRelease, release_id)
            if release is None:
                raise KeyError(release_id)
            if release.task_id != task_id:
                raise ValueError('数据集版本不属于当前任务')
            if release.status != 'published':
                raise ValueError('只能使用已发布的数据集版本')
            try:
                release_root = (self.root / release.release_path).resolve()
            except (OSError, ValueError) as exc:
                raise ValueError('数据集路径无效') from exc
        try:
            release_root.relative_to(self.root)
        except ValueError as exc:
            raise ValueError('数据集路径不在存储目录内') from exc
        if release_root == self.root:
            raise ValueError('数据集路径不能是存储根目录')
        posix, windows = PurePosixPath(image_path), PureWindowsPath(image_path)
        if not image_path or posix.is_absolute() or windows.is_absolute() or windows.drive or '..' in posix.parts or '..' in windows.parts:
            raise ValueError('图片路径无效')
        try:
            path = (release_root / image_path).resolve()
        except (OSError, ValueError) as exc:
            raise ValueError('图片路径无效') from exc
        try:
            path.relative_to(release_root)
        except ValueError as exc:
            raise ValueError('图片路径超出数据集目录') from exc
        extension = path.suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            raise ValueError('仅支持 JPG、PNG、WebP 图片')
        try:
            with path.open('rb') as stream:
                content = stream.read(MAX_IMAGE_BYTES + 1)
        except (OSError, ValueError) as exc:
            raise ValueError('数据集图片不存在或无法读取') from exc
        if not content or len(content) > MAX_IMAGE_BYTES:
            raise ValueError('图片为空或超过 5 MB')
        expected = {'.jpg': 'JPEG', '.jpeg': 'JPEG', '.png': 'PNG', '.webp': 'WEBP'}[extension]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(content)) as image:
                    if image.format != expected or image.width * image.height > 20_000_000:
                        raise ValueError('图片格式不匹配或像素超过安全上限')
                    image.verify()
                with Image.open(io.BytesIO(content)) as image:
                    image.load()
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError('数据集图片损坏或无法解码') from exc
        return extension, content

    def replace_from_dataset(self, task_id: str, example_id: str, *, extension: str, content: bytes,
                             shapes_json: str | None, caption: str | None, sort_order: int | None) -> TaskClassExample:
        new_storage = new_thumb = None
        try:
            with session_scope(self.registry) as session:
                task = self._task(session, task_id)
                example = session.get(TaskClassExample, example_id)
                if example is None or example.task_id != task_id:
                    raise KeyError(example_id)
                if not (caption if caption is not None else example.caption or '').strip():
                    raise ValueError('请填写示例图说明')
                if shapes_json is None:
                    raise ValueError('更换图片后请重新绘制轮廓')
                shapes = validate_shapes(shapes_json, task.task_type)
                if sort_order is not None and sort_order < 0:
                    raise ValueError('排序不能小于零')
                old_storage, old_thumb = example.storage_key, example.thumb_key
                file_id = f'{example_id}-{uuid.uuid4().hex}'
                try:
                    new_storage, new_thumb = self._write_files(file_id, task_id, extension, content)
                except Exception:
                    self._remove_files(f'{EXAMPLE_DIR}/{task_id}/{file_id}{extension}', f'{THUMBNAIL_DIR}/{file_id}.jpg')
                    raise
                example.storage_key, example.thumb_key = new_storage, new_thumb
                example.shapes_json = json.dumps(shapes, ensure_ascii=False)
                if caption is not None:
                    example.caption = _normalize_caption(caption)
                if sort_order is not None:
                    example.sort_order = sort_order
                session.flush()
                session.refresh(example)
        except Exception:
            if new_storage:
                self._remove_files(new_storage, new_thumb)
            raise
        self._remove_files(old_storage, old_thumb)
        return example

    def _write_files(self, example_id: str, task_id: str, extension: str, content: bytes) -> tuple[str, str]:
        image = _decode_image(content)
        relative_image = f"{EXAMPLE_DIR}/{task_id}/{example_id}{extension}"
        image_path = (self.root / relative_image).resolve()
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(content)

        relative_thumb = f"{THUMBNAIL_DIR}/{example_id}.jpg"
        thumb_path = (self.root / relative_thumb).resolve()
        thumb_path.parent.mkdir(parents=True, exist_ok=True)
        thumbnail = image.copy()
        thumbnail.thumbnail(THUMBNAIL_SIZE)
        if thumbnail.mode != "RGB":
            thumbnail = thumbnail.convert("RGB")
        thumbnail.save(thumb_path, format="JPEG", quality=85, optimize=True)
        return relative_image, relative_thumb

    def _remove_files(self, storage_key: str | None, thumb_key: str | None) -> None:
        for relative in (storage_key, thumb_key):
            if not relative:
                continue
            path = (self.root / relative).resolve()
            try:
                path.relative_to(self.root)
            except ValueError:
                continue
            if path.is_file():
                try:
                    path.unlink()
                except OSError:
                    pass

    def list(self, task_id: str) -> list[TaskClassExample]:
        with session_scope(self.registry) as session:
            self._task(session, task_id)
            return list(session.scalars(
                select(TaskClassExample)
                .where(TaskClassExample.task_id == task_id)
                .order_by(TaskClassExample.class_key, TaskClassExample.sort_order, TaskClassExample.created_at, TaskClassExample.id)
            ))

    def get(self, example_id: str) -> TaskClassExample:
        with session_scope(self.registry) as session:
            example = session.get(TaskClassExample, example_id)
            if example is None:
                raise KeyError(example_id)
            return example

    def create(
        self,
        task_id: str,
        *,
        class_key: str,
        caption: str | None,
        shapes_json: str,
        extension: str,
        content: bytes,
        expected_annotation: tuple[str, int] | None = None,
    ) -> TaskClassExample:
        key = class_key.strip()
        normalized_caption = _normalize_caption(caption)
        with session_scope(self.registry) as session:
            # Serialize with task-type changes before reading its contract.
            session.connection().exec_driver_sql('BEGIN IMMEDIATE')
            if expected_annotation is not None:
                # Lock writers until the example row is committed so a review
                # cannot be revoked between validation and copying its shapes.
                frame_id, revision = expected_annotation
                image = session.get(AnnotationImageRecord, frame_id)
                if image is None or image.task_id != task_id or image.status != 'reviewed' or image.revision != revision:
                    raise ValueError('标注状态已变化，请重新审核后再设为示例图')
            task = self._task(session, task_id)
            classes, _ = decode_task_classes(task.classes_json)
            if key not in classes:
                raise ValueError("class_key must be a declared task class")
            shapes = validate_shapes(shapes_json, task.task_type)
            existing = int(session.scalar(
                select(func.count()).select_from(TaskClassExample).where(
                    TaskClassExample.task_id == task_id,
                    TaskClassExample.class_key == key,
                )
            ) or 0)
            if existing >= MAX_EXAMPLES_PER_CLASS:
                raise ValueError(f"each class allows at most {MAX_EXAMPLES_PER_CLASS} example images")
            example_id = f"example-{uuid.uuid4().hex}"
            storage_key, thumb_key = self._write_files(example_id, task_id, extension, content)
            try:
                next_order = int(session.scalar(
                    select(func.coalesce(func.max(TaskClassExample.sort_order), -1)).where(
                        TaskClassExample.task_id == task_id,
                        TaskClassExample.class_key == key,
                    )
                ) or 0) + 1
                example = TaskClassExample(
                    id=example_id,
                    task_id=task_id,
                    class_key=key,
                    storage_key=storage_key,
                    thumb_key=thumb_key,
                    caption=normalized_caption,
                    shapes_json=json.dumps(shapes, ensure_ascii=False),
                    sort_order=next_order,
                )
                session.add(example)
                session.flush()
                session.refresh(example)
                return example
            except Exception:
                self._remove_files(storage_key, thumb_key)
                raise

    def update(
        self,
        task_id: str,
        example_id: str,
        *,
        caption: str | None = None,
        shapes_json: str | None = None,
        sort_order: int | None = None,
        extension: str | None = None,
        content: bytes | None = None,
    ) -> TaskClassExample:
        with session_scope(self.registry) as session:
            task = self._task(session, task_id)
            example = session.get(TaskClassExample, example_id)
            if example is None or example.task_id != task_id:
                raise KeyError(example_id)
            if shapes_json is not None:
                shapes = validate_shapes(shapes_json, task.task_type)
                example.shapes_json = json.dumps(shapes, ensure_ascii=False)
            if caption is not None:
                example.caption = _normalize_caption(caption)
            if sort_order is not None:
                if sort_order < 0:
                    raise ValueError("sort_order must not be negative")
                example.sort_order = sort_order
            old_storage, old_thumb = example.storage_key, example.thumb_key
            new_storage = new_thumb = None
            if content is not None:
                if extension is None:
                    raise ValueError("image extension is required when replacing the image")
                new_storage, new_thumb = self._write_files(example.id, task_id, extension, content)
                example.storage_key = new_storage
                example.thumb_key = new_thumb
            try:
                session.flush()
                session.refresh(example)
            except Exception:
                if new_storage:
                    self._remove_files(new_storage, new_thumb)
                raise
        if content is not None and old_storage != example.storage_key:
            self._remove_files(old_storage, old_thumb)
        return example

    def delete(self, task_id: str, example_id: str) -> None:
        with session_scope(self.registry) as session:
            self._task(session, task_id)
            example = session.get(TaskClassExample, example_id)
            if example is None or example.task_id != task_id:
                raise KeyError(example_id)
            storage_key, thumb_key = example.storage_key, example.thumb_key
            session.delete(example)
        self._remove_files(storage_key, thumb_key)

    def remove_for_task(self, session, task_id: str) -> list[Path]:
        """Delete every example row for a task inside an existing session.

        Returns the managed files/directories the caller should remove after
        the database transaction commits.
        """
        examples = list(session.scalars(
            select(TaskClassExample).where(TaskClassExample.task_id == task_id)
        ))
        paths: list[Path] = []
        for example in examples:
            for relative in (example.storage_key, example.thumb_key):
                if relative:
                    paths.append((self.root / relative).resolve())
        session.execute(delete(TaskClassExample).where(TaskClassExample.task_id == task_id))
        paths.append((self.root / EXAMPLE_DIR / task_id).resolve())
        return paths

    def media_path(self, example: TaskClassExample, kind: str) -> Path:
        relative = example.storage_key if kind == "image" else example.thumb_key
        if not relative:
            return (self.root / EXAMPLE_DIR / "__missing__").resolve()
        path = (self.root / relative).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise KeyError("example media outside storage root") from exc
        return path
