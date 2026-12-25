from __future__ import annotations

import io
import json
import math
from pathlib import Path
import uuid

from PIL import Image, ImageOps
from sqlalchemy import delete, func, select

from yolo_factory.common.task_metadata import decode_task_classes
from yolo_factory.registry.database import Registry, session_scope
from yolo_factory.registry.models import Task, TaskClassExample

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
    ) -> TaskClassExample:
        key = class_key.strip()
        normalized_caption = _normalize_caption(caption)
        with session_scope(self.registry) as session:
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
