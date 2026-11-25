"""Read-only annotation quality analysis.

Everything in this module inspects existing annotations and reports issues.
It never mutates images, shapes or statuses, so it is safe to run at any time.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from sqlalchemy import select

from yolo_factory.registry.database import Registry, session_scope
from yolo_factory.registry.models import AnnotationImageRecord, AnnotationShapeRecord, FrameAsset, Task, VideoAsset

DUPLICATE_IOU_THRESHOLD = 0.90
CROSS_CLASS_IOU_THRESHOLD = 0.85
TINY_AREA_THRESHOLD = 0.0004  # 0.04% of the image
HUGE_AREA_THRESHOLD = 0.90
LOW_CONFIDENCE_THRESHOLD = 0.50
MAX_ISSUES = 500

_BOUNDS_EPSILON = 1e-6


@dataclass(frozen=True)
class AnnotationQualityIssue:
    code: str
    severity: str
    frame_id: str
    message: str
    shape_id: str | None = None
    related_shape_id: str | None = None
    class_name: str | None = None
    object_number: int | None = None
    related_object_number: int | None = None
    source_name: str | None = None
    frame_index: int | None = None


@dataclass(frozen=True)
class AnnotationQualityReport:
    task_id: str
    scanned_images: int
    scanned_shapes: int
    images_with_issues: int
    error_count: int
    warning_count: int
    code_counts: dict[str, int] = field(default_factory=dict)
    issues: list[dict] = field(default_factory=list)
    truncated: bool = False

    def model_dump(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class _ShapeSnapshot:
    id: str
    class_id: int
    class_name: str
    shape_type: str
    coordinates: list[float]
    status: str
    confidence: float | None


def analyze_annotation_quality(
    registry: Registry,
    *,
    task_id: str,
    low_confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
    max_issues: int = MAX_ISSUES,
) -> AnnotationQualityReport:
    with session_scope(registry) as session:
        if session.get(Task, task_id) is None:
            raise KeyError(task_id)
        statement = (
            select(
                AnnotationImageRecord,
                FrameAsset.frame_index,
                VideoAsset.original_name,
                AnnotationShapeRecord,
            )
            .join(FrameAsset, FrameAsset.id == AnnotationImageRecord.frame_id)
            .outerjoin(VideoAsset, VideoAsset.id == FrameAsset.video_id)
            .outerjoin(
                AnnotationShapeRecord,
                (AnnotationShapeRecord.frame_id == AnnotationImageRecord.frame_id)
                & (AnnotationShapeRecord.status != "rejected"),
            )
            .where(
                AnnotationImageRecord.task_id == task_id,
                FrameAsset.lifecycle_status == "active",
            )
            .order_by(
                AnnotationImageRecord.created_at,
                AnnotationImageRecord.frame_id,
                AnnotationShapeRecord.created_at,
                AnnotationShapeRecord.id,
            )
        )
        images: list[tuple[str, int | None, str | None, list[_ShapeSnapshot]]] = []
        current_frame_id: str | None = None
        for image_record, frame_index, source_name, shape_record in session.execute(statement):
            if image_record.frame_id != current_frame_id:
                current_frame_id = image_record.frame_id
                images.append((image_record.frame_id, frame_index, source_name, []))
            if shape_record is not None:
                images[-1][3].append(_snapshot_shape(shape_record))

    issues: list[AnnotationQualityIssue] = []
    truncated = False

    def add(issue: AnnotationQualityIssue) -> None:
        nonlocal truncated
        if len(issues) >= max_issues:
            truncated = True
            return
        issues.append(issue)

    scanned_shapes = 0
    images_with_issues = 0
    for frame_id, frame_index, source_name, shapes in images:
        scanned_shapes += len(shapes)
        frame_issues = _analyze_frame(
            frame_id,
            shapes,
            source_name=source_name,
            frame_index=frame_index,
            low_confidence_threshold=low_confidence_threshold,
        )
        if frame_issues:
            images_with_issues += 1
        for issue in frame_issues:
            add(issue)

    error_count = sum(1 for issue in issues if issue.severity == "error")
    warning_count = sum(1 for issue in issues if issue.severity == "warning")
    code_counts: dict[str, int] = {}
    for issue in issues:
        code_counts[issue.code] = code_counts.get(issue.code, 0) + 1

    return AnnotationQualityReport(
        task_id=task_id,
        scanned_images=len(images),
        scanned_shapes=scanned_shapes,
        images_with_issues=images_with_issues,
        error_count=error_count,
        warning_count=warning_count,
        code_counts=dict(sorted(code_counts.items())),
        issues=[asdict(issue) for issue in issues],
        truncated=truncated,
    )


def _snapshot_shape(record: AnnotationShapeRecord) -> _ShapeSnapshot:
    try:
        raw = json.loads(record.coordinates_json)
        coordinates = [float(value) for value in raw]
    except (TypeError, ValueError):
        coordinates = []
    return _ShapeSnapshot(
        id=record.id,
        class_id=record.class_id,
        class_name=record.class_name,
        shape_type=record.shape_type,
        coordinates=coordinates,
        status=record.status,
        confidence=record.confidence,
    )


def _analyze_frame(
    frame_id: str,
    shapes: list[_ShapeSnapshot],
    *,
    source_name: str | None,
    frame_index: int | None,
    low_confidence_threshold: float,
) -> list[AnnotationQualityIssue]:
    issues: list[AnnotationQualityIssue] = []
    geometry: list[tuple[_ShapeSnapshot, tuple[float, float, float, float]]] = []

    def add(code: str, severity: str, message: str, shape: _ShapeSnapshot, number: int, **extra) -> None:
        issues.append(AnnotationQualityIssue(
            code=code,
            severity=severity,
            frame_id=frame_id,
            message=message,
            shape_id=shape.id,
            class_name=shape.class_name,
            object_number=number,
            source_name=source_name,
            frame_index=frame_index,
            **extra,
        ))

    for index, shape in enumerate(shapes):
        number = index + 1
        if shape.shape_type == "box":
            if len(shape.coordinates) != 4:
                add("invalid_shape", "error", "框坐标不完整，无法用于训练", shape, number)
                continue
            x, y, width, height = shape.coordinates
            if width <= 0 or height <= 0:
                add("degenerate_box", "error", "框宽或高为 0，导出时会被丢弃", shape, number)
                continue
            if (
                x - width / 2 < -_BOUNDS_EPSILON
                or x + width / 2 > 1 + _BOUNDS_EPSILON
                or y - height / 2 < -_BOUNDS_EPSILON
                or y + height / 2 > 1 + _BOUNDS_EPSILON
            ):
                add("out_of_bounds", "error", "框超出画面边界，训练时坐标会失真", shape, number)
            area = width * height
            geometry.append((shape, (x, y, width, height)))
        elif shape.shape_type == "polygon":
            if len(shape.coordinates) < 6 or len(shape.coordinates) % 2:
                add("invalid_shape", "error", "多边形点数不足，无法用于训练", shape, number)
                continue
            area = _polygon_area(shape.coordinates)
        else:
            add("invalid_shape", "error", f"不支持的标注类型：{shape.shape_type}", shape, number)
            continue

        if area < TINY_AREA_THRESHOLD:
            add("tiny_shape", "warning", f"目标只占画面 {area * 100:.3f}%，可能是误点或杂框", shape, number)
        elif area > HUGE_AREA_THRESHOLD:
            add("huge_shape", "warning", f"目标占画面 {area * 100:.0f}%，可能是整图框或标错范围", shape, number)

        if shape.status == "draft" and shape.confidence is not None and shape.confidence < low_confidence_threshold:
            add(
                "low_confidence_draft",
                "warning",
                f"模型草稿置信度 {shape.confidence:.2f} 尚未确认，采纳前请确认不是误检",
                shape,
                number,
            )

    for first in range(len(geometry)):
        first_shape, first_box = geometry[first]
        for second in range(first + 1, len(geometry)):
            second_shape, second_box = geometry[second]
            iou = _box_iou(first_box, second_box)
            if iou <= 0:
                continue
            if first_shape.class_id == second_shape.class_id:
                if iou >= DUPLICATE_IOU_THRESHOLD:
                    issues.append(AnnotationQualityIssue(
                        code="duplicate_box",
                        severity="error",
                        frame_id=frame_id,
                        shape_id=first_shape.id,
                        related_shape_id=second_shape.id,
                        class_name=first_shape.class_name,
                        object_number=first + 1,
                        related_object_number=second + 1,
                        message=f"对象 #{first + 1} 与 #{second + 1} 几乎完全重合（IoU {iou:.2f}），可能重复标注",
                        source_name=source_name,
                        frame_index=frame_index,
                    ))
            elif iou >= CROSS_CLASS_IOU_THRESHOLD:
                issues.append(AnnotationQualityIssue(
                    code="cross_class_overlap",
                    severity="warning",
                    frame_id=frame_id,
                    shape_id=first_shape.id,
                    related_shape_id=second_shape.id,
                    class_name=first_shape.class_name,
                    object_number=first + 1,
                    related_object_number=second + 1,
                    message=(
                        f"对象 #{first + 1}（{first_shape.class_name}）与 #{second + 1}"
                        f"（{second_shape.class_name}）重叠度过高（IoU {iou:.2f}），可能同一目标标了两次"
                    ),
                    source_name=source_name,
                    frame_index=frame_index,
                ))
    return issues


def _box_iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    x1, y1, w1, h1 = first
    x2, y2, w2, h2 = second
    left = max(x1 - w1 / 2, x2 - w2 / 2)
    right = min(x1 + w1 / 2, x2 + w2 / 2)
    top = max(y1 - h1 / 2, y2 - h2 / 2)
    bottom = min(y1 + h1 / 2, y2 + h2 / 2)
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    union = w1 * h1 + w2 * h2 - intersection
    return intersection / union if union > 0 else 0.0


def _polygon_area(coordinates: list[float]) -> float:
    points = list(zip(coordinates[::2], coordinates[1::2]))
    if len(points) < 3:
        return 0.0
    total = 0.0
    for index in range(len(points)):
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2
