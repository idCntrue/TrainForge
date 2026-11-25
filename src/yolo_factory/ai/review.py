from __future__ import annotations

import base64
import io
import json
import os
import re
import uuid
from datetime import datetime, timezone

from PIL import Image, ImageDraw, ImageFont, ImageOps
from sqlalchemy import select

from yolo_factory.ai import provider
from yolo_factory.ai.models import AiFrameReview
from yolo_factory.ai.service import AiConnectionError, AiConnectionService, as_utc, estimate_cost
from yolo_factory.annotations.domain import AnnotationImage
from yolo_factory.registry.database import Registry, session_scope

# The frame is downscaled before it leaves the server: long edge 1024 keeps
# small-object detail for the common 1080p/4K sources while capping both cost
# and request size. Override per deployment when a task needs finer detail.
DEFAULT_MAX_EDGE = 1024
DEFAULT_JPEG_QUALITY = 80
REVIEW_MAX_TOKENS = 1200
MAX_FINDINGS = 8
MAX_PROMPT_CLASSES = 300
MAX_PROMPT_SHAPES = 200

FINDING_KINDS = ("missing", "wrong_class", "duplicate", "loose_box")

# Each annotation is drawn on the frame before it is sent: a model that only
# gets normalized numbers cannot tell whether a box hugs its target, which
# made every review come back "ok".
OVERLAY_COLORS = (
    (255, 59, 48),
    (0, 122, 255),
    (52, 199, 89),
    (255, 159, 10),
    (175, 82, 222),
    (48, 209, 217),
)

REVIEW_PROMPT_HEADER = """你是目标检测数据集的标注复核员。你的工作不是重新画框，而是对照图片找出当前标注里明显的问题。

图片上已经画出了当前标注：每条标注是一条彩色线，旁边标着 S1、S2…，编号和下面的列表一一对应；box 画成矩形，polygon 画成实际轮廓。文本里给的坐标是这些轮廓的外接矩形（按原图归一化到 0-1），只用来帮你定位。

规则：
- 看到明确问题就要报，不要因为怕报错就一律给 ok。
- 只报你能指出具体位置和方向的问题；完全没把握的猜测不要写。
- 最多报告 {max_findings} 条。
- 允许的问题类型：
  - missing：画面里有明显属于允许类别的目标，但没有对应轮廓
  - wrong_class：某个已有轮廓的类别明显标错，用 expected_class 指出正确类别
  - duplicate：两个已有轮廓明显框住同一个目标
  - loose_box：某个已有轮廓明显偏离目标、只盖住目标的一部分，或尺寸与目标严重不符；报的时候说清往哪个方向偏、多了或少了哪一边
- 轮廓是手绘的，边缘几个像素的误差算正常；只有明显偏离才报 loose_box。
- verdict 为 ok 时 findings 必须为空数组。

任务类型：{task_type}
图像尺寸：{width} × {height} 像素{scale_note}
允许的类别（序号=名称）：{classes}

当前标注（外接框格式 x1,y1,x2,y2，均已归一化）：
{shapes}

只输出一个 JSON 对象，不要 markdown 代码块、不要解释：
{{"verdict": "ok" 或 "suspect", "summary": "一句话结论，不超过50字", "findings": [{{"kind": "missing|wrong_class|duplicate|loose_box", "ref": "S1 或 null", "expected_class": "类别名或 null", "message": "不超过60字", "confidence": 0.0到1.0的数字}}]}}
"""


class ReviewError(Exception):
    def __init__(self, code: str, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail


def _bbox(shape) -> tuple[float, float, float, float]:
    coords = list(shape.coordinates)
    if shape.shape_type == "polygon":
        xs = coords[0::2]
        ys = coords[1::2]
        if not xs or not ys:
            return (0.0, 0.0, 0.0, 0.0)
        return (min(xs), min(ys), max(xs), max(ys))
    # Stored boxes are (x_center, y_center, width, height), normalized.
    cx, cy, width, height = (coords + [0.0, 0.0, 0.0, 0.0])[:4]
    return (
        max(0.0, cx - width / 2),
        max(0.0, cy - height / 2),
        min(1.0, cx + width / 2),
        min(1.0, cy + height / 2),
    )


def prompt_shapes(image: AnnotationImage) -> tuple:
    """The shapes that actually reach the prompt, in their ``S1..Sn`` order."""
    return tuple(image.shapes[:MAX_PROMPT_SHAPES])


def build_prompt(
    image: AnnotationImage,
    *,
    max_findings: int = MAX_FINDINGS,
    max_edge: int = DEFAULT_MAX_EDGE,
) -> tuple[str, dict[str, str]]:
    """Return the prompt plus the ``S1 -> shape_id`` map used to check answers.

    Short refs keep long database ids out of the prompt and make an invented
    reference easy to detect and drop.
    """
    classes = list(image.classes)[:MAX_PROMPT_CLASSES]
    class_text = "、".join(f"{index}={name}" for index, name in enumerate(classes)) or "（无）"
    lines: list[str] = []
    refs: dict[str, str] = {}
    for shape in prompt_shapes(image):
        ref = f"S{len(refs) + 1}"
        refs[ref] = shape.id
        x1, y1, x2, y2 = _bbox(shape)
        draft = " [草稿]" if shape.status == "draft" else ""
        outline = (
            f" 实际形状见图片上的 {ref} 轮廓（{len(shape.coordinates) // 2} 个顶点）"
            if shape.shape_type == "polygon"
            else ""
        )
        lines.append(
            f"{ref} 类别={shape.class_name} 类型={shape.shape_type}{draft} "
            f"外接框=({x1:.3f},{y1:.3f},{x2:.3f},{y2:.3f}){outline}"
        )
    shape_text = "\n".join(lines) if lines else "（这张图目前没有任何标注框）"
    scale_note = ""
    if max(image.width, image.height) > max_edge:
        scale_note = f"（发给你的图片已缩放到长边 {max_edge} 像素，坐标仍按原图归一化）"
    prompt = REVIEW_PROMPT_HEADER.format(
        max_findings=max_findings,
        task_type=image.task_type,
        width=image.width,
        height=image.height,
        scale_note=scale_note,
        classes=class_text,
        shapes=shape_text,
    )
    return prompt, refs


def _shape_outline(shape, width: int, height: int) -> tuple[list[tuple[int, int]], bool]:
    """Pixel outline for one shape on a ``width × height`` frame.

    Returns ``(points, closed)``: a polygon becomes its real vertices, a box
    becomes the two opposite corners.
    """
    if shape.shape_type == "polygon":
        coords = list(shape.coordinates)
        points = [
            (int(round(coords[index] * width)), int(round(coords[index + 1] * height)))
            for index in range(0, len(coords) - 1, 2)
        ]
        return points, len(points) >= 3
    x1, y1, x2, y2 = _bbox(shape)
    return [
        (int(round(x1 * width)), int(round(y1 * height))),
        (int(round(x2 * width)), int(round(y2 * height))),
    ], False


def _draw_annotations(image: Image.Image, shapes, *, font: ImageFont.ImageFont) -> None:
    """Draw every shape in place, labelled ``S1..Sn`` to match the prompt."""
    width, height = image.size
    draw = ImageDraw.Draw(image, "RGBA")
    line_width = max(2, round(min(width, height) / 220))
    for index, shape in enumerate(shapes):
        color = OVERLAY_COLORS[index % len(OVERLAY_COLORS)]
        points, closed = _shape_outline(shape, width, height)
        if len(points) < 2:
            continue
        if closed:
            draw.polygon(points, fill=color + (60,))
            draw.line(points + [points[0]], fill=color + (255,), width=line_width, joint="curve")
            anchor = (min(point[0] for point in points), min(point[1] for point in points))
        else:
            (x1, y1), (x2, y2) = points
            draw.rectangle([x1, y1, x2, y2], fill=color + (36,), outline=color + (255,), width=line_width)
            anchor = (x1, y1)
        label = f"S{index + 1}"
        _, _, label_right, label_bottom = draw.textbbox((0, 0), label, font=font)
        text_x = min(max(0, anchor[0] + line_width + 1), max(0, width - label_right - 4))
        text_y = min(max(0, anchor[1] + line_width + 1), max(0, height - label_bottom - 4))
        left, top, right, bottom = draw.textbbox((text_x, text_y), label, font=font)
        draw.rectangle([left - 2, top - 2, right + 2, bottom + 2], fill=color + (235,))
        draw.text((text_x, text_y), label, font=font, fill=(255, 255, 255, 255))


def encode_frame(
    path: str,
    *,
    max_edge: int = DEFAULT_MAX_EDGE,
    quality: int = DEFAULT_JPEG_QUALITY,
    shapes=(),
) -> tuple[str, str]:
    """Load, downscale, overlay the annotations and JPEG-encode one frame.

    The overlay is what makes a review possible: the model has to *see* the
    box to judge whether it hugs its target. Returns ``(base64, media_type)``.
    Raises ``ReviewError`` when the file is missing or cannot be decoded.
    """
    try:
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw)
            image = image.convert("RGB")
            width, height = image.size
            longest = max(width, height)
            if longest > max_edge:
                scale = max_edge / float(longest)
                image = image.resize(
                    (max(1, round(width * scale)), max(1, round(height * scale))),
                    Image.LANCZOS,
                )
            if shapes:
                try:
                    font = ImageFont.load_default(size=max(14, round(min(image.size) / 34)))
                except TypeError:  # Pillow < 10.1 has no sized default font
                    font = ImageFont.load_default()
                _draw_annotations(image, shapes, font=font)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=quality, optimize=True)
    except FileNotFoundError as exc:
        raise ReviewError("image_missing", "找不到这张图片的文件") from exc
    except (OSError, ValueError) as exc:
        raise ReviewError("image_unreadable", f"图片无法读取：{exc}") from exc
    return base64.b64encode(buffer.getvalue()).decode("ascii"), "image/jpeg"


def _extract_json(text: str) -> dict:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ReviewError(
            "invalid_output",
            "模型没有按要求返回 JSON，请换一个模型或推理档位重试",
            detail=cleaned[:300],
        )
    try:
        payload = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ReviewError(
            "invalid_output",
            f"模型返回的 JSON 无法解析：{exc.msg}",
            detail=cleaned[start : start + 300],
        ) from exc
    if not isinstance(payload, dict):
        raise ReviewError("invalid_output", "模型返回的 JSON 结构不正确")
    return payload


def parse_review(
    text: str,
    refs: dict[str, str],
    class_names: list[str],
) -> dict:
    """Validate the model's answer against the frame it was shown.

    Anything that cannot be tied to a real box is dropped and counted, never
    silently trusted. A non-empty findings list forces ``suspect`` so the page
    cannot show "正常" above a list of problems.
    """
    payload = _extract_json(text)
    verdict = str(payload.get("verdict") or "").strip().lower()
    if verdict not in ("ok", "suspect"):
        raise ReviewError(
            "invalid_output",
            "模型返回的 verdict 只能是 ok 或 suspect",
            detail=json.dumps(payload, ensure_ascii=False)[:300],
        )
    summary = str(payload.get("summary") or "").strip()[:160]
    raw_findings = payload.get("findings")
    if not isinstance(raw_findings, list):
        raw_findings = []
    dropped = 0
    findings: list[dict] = []
    known_classes = set(class_names)
    for item in raw_findings:
        if len(findings) >= MAX_FINDINGS:
            dropped += 1
            continue
        if not isinstance(item, dict):
            dropped += 1
            continue
        kind = str(item.get("kind") or "").strip()
        if kind not in FINDING_KINDS:
            dropped += 1
            continue
        message = str(item.get("message") or "").strip()[:200]
        if not message:
            dropped += 1
            continue
        ref = str(item.get("ref") or "").strip().upper()
        shape_id = None
        if kind != "missing":
            if not ref:
                dropped += 1
                continue
            shape_id = refs.get(ref)
            if shape_id is None:
                # The model invented a reference; the message may still be
                # useful, so keep it without a link rather than losing it.
                dropped += 1
        expected = item.get("expected_class")
        expected_class = (
            str(expected).strip()[:120]
            if kind == "wrong_class" and isinstance(expected, str) and str(expected).strip()
            else None
        )
        if expected_class is not None and known_classes and expected_class not in known_classes:
            expected_class = None
        confidence = item.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            confidence = None
        else:
            confidence = max(0.0, min(1.0, round(float(confidence), 3)))
        findings.append(
            {
                "kind": kind,
                "shape_id": shape_id,
                "ref": ref or None,
                "expected_class": expected_class,
                "message": message,
                "confidence": confidence,
            }
        )
    if findings and verdict == "ok":
        verdict = "suspect"
    if not findings and verdict == "suspect" and not summary:
        summary = "模型认为存在问题，但没有给出可定位的细节"
    return {
        "verdict": verdict,
        "summary": summary or ("未发现明显问题" if not findings else ""),
        "findings": findings,
        "dropped": dropped,
    }


def _serialize(row: AiFrameReview) -> dict:
    try:
        findings = json.loads(row.findings_json or "[]")
    except json.JSONDecodeError:
        findings = []
    return {
        "id": row.id,
        "frame_id": row.frame_id,
        "task_id": row.task_id,
        "connection_id": row.connection_id,
        "connection_name": row.connection_name,
        "model": row.model,
        "level": row.level,
        "verdict": row.verdict,
        "summary": row.summary,
        "findings": findings if isinstance(findings, list) else [],
        "dropped": int(row.dropped_json or 0),
        "shape_count": int(row.shape_count or 0),
        "prompt_tokens": int(row.prompt_tokens or 0),
        "completion_tokens": int(row.completion_tokens or 0),
        "estimated_cost": row.estimated_cost,
        "currency": row.currency,
        "latency_ms": row.latency_ms,
        "created_at": as_utc(row.created_at),
    }


class AiReviewService:
    """Read-only AI review of one frame's current annotations."""

    def __init__(
        self,
        registry: Registry,
        connections: AiConnectionService,
        annotations,
        environ=os.environ,
    ) -> None:
        self._registry = registry
        self._connections = connections
        self._annotations = annotations
        self._environ = environ

    def _max_edge(self) -> int:
        raw = (self._environ.get("YOLO_FACTORY_AI_REVIEW_MAX_EDGE") or "").strip()
        try:
            value = int(raw) if raw else DEFAULT_MAX_EDGE
        except ValueError:
            value = DEFAULT_MAX_EDGE
        return max(512, min(2048, value))

    def _default_connection(self, user_id: str, offset_minutes: int) -> str | None:
        for item in self._connections.list_connections(user_id, offset_minutes):
            if not item["enabled"]:
                continue
            if item["default_model"] or item["models"]:
                return item["id"]
        return None

    def review(
        self,
        frame_id: str,
        user_id: str,
        *,
        connection_id: str | None = None,
        model: str | None = None,
        level: str | None = None,
        offset_minutes: int = 480,
    ) -> dict:
        try:
            image = self._annotations.get_required(frame_id)
        except KeyError as exc:
            raise ReviewError("not_found", "标注图片不存在") from exc
        chosen_connection = (connection_id or "").strip() or self._default_connection(
            user_id, offset_minutes
        )
        if not chosen_connection:
            raise ReviewError(
                "missing_connection",
                "还没有可用的 AI 接入点，请先到「AI 接入」添加并刷新模型列表",
            )
        try:
            runtime = self._connections.prepare_call(
                chosen_connection,
                user_id,
                model=model,
                level=level,
                offset_minutes=offset_minutes,
            )
        except AiConnectionError as exc:
            raise ReviewError(exc.code, exc.message) from exc

        prompt, refs = build_prompt(image, max_edge=self._max_edge())
        image_b64, media_type = encode_frame(
            image.image_path,
            max_edge=self._max_edge(),
            shapes=prompt_shapes(image),
        )
        try:
            completion = provider.complete(
                base_url=runtime["base_url"],
                api_key=runtime["api_key"],
                model=runtime["model"],
                prompt=prompt,
                style=runtime["style"],
                image_b64=image_b64,
                media_type=media_type,
                max_tokens=REVIEW_MAX_TOKENS,
                reasoning=runtime["reasoning"],
                auth_header=runtime["auth_header"],
                auth_prefix=runtime["auth_prefix"],
                environ=self._environ,
            )
        except provider.ProviderError as exc:
            self._connections.record_usage(
                user_id=user_id,
                connection_id=runtime["connection_id"],
                connection_name=runtime["name"],
                model=runtime["model"],
                purpose="annotation_assist",
                status="failed",
                frame_id=frame_id,
                error_code=exc.code,
                currency=runtime["currency"],
                input_price_per_million=runtime["price_in"],
                output_price_per_million=runtime["price_out"],
            )
            raise ReviewError(exc.code, exc.message) from exc

        try:
            parsed = parse_review(completion.text, refs, list(image.classes))
        except ReviewError:
            self._connections.record_usage(
                user_id=user_id,
                connection_id=runtime["connection_id"],
                connection_name=runtime["name"],
                model=runtime["model"],
                purpose="annotation_assist",
                status="failed",
                prompt_tokens=completion.prompt_tokens,
                completion_tokens=completion.completion_tokens,
                latency_ms=completion.latency_ms,
                frame_id=frame_id,
                error_code="invalid_output",
                currency=runtime["currency"],
                input_price_per_million=runtime["price_in"],
                output_price_per_million=runtime["price_out"],
            )
            raise

        self._connections.record_usage(
            user_id=user_id,
            connection_id=runtime["connection_id"],
            connection_name=runtime["name"],
            model=runtime["model"],
            purpose="annotation_assist",
            status="success",
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            latency_ms=completion.latency_ms,
            frame_id=frame_id,
            currency=runtime["currency"],
            input_price_per_million=runtime["price_in"],
            output_price_per_million=runtime["price_out"],
        )
        cost = estimate_cost(
            runtime["price_in"],
            runtime["price_out"],
            completion.prompt_tokens,
            completion.completion_tokens,
        )
        row = AiFrameReview(
            id=f"air-{uuid.uuid4().hex}",
            user_id=user_id,
            frame_id=frame_id,
            task_id=image.task_id,
            connection_id=runtime["connection_id"],
            connection_name=runtime["name"],
            model=runtime["model"],
            level=runtime["level"],
            verdict=parsed["verdict"],
            summary=parsed["summary"],
            findings_json=json.dumps(parsed["findings"], ensure_ascii=False),
            dropped_json=parsed["dropped"],
            shape_count=len(image.shapes),
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            estimated_cost=cost,
            currency=runtime["currency"],
            latency_ms=completion.latency_ms,
            created_at=datetime.now(timezone.utc),
        )
        with session_scope(self._registry) as session:
            session.add(row)
            session.flush()
            return _serialize(row)

    def latest(self, frame_id: str, user_id: str) -> dict | None:
        with session_scope(self._registry) as session:
            row = session.scalars(
                select(AiFrameReview)
                .where(
                    AiFrameReview.frame_id == frame_id,
                    AiFrameReview.user_id == user_id,
                )
                .order_by(AiFrameReview.created_at.desc())
                .limit(1)
            ).first()
            return _serialize(row) if row is not None else None
