from __future__ import annotations

import base64
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from PIL import Image

from yolo_factory.ai.review import (
    ReviewError,
    build_prompt,
    encode_frame,
    parse_review,
)
from yolo_factory.annotations.domain import AnnotationImage, AnnotationShape


def _image(shapes: tuple[AnnotationShape, ...] = ()) -> AnnotationImage:
    return AnnotationImage(
        frame_id="frame-1",
        task_id="task-1",
        task_type="detect",
        image_path="/tmp/frame.jpg",
        width=1920,
        height=1080,
        status="annotated",
        revision=2,
        classes=("door", "person"),
        shapes=shapes,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )


def _shape(shape_id: str, *, class_name: str = "door", status: str = "confirmed") -> AnnotationShape:
    return AnnotationShape(
        id=shape_id,
        class_id=0,
        class_name=class_name,
        shape_type="box",
        coordinates=(0.1, 0.2, 0.4, 0.6),
        source="manual",
        status=status,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )


def test_prompt_lists_classes_and_maps_short_refs_to_real_shapes() -> None:
    prompt, refs = build_prompt(_image((_shape("shape-a"), _shape("shape-b", status="draft"))))
    assert "door" in prompt and "person" in prompt
    assert "S1 类别=door" in prompt
    assert "S2 类别=door" in prompt and "[草稿]" in prompt
    assert refs == {"S1": "shape-a", "S2": "shape-b"}
    assert "shape-a" not in prompt  # long ids never reach the model


def test_prompt_says_when_there_are_no_shapes() -> None:
    prompt, refs = build_prompt(_image())
    assert refs == {}
    assert "没有任何标注框" in prompt


def test_parse_review_maps_refs_and_forces_suspect_when_findings_exist() -> None:
    answer = json.dumps(
        {
            "verdict": "ok",
            "summary": "看起来可以",
            "findings": [
                {"kind": "wrong_class", "ref": "s1", "expected_class": "person", "message": "这是人不是门", "confidence": 0.82},
            ],
        }
    )
    parsed = parse_review(answer, {"S1": "shape-a"}, ["door", "person"])
    assert parsed["verdict"] == "suspect"
    assert parsed["findings"][0]["shape_id"] == "shape-a"
    assert parsed["findings"][0]["expected_class"] == "person"
    assert parsed["findings"][0]["confidence"] == 0.82


def test_parse_review_drops_invented_refs_but_keeps_the_message() -> None:
    answer = json.dumps(
        {
            "verdict": "suspect",
            "summary": "有漏标",
            "findings": [
                {"kind": "duplicate", "ref": "S9", "message": "疑似重复框", "confidence": 0.5},
                {"kind": "missing", "ref": "S2", "message": "右下角还有一个门", "confidence": 0.7},
            ],
        }
    )
    parsed = parse_review(answer, {"S1": "shape-a"}, ["door"])
    assert parsed["dropped"] == 1
    assert parsed["findings"][0]["shape_id"] is None
    assert parsed["findings"][1]["kind"] == "missing"
    assert parsed["findings"][1]["message"] == "右下角还有一个门"


def test_parse_review_rejects_unknown_verdict_and_broken_json() -> None:
    with pytest.raises(ReviewError) as verdict_error:
        parse_review(json.dumps({"verdict": "bad", "findings": []}), {}, [])
    assert verdict_error.value.code == "invalid_output"

    with pytest.raises(ReviewError) as json_error:
        parse_review("抱歉，我无法判断", {}, [])
    assert json_error.value.code == "invalid_output"


def test_parse_review_accepts_fenced_json_and_caps_findings() -> None:
    findings = [
        {"kind": "loose_box", "ref": "S1", "message": f"框 {index} 偏松"} for index in range(12)
    ]
    answer = "```json\n" + json.dumps({"verdict": "suspect", "summary": "多个框偏松", "findings": findings}) + "\n```"
    parsed = parse_review(answer, {"S1": "shape-a"}, ["door"])
    assert len(parsed["findings"]) == 8
    assert parsed["dropped"] == 4


def _polygon_shape(points: tuple[float, ...]) -> AnnotationShape:
    return AnnotationShape(
        id="shape-poly",
        class_id=0,
        class_name="missing-floor-slab",
        shape_type="polygon",
        coordinates=points,
        source="manual",
        status="confirmed",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )


def test_prompt_allows_reporting_loose_boxes_instead_of_forbidding_them() -> None:
    prompt, _ = build_prompt(_image((_shape("shape-a"),)))
    assert "不要因为框没有精确贴边就判定为问题" not in prompt
    assert "loose_box" in prompt
    assert "说清往哪个方向偏" in prompt
    assert "看到明确问题就要报" in prompt


def test_polygon_prompt_points_at_the_drawn_outline_not_only_a_bbox() -> None:
    prompt, refs = build_prompt(_image((_polygon_shape((0.1, 0.2, 0.4, 0.2, 0.3, 0.6)),)))
    assert refs == {"S1": "shape-poly"}
    assert "S1 类别=missing-floor-slab 类型=polygon" in prompt
    assert "外接框=(0.100,0.200,0.400,0.600)" in prompt
    assert "实际形状见图片上的 S1 轮廓（3 个顶点）" in prompt


def test_encode_frame_downscales_and_returns_jpeg(tmp_path: Path) -> None:
    source = tmp_path / "big.png"
    Image.new("RGB", (2400, 1200), "white").save(source)
    encoded, media_type = encode_frame(str(source), max_edge=1024)
    assert media_type == "image/jpeg"
    assert encoded and encoded.isascii()


def test_encode_frame_draws_the_annotation_onto_the_picture(tmp_path: Path) -> None:
    source = tmp_path / "frame.png"
    Image.new("RGB", (400, 300), "white").save(source)
    # stored box is (cx, cy, w, h) -> bbox (0.2, 0.3, 0.4, 0.5) -> x 80..160, y 90..150
    shape = AnnotationShape(
        id="shape-a",
        class_id=0,
        class_name="door",
        shape_type="box",
        coordinates=(0.3, 0.4, 0.2, 0.2),
        source="manual",
        status="confirmed",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    plain, _ = encode_frame(str(source))
    drawn, _ = encode_frame(str(source), shapes=(shape,))

    def coloured_pixels(encoded: str) -> int:
        image = Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")
        return sum(1 for pixel in image.getdata() if min(pixel) < 150)

    assert coloured_pixels(plain) < 50  # a white frame stays white
    assert coloured_pixels(drawn) > 200  # the outline and its S1 label are visible


def test_encode_frame_reports_missing_files(tmp_path: Path) -> None:
    with pytest.raises(ReviewError) as error:
        encode_frame(str(tmp_path / "missing.jpg"))
    assert error.value.code == "image_missing"
