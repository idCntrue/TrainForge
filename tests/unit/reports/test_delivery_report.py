import copy
import json
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from yolo_factory.evaluation.repository import EvaluationRunRepository
from yolo_factory.models.domain import ModelVersionSpec
from yolo_factory.models.repository import ModelVersionRepository
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import AnnotationExport, DatasetRelease, ModelVersionRecord, Task
from yolo_factory.reports import (
    DeliveryReportError,
    build_delivery_report,
    build_report_package,
    render_report_html,
)
from yolo_factory.training.models import TrainingRunSpec
from yolo_factory.training.repository import TrainingRunRepository
from yolo_factory.reports.delivery import _local_iso
from yolo_factory.reports.document import _short_time


def test_report_times_are_explicitly_beijing_independent_of_host_timezone() -> None:
    assert _local_iso(datetime(2026, 12, 28, 8, 47)) == "2026-12-28T16:47:00+08:00"
    other = datetime(2026, 12, 28, 10, 47, tzinfo=timezone(timedelta(hours=2)))
    assert _local_iso(other) == "2026-12-28T16:47:00+08:00"
    assert _short_time("2026-12-28T08:47:00") == "2026-12-28 16:47:00 (UTC+08:00)"
    assert _short_time("2026-12-28T10:47:00+02:00") == "2026-12-28 16:47:00 (UTC+08:00)"


def _write_images(release: Path, split: str, count: int) -> None:
    images = release / split / "images"
    labels = release / split / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (images / f"{split}-{index}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        (labels / f"{split}-{index}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")


def _fixture(tmp_path: Path):
    storage = tmp_path / "storage"
    release = storage / "dataset-releases" / "lights" / "dataset-v1.0.0"
    _write_images(release, "train", 3)
    _write_images(release, "val", 1)
    _write_images(release, "test", 2)
    (release / "data.yaml").write_text(
        yaml.safe_dump({
            "path": ".",
            "names": ["light"],
            "nc": 1,
            "train": "train/images",
            "val": "val/images",
            "test": "test/images",
        }),
        encoding="utf-8",
    )
    (release / "manifest.yaml").write_text(
        yaml.safe_dump({
            "requested_ratios": {"train": 0.6, "val": 0.2, "test": 0.2},
            "actual_ratios": {"train": 0.5, "val": 0.17, "test": 0.33},
            "split_seed": 42,
            "grouping_strategy": "source-group",
        }),
        encoding="utf-8",
    )

    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="lights", task_type="detect", annotation_format="yolo-detect", classes_json='["light"]'))
        session.flush()
        session.add(AnnotationExport(
            id="annotations", task_id="lights", provider_project="lights",
            provider_version="1", zip_path="annotations.zip", sha256="a" * 64,
        ))
        session.add(DatasetRelease(
            id="dataset-lights-1.0.0", task_id="lights", annotation_export_id="annotations",
            version="1.0.0", release_path=release.relative_to(storage).as_posix(), status="published",
        ))
        # A second release record that no model belongs to, for mismatch checks.
        session.add(DatasetRelease(
            id="dataset-lights-2.0.0", task_id="lights", annotation_export_id="annotations",
            version="2.0.0", release_path=release.relative_to(storage).as_posix(), status="published",
        ))

    training = TrainingRunRepository(registry)
    training.create(
        TrainingRunSpec(
            name="baseline", task_type="detect", dataset_release_id="dataset-lights-1.0.0",
            base_model="yolo11n.pt", epochs=3, batch=1, image_size=320, device="cpu",
            selected_classes=("light",),
        ),
        run_id="training-001",
    )
    run_directory = storage / "training-runs" / "training-001"
    training.transition("training-001", "running", run_directory=str(run_directory))
    training.transition("training-001", "evaluating")
    training.transition("training-001", "exporting")
    training.transition("training-001", "verifying")

    (run_directory / "ultralytics").mkdir(parents=True)
    (run_directory / "ultralytics" / "results.csv").write_text(
        "epoch,metrics/mAP50(B),metrics/mAP50-95(B),metrics/precision(B),metrics/recall(B),"
        "train/box_loss,val/box_loss\n"
        "1,0.7,0.4,0.8,0.7,1.2,1.1\n"
        "2,0.9,0.6,0.95,0.9,0.9,0.95\n",
        encoding="utf-8",
    )
    (run_directory / "quality-report.json").write_text(
        json.dumps({"verdict": "ready", "confidence": "high", "best_epoch": 2, "reasons": []}),
        encoding="utf-8",
    )
    (run_directory / "test-metrics.json").write_text(
        json.dumps({
            "overall": {"map50": 0.9, "map50_95": 0.6, "precision": 0.95, "recall": 0.9},
            "per_class": [{"class_id": 0, "class_name": "light", "map50": 0.9, "map50_95": 0.6,
                           "precision": 0.95, "recall": 0.9}],
        }),
        encoding="utf-8",
    )
    best = run_directory / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"best")
    training.transition(
        "training-001", "completed",
        artifacts={"best_pt": str(best)},
        metrics={"map50": 0.9, "precision": 0.95, "recall": 0.9},
    )

    model_repository = ModelVersionRepository(registry)
    model = model_repository.create(
        ModelVersionSpec(
            name="lights", version="1.0.0", task_type="detect", training_run_id="training-001",
            dataset_release_id="dataset-lights-1.0.0", selected_classes=("light",), class_aliases={},
            pt_path=str(best), metrics={"map50": 0.9}, quality_report={"verdict": "ready"},
        ),
        model_id="model-001",
    )
    gate_report = storage / "model-versions" / "model-001" / "gate.json"
    gate_report.parent.mkdir(parents=True)
    gate_report.write_text(
        json.dumps({
            "passed": True,
            "gates": {"training": True, "pt": True, "onnx": True, "consistency": True},
            "environment": {"python": "3.10.11", "torch": "2.11.0"},
            "samples": [{
                "passed": True,
                "pairs": [{"class_id": 0, "box_iou": 0.99, "confidence_delta": 0.001, "passed": True}],
            }],
        }),
        encoding="utf-8",
    )
    with session_scope(registry) as session:
        record = session.get(ModelVersionRecord, model.id)
        assert record is not None
        record.gates_json = json.dumps({
            "training": True, "pt": True, "onnx": True, "consistency": True,
            "independent_test_available": True, "quality_recommended": True,
        })
        record.gate_report_path = str(gate_report)
        config = json.loads(record.config_json)
        config["artifacts"] = {
            "pt": {"path": str(best), "sha256": "b" * 64, "size_bytes": 4, "exists": True},
            "onnx": {"path": str(storage / "model-versions" / "model-001" / "source.onnx"),
                      "sha256": "c" * 64, "size_bytes": 8, "exists": True},
        }
        config["environment"] = {"python": "3.10.11", "torch": "2.11.0"}
        record.config_json = json.dumps(config)

    evaluations = EvaluationRunRepository(registry)
    evaluations.create(
        run_id="evaluation-001", kind="threshold",
        config={"split": "test", "iou": 0.5},
        model_version_id="model-001", dataset_release_id="dataset-lights-1.0.0",
    )
    evaluation_dir = storage / "evaluations" / "evaluation-001"
    output_dir = evaluation_dir / "outputs"
    output_dir.mkdir(parents=True)
    result_path = evaluation_dir / "result.json"
    result_path.write_text(
        json.dumps({
            "evaluation_id": "evaluation-001",
            "kind": "threshold",
            "result": {
                "split": "test",
                "sample_count": 2,
                "class_names": ["light"],
                "best": {"threshold": 0.42, "precision": 0.95, "recall": 0.9, "f1": 0.92,
                         "true_positive": 9, "false_positive": 1, "false_negative": 1},
                "curve": [
                    {"threshold": 0.25, "precision": 0.8, "recall": 1.0, "f1": 0.89},
                    {"threshold": 0.42, "precision": 0.95, "recall": 0.9, "f1": 0.92},
                ],
                "per_class": [{"class_id": 0, "class_name": "light", "support": 10,
                               "best": {"threshold": 0.42, "precision": 0.95, "recall": 0.9, "f1": 0.92}}],
            },
        }),
        encoding="utf-8",
    )
    (output_dir / "threshold-errors.json").write_text(
        json.dumps({
            "schema_version": 1,
            "evaluation_id": "evaluation-001",
            "threshold": 0.42,
            "counts": {"error_images": 1, "false_positive": 1, "false_negative": 1, "wrong_class": 0},
            "images": [{"image_name": "test-0.jpg", "true_positive": 0, "false_positive": 1,
                        "false_negative": 1, "wrong_class": 0}],
            "truncated": False,
        }),
        encoding="utf-8",
    )
    evaluations.update(
        "evaluation-001", "completed",
        progress=100, message="Curve computed",
        run_directory=str(evaluation_dir), output_directory=str(output_dir),
        result_path=str(result_path),
    )
    return storage, registry


def test_report_marks_ready_and_collects_evidence(tmp_path: Path) -> None:
    storage, registry = _fixture(tmp_path)
    report = build_delivery_report(
        registry, storage,
        release_id="dataset-lights-1.0.0", model_id="model-001",
    )

    assert report["verdict"]["status"] == "ready"
    assert all(check["passed"] for check in report["verdict"]["checks"])
    assert report["dataset"]["split_images"] == {"train": 3, "val": 1, "test": 2}
    assert report["training"]["test_metrics"]["overall"]["map50"] == 0.9
    assert report["evaluation"]["best"]["threshold"] == 0.42
    assert report["evaluation"]["errors"]["counts"]["error_images"] == 1

    evidence = {item["label"]: item for item in report["evidence"]}
    assert evidence["独立测试指标"]["included"] is True
    assert len(evidence["独立测试指标"]["sha256"]) == 64
    assert evidence["PyTorch 权重"]["included"] is False
    assert evidence["PyTorch 权重"]["sha256"] == "b" * 64


def test_report_html_is_standalone_and_escaped(tmp_path: Path) -> None:
    storage, registry = _fixture(tmp_path)
    with session_scope(registry) as session:
        session.get(Task, "lights").display_name = "<script>alert(1)</script>"
    report = build_delivery_report(registry, storage, release_id="dataset-lights-1.0.0", model_id="model-001")
    html = render_report_html(report)

    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<svg" in html  # charts are vector, not external images
    assert "train 60% · val 20% · test 20%" in html
    assert "可用于验收（ready）" in html  # quality verdict shown in Chinese, code kept
    assert "{'train'" not in html  # no raw Python dict reprs in the document
    assert report["report_id"] in html
    # The document must be openable from disk with no platform assets.
    assert 'src="http' not in html
    assert "url(http" not in html


def test_reader_page_explains_metrics_without_losing_technical_evidence(tmp_path: Path) -> None:
    storage, registry = _fixture(tmp_path)
    report = build_delivery_report(registry, storage, release_id="dataset-lights-1.0.0", model_id="model-001")
    report["project"]["display_names"] = {"light": "缺板"}
    html = render_report_html(report)
    reader = html[html.index('<section class="sheet reader-sheet">'):html.index('技术附录：交付结论')]
    assert "一页看懂" in reader
    assert "找的是：缺板" in reader
    assert "42.0%" in reader and "置信度不是准确概率" in reader
    assert "90.0%" in reader and "95.0%" in reader and "92.0%" in reader
    assert "阈值评估（test 集）" in reader
    assert "误报 1，漏掉 1" in reader
    assert "交付基线" in reader
    for title in ("数据集", "训练过程", "模型验收", "独立评估", "风险与局限", "证据清单", "术语小词典"):
        assert title in html
    assert "0.9000" in html and "test-0.jpg" in html and "b" * 64 in html


@pytest.mark.parametrize("status, expected", [
    ("trial", "可以先试用"),
    ("insufficient", "现有证据不足"),
])
def test_reader_page_follows_verdict_and_handles_missing_evidence(tmp_path: Path, status: str, expected: str) -> None:
    storage, registry = _fixture(tmp_path)
    report = copy.deepcopy(build_delivery_report(registry, storage, release_id="dataset-lights-1.0.0", model_id="model-001"))
    report["verdict"]["status"] = status
    report["evaluation"] = None
    report["training"]["test_metrics"] = None
    report["training"]["quality_report"] = None
    report["training"]["image_size"] = None
    report["project"]["task_type"] = "segment"
    report["training"]["selected_classes"] = ["light", "<object>"]
    html = render_report_html(report)
    reader = html[html.index('<section class="sheet reader-sheet">'):html.index('技术附录：交付结论')]
    assert expected in reader
    assert "标出目标的具体轮廓" in reader
    assert "light、&lt;object&gt;" in reader
    assert "尚无可用的推荐阈值" in reader
    assert "没有可用的评估数据" in reader
    assert "没有可用的错例统计" in reader
    assert "训练输入尺寸未记录" in reader


def test_reader_page_uses_test_metrics_with_explicit_source_when_threshold_missing(tmp_path: Path) -> None:
    storage, registry = _fixture(tmp_path)
    report = build_delivery_report(registry, storage, release_id="dataset-lights-1.0.0", model_id="model-001")
    report["evaluation"] = None
    html = render_report_html(report)
    reader = html[html.index('<section class="sheet reader-sheet">'):html.index('技术附录：交付结论')]
    assert "独立测试集 · recall：0.9000" in reader
    assert "独立测试集 · precision：0.9500" in reader
    assert "独立测试集 · map50_95：0.6000" in reader
    assert "尚无可用的推荐阈值" in reader


def test_reader_page_with_dataset_only_and_invalid_threshold(tmp_path: Path) -> None:
    storage, registry = _fixture(tmp_path)
    report = build_delivery_report(registry, storage, release_id="dataset-lights-2.0.0")
    html = render_report_html(report)
    reader = html[html.index('<section class="sheet reader-sheet">'):html.index('技术附录：交付结论')]
    assert "数据集列出的对象：light" in reader
    assert "现有证据不足" in reader
    assert "没有可用的评估数据" in reader
    assert "训练输入尺寸未记录" in reader

    report = build_delivery_report(registry, storage, release_id="dataset-lights-1.0.0", model_id="model-001")
    report["evaluation"]["best"]["threshold"] = None
    report["evaluation"]["best"]["precision"] = None
    html = render_report_html(report)
    assert "尚无可用的推荐阈值" in html
    assert "独立测试集 · precision：0.9500" in html
    assert "<link" not in html


def test_package_contains_report_evidence_and_manifest(tmp_path: Path) -> None:
    storage, registry = _fixture(tmp_path)
    report = build_delivery_report(registry, storage, release_id="dataset-lights-1.0.0", model_id="model-001")
    payload = build_report_package(report, storage)

    with zipfile.ZipFile(__import__("io").BytesIO(payload)) as archive:
        names = set(archive.namelist())
        assert "report.html" in names
        assert "证据/test-metrics.json" in names
        assert "证据/gate-report.json" in names
        assert "证据/threshold-errors.json" in names
        assert "数据/metrics.csv" in names
        assert "交付清单.md" in names
        assert not any(name.endswith((".pt", ".onnx")) for name in names)
        manifest = archive.read("交付清单.md").decode("utf-8")
        assert report["report_id"] in manifest
        assert "report.html" in manifest


def test_missing_error_file_is_stated_not_hidden(tmp_path: Path) -> None:
    storage, registry = _fixture(tmp_path)
    (storage / "evaluations" / "evaluation-001" / "outputs" / "threshold-errors.json").unlink()

    report = build_delivery_report(registry, storage, release_id="dataset-lights-1.0.0", model_id="model-001")
    html = render_report_html(report)
    assert report["evaluation"]["best"]["threshold"] == 0.42
    assert "没有保存错例明细文件" in html


def test_gate_overall_matches_detail_rows(tmp_path: Path) -> None:
    storage, registry = _fixture(tmp_path)
    with session_scope(registry) as session:
        record = session.get(ModelVersionRecord, "model-001")
        gates = json.loads(record.gates_json)
        gates["quality_recommended"] = False
        record.gates_json = json.dumps(gates)

    report = build_delivery_report(registry, storage, release_id="dataset-lights-1.0.0", model_id="model-001")
    html = render_report_html(report)
    # The gate report says passed=True, but the registry flags one gate as failed;
    # the overall verdict must not contradict the detail table.
    assert "部分未通过（1 项）" in html
    assert "门禁报告与注册表" in html


def test_model_from_another_release_is_rejected(tmp_path: Path) -> None:
    storage, registry = _fixture(tmp_path)
    with pytest.raises(DeliveryReportError) as excinfo:
        build_delivery_report(registry, storage, release_id="dataset-lights-2.0.0", model_id="model-001")
    assert excinfo.value.status_code == 409


def test_report_uses_published_class_contract_after_task_grows(tmp_path: Path) -> None:
    storage, registry = _fixture(tmp_path)
    before = build_delivery_report(registry, storage, release_id="dataset-lights-1.0.0")
    data = storage / "dataset-releases/lights/dataset-v1.0.0/data.yaml"
    original = data.read_bytes()
    with session_scope(registry) as session:
        session.get(Task, "lights").classes_json = json.dumps({
            "classes": ["light", "new"], "display_names": {"new": "New"}})
    after = build_delivery_report(registry, storage, release_id="dataset-lights-1.0.0")
    assert after["project"]["classes"] == before["project"]["classes"] == ["light"]
    assert after["dataset"]["class_names"] == ["light"]
    assert after["project"]["display_names"] == {}
    assert data.read_bytes() == original


def test_false_alarm_report_explains_actual_processed_frames():
    from yolo_factory.reports.document import _false_alarm_section
    html = _false_alarm_section({"false_alarm": {"evaluation_id": "e1", "inference_run_id": "i1", "totals": {"alarms_per_hour": 10, "alarms_per_1000_frames": 25, "processed_frames": 400}}})
    assert "每千帧误报" in html
    assert "25" in html
    assert "实际处理帧数" in html
