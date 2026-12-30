"""Assemble a client-facing delivery report from existing registry records.

The report is evidence, not marketing.  Every number shown comes from an
artifact the platform itself produced — the training run metrics, the frozen
``test-metrics.json``, the threshold-evaluation result, the model gate report —
and every packaged file is listed with its size and sha256 so the client can
check that what they received matches what was measured.

Weights are deliberately *not* packaged here: they are delivered through the
model export endpoint.  Their sha256 still appears in the evidence list so the
two deliveries can be cross-checked.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import yaml

from yolo_factory import APP_VERSION
from yolo_factory.common.task_metadata import decode_task_classes
from yolo_factory.datasets.quality import analyze_dataset_quality
from yolo_factory.evaluation.repository import EvaluationRunRepository
from yolo_factory.models.repository import ModelVersionRepository
from yolo_factory.registry.database import session_scope
from yolo_factory.registry.models import DatasetRelease, Task
from yolo_factory.training.repository import TrainingRunRepository
from yolo_factory.training.telemetry import parse_epoch_history


class DeliveryReportError(Exception):
    """A report cannot be built; ``status_code`` maps straight onto HTTP."""

    def __init__(self, message: str, status_code: int = 409) -> None:
        super().__init__(message)
        self.status_code = status_code


# Training-time quality verdicts (mirrors training/quality_report.py).
_QUALITY_VERDICT_LABELS = {
    "ready": "可用于验收",
    "trial": "可试用",
    "needs_improvement": "需要改进",
    "insufficient_evidence": "证据不足",
}


# Files that are small enough to ship and useful to an accepting client.
# Weights (pt/onnx) are intentionally absent — see the module docstring.
_PACKAGED_FILES: tuple[tuple[str, str, str], ...] = (
    ("训练质量结论", "quality-report.json", "证据/quality-report.json"),
    ("独立测试指标", "test-metrics.json", "证据/test-metrics.json"),
    ("训练时数据集质量快照", "dataset-quality.json", "证据/dataset-quality.json"),
    ("逐轮训练记录", "ultralytics/results.csv", "证据/results.csv"),
    ("训练参数", "ultralytics/args.yaml", "证据/args.yaml"),
    ("训练曲线图", "ultralytics/results.png", "图像/results.png"),
    ("混淆矩阵", "ultralytics/confusion_matrix.png", "图像/confusion_matrix.png"),
    ("归一化混淆矩阵", "ultralytics/confusion_matrix_normalized.png", "图像/confusion_matrix_normalized.png"),
)

_IMAGE_LIMIT_BYTES = 3_500_000
_BEIJING_TZ = timezone(timedelta(hours=8))

_SPLIT_COLORS = {"train": "#245c4f", "val": "#8a6a2f", "test": "#9c3b2e"}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _local_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    moment = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return moment.astimezone(_BEIJING_TZ).isoformat(timespec="seconds")


def _inside(root: Path, candidate: Path) -> Path | None:
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root.resolve())
    except (OSError, ValueError):
        return None
    return resolved


def _display_path(root: Path, path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return f"<外部文件>/{path.name}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_yaml(path: Path) -> dict | None:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError):
        return None
    return payload if isinstance(payload, dict) else None


def _round(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _image_data_uri(path: Path) -> str | None:
    suffix = path.suffix.lower()
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(suffix)
    if mime is None or not path.is_file() or path.stat().st_size > _IMAGE_LIMIT_BYTES:
        return None
    import base64

    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def _downsample(points: list, limit: int = 120) -> list:
    if len(points) <= limit:
        return points
    stride = len(points) / limit
    sampled = [points[int(index * stride)] for index in range(limit)]
    if sampled[-1] is not points[-1]:
        sampled.append(points[-1])
    return sampled


def _dataset_section(
    *,
    root: Path,
    release: dict,
    class_names: list[str],
    run,
) -> dict:
    release_dir = _inside(root, root / release["release_path"])
    if release_dir is None:
        raise DeliveryReportError("数据集发布目录不在存储根目录内", 409)

    manifest = _read_yaml(release_dir / "manifest.yaml") or {}
    data_yaml = _read_yaml(release_dir / "data.yaml") or {}

    quality = None
    quality_source = None
    if run is not None and run.run_directory:
        snapshot_dir = _inside(root, Path(run.run_directory))
        snapshot = _read_json(snapshot_dir / "dataset-quality.json") if snapshot_dir else None
        if snapshot is not None:
            quality = snapshot
            quality_source = "training_snapshot"
    if quality is None:
        try:
            quality = analyze_dataset_quality(release_dir, class_names=class_names).model_dump()
            quality_source = "release_scan"
        except OSError:
            quality = None

    split_images = dict((quality or {}).get("split_images") or {})
    split_instances = dict((quality or {}).get("split_instances") or {})
    class_instances = dict((quality or {}).get("class_instances") or {})
    for name in class_names:
        class_instances.setdefault(name, {split: 0 for split in ("train", "val", "test")})

    return {
        "id": release["id"],
        "version": release["version"],
        "display_name": release["display_name"] or release["id"],
        "created_at": _local_iso(release["created_at"]),
        "release_path": release["release_path"],
        "annotation_export_id": release["annotation_export_id"],
        "sample_count": sum(int(count or 0) for count in split_images.values()),
        "split_images": split_images,
        "split_instances": split_instances,
        "class_instances": class_instances,
        "class_names": class_names,
        "quality": quality,
        "quality_source": quality_source,
        "manifest": {
            "requested_ratios": manifest.get("requested_ratios"),
            "actual_ratios": manifest.get("actual_ratios"),
            "split_seed": manifest.get("split_seed"),
            "grouping_strategy": manifest.get("grouping_strategy"),
        },
        "data_yaml": {"nc": data_yaml.get("nc"), "names": data_yaml.get("names")},
    }


def _training_section(*, run, root: Path) -> dict | None:
    if run is None:
        return None
    run_dir = _inside(root, Path(run.run_directory)) if run.run_directory else None
    history: list[dict] = []
    if run_dir is not None:
        history = parse_epoch_history(run_dir / "ultralytics" / "results.csv")

    test_metrics = _read_json(run_dir / "test-metrics.json") if run_dir else None
    quality_report = _read_json(run_dir / "quality-report.json") if run_dir else None
    best_epoch = None
    if quality_report:
        best_epoch = quality_report.get("best_epoch")

    chart_points = _downsample([
        {
            "epoch": row.get("epoch"),
            "map50_95_box": row.get("map50_95_box"),
            "map50_95_mask": row.get("map50_95_mask"),
            "precision_box": row.get("precision_box"),
            "recall_box": row.get("recall_box"),
            "train_box_loss": row.get("train_box_loss"),
            "val_box_loss": row.get("val_box_loss"),
        }
        for row in history
    ])

    packaged: list[dict] = []
    images: dict[str, str | None] = {}
    if run_dir is not None:
        for label, relative, target in _PACKAGED_FILES:
            candidate = run_dir / relative
            if not candidate.is_file():
                continue
            packaged.append({
                "label": label,
                "source": candidate,
                "target": target,
                "size_bytes": candidate.stat().st_size,
                "sha256": _sha256(candidate),
            })
            if target.startswith("图像/"):
                images[relative] = _image_data_uri(candidate)

    duration_seconds = None
    if run.finished_at and run.created_at:
        finished = run.finished_at if run.finished_at.tzinfo else run.finished_at.replace(tzinfo=timezone.utc)
        created = run.created_at if run.created_at.tzinfo else run.created_at.replace(tzinfo=timezone.utc)
        duration_seconds = max(int((finished - created).total_seconds()), 0)

    return {
        "run_id": run.id,
        "name": run.spec.name,
        "status": run.status,
        "task_type": run.spec.task_type,
        "base_model": run.spec.base_model,
        "epochs": run.spec.epochs,
        "batch": run.spec.batch,
        "image_size": run.spec.image_size,
        "device": run.spec.device,
        "optimizer": run.spec.optimizer,
        "patience": run.spec.patience,
        "preset_id": run.spec.preset_id,
        "seed": run.spec.seed,
        "deterministic": run.spec.deterministic,
        "augment_profile": run.spec.augment_profile,
        "augmentation": run.spec.augmentation,
        "selected_classes": list(run.spec.selected_classes),
        "created_at": _local_iso(run.created_at),
        "finished_at": _local_iso(run.finished_at),
        "duration_seconds": duration_seconds,
        "epoch": run.epoch,
        "best_epoch": best_epoch,
        "validation_metrics": dict(run.metrics or {}),
        "test_metrics": test_metrics,
        "quality_report": quality_report,
        "history": chart_points,
        "history_points": len(history),
        "packaged": packaged,
        "images": images,
    }


def _gate_section(*, root: Path, model) -> dict | None:
    if model is None:
        return None
    report_path = Path(model.gate_report_path) if model.gate_report_path else None
    report = None
    if report_path is not None:
        resolved = report_path if report_path.is_absolute() else root / report_path
        resolved = _inside(root, resolved)
        if resolved is not None:
            report = _read_json(resolved)

    consistency = None
    if report and isinstance(report.get("samples"), list):
        box_ious: list[float] = []
        mask_ious: list[float] = []
        deltas: list[float] = []
        pair_count = 0
        for sample in report["samples"]:
            for pair in sample.get("pairs") or []:
                pair_count += 1
                if pair.get("box_iou") is not None:
                    box_ious.append(float(pair["box_iou"]))
                if pair.get("mask_iou") is not None:
                    mask_ious.append(float(pair["mask_iou"]))
                if pair.get("confidence_delta") is not None:
                    deltas.append(abs(float(pair["confidence_delta"])))
        consistency = {
            "samples": len(report["samples"]),
            "pairs": pair_count,
            "box_iou_min": _round(min(box_ious)) if box_ious else None,
            "box_iou_mean": _round(sum(box_ious) / len(box_ious)) if box_ious else None,
            "mask_iou_min": _round(min(mask_ious)) if mask_ious else None,
            "mask_iou_mean": _round(sum(mask_ious) / len(mask_ious)) if mask_ious else None,
            "confidence_delta_max": _round(max(deltas)) if deltas else None,
        }

    return {
        "model_id": model.id,
        "name": model.spec.name,
        "version": model.spec.version,
        "status": model.status,
        "gates": dict(model.gates or {}),
        "environment": dict(model.environment or {}),
        "artifacts": dict(model.artifacts or {}),
        "report_available": report is not None,
        "report_passed": bool(report.get("passed")) if report else None,
        "report_gates": dict(report.get("gates") or {}) if report else None,
        "report_environment": dict(report.get("environment") or {}) if report else None,
        "consistency": consistency,
        "report_path": model.gate_report_path,
        "published_at": _local_iso(model.published_at),
    }


def _evaluation_section(*, root: Path, run: dict | None) -> dict | None:
    if run is None:
        return None
    result_path = Path(run["result_path"]) if run.get("result_path") else None
    payload = None
    if result_path is not None and result_path.is_file():
        raw = _read_json(result_path)
        payload = (raw or {}).get("result", raw)
    result = payload if isinstance(payload, dict) else None

    errors = None
    errors_path = None
    if run.get("output_directory"):
        candidate = _inside(root, Path(run["output_directory"]) / "threshold-errors.json")
        if candidate is not None and candidate.is_file():
            errors_path = candidate
            errors = _read_json(candidate)

    curve = list((result or {}).get("curve") or [])
    per_class = list((result or {}).get("per_class") or [])
    return {
        "evaluation_id": run["id"],
        "kind": run["kind"],
        "status": run["status"],
        "split": (result or {}).get("split") or (run.get("config") or {}).get("split"),
        "sample_count": (result or {}).get("sample_count"),
        "class_names": list((result or {}).get("class_names") or []),
        "best": (result or {}).get("best"),
        "per_class": per_class,
        "curve": _downsample(curve, 200),
        "method": (result or {}).get("method"),
        "created_at": _local_iso(run.get("created_at")),
        "finished_at": _local_iso(run.get("finished_at")),
        "errors": {
            "counts": (errors or {}).get("counts"),
            "threshold": (errors or {}).get("threshold"),
            "images": (errors or {}).get("images") or [],
            "truncated": bool((errors or {}).get("truncated")),
            "available": errors is not None,
        },
        "result": result,
        "result_path": result_path,
        "errors_path": errors_path,
    }


def _verdict(*, dataset: dict, training: dict | None, gates: dict | None, evaluation: dict | None) -> dict:
    checks: list[dict] = []

    test_images = int((dataset.get("split_images") or {}).get("test") or 0)
    checks.append({
        "key": "test_split",
        "label": "数据集包含独立测试集",
        "passed": test_images > 0,
        "note": f"测试集 {test_images} 张" if test_images else "没有测试集，测试指标无从产生",
        "action": "补充测试集并发布新的数据集版本",
    })

    training_ok = bool(training) and training.get("status") == "completed"
    checks.append({
        "key": "training_completed",
        "label": "训练正常完成",
        "passed": training_ok,
        "note": training.get("status") if training else "没有可用的训练记录",
        "action": "重新训练，确保运行状态为 completed",
    })

    test_overall = ((training or {}).get("test_metrics") or {}).get("overall") or {}
    test_ok = bool(test_overall)
    checks.append({
        "key": "test_metrics",
        "label": "已生成独立测试集指标",
        "passed": test_ok,
        "note": "test-metrics.json 存在" if test_ok else "缺少 test-metrics.json",
        "action": "确认数据集包含 test 划分后重新训练",
    })

    if gates is not None:
        gate_flags = gates.get("gates") or {}
        required = ["training", "pt", "onnx", "consistency"]
        if (training or {}).get("task_type") == "segment" and "mask_consistency" in gate_flags:
            required.append("mask_consistency")
        failed = [key for key in required if not gate_flags.get(key)]
        checks.append({
            "key": "model_gates",
            "label": "模型交付门禁全部通过",
            "passed": not failed,
            "note": "PT/ONNX/一致性全部通过" if not failed else f"未通过：{', '.join(failed)}",
            "action": "在模型中心重新执行门禁，处理未通过项",
        })

    # The verdict comes from the training-time quality report; the dataset
    # scan only describes the data and has no verdict of its own.
    quality_report = (training or {}).get("quality_report") or {}
    quality_verdict = quality_report.get("verdict")
    checks.append({
        "key": "quality_verdict",
        "label": "训练质量结论为「可用于验收」",
        "passed": quality_verdict == "ready",
        "note": (
            f"质量结论：{_QUALITY_VERDICT_LABELS.get(quality_verdict, quality_verdict)}（{quality_verdict}）"
            if quality_verdict else "缺少训练质量结论"
        ),
        "action": "按质量结论的建议补充样本后重新训练",
    })

    eval_split = (evaluation or {}).get("split")
    checks.append({
        "key": "evaluation_on_test",
        "label": "阈值评估在测试集上完成",
        "passed": bool(evaluation) and eval_split == "test",
        "note": (
            f"评估集：{eval_split}" if evaluation else "尚未运行阈值评估"
        ),
        "action": "在模型评估页对测试集运行一次阈值推荐",
    })

    if all(check["passed"] for check in checks):
        status = "ready"
        headline = "全部验收条件通过，可作为交付基线。"
    elif training_ok and test_ok:
        status = "trial"
        headline = "可交付试用，但尚未满足全部验收条件，请按下表逐项确认。"
    else:
        status = "insufficient"
        headline = "证据不足，当前不应作为交付验收版本。"

    return {"status": status, "headline": headline, "checks": checks}


def _warnings(*, dataset: dict, training: dict | None, gates: dict | None, evaluation: dict | None) -> list[str]:
    warnings: list[str] = []
    quality = dataset.get("quality") or {}
    split_images = dataset.get("split_images") or {}

    if not split_images.get("test"):
        warnings.append("数据集没有测试集：本报告无法给出独立测试指标。")
    if quality.get("imbalance_ratio") and float(quality["imbalance_ratio"]) >= 10:
        warnings.append(f"类别不平衡：最多与最少类别的实例数之比为 {quality['imbalance_ratio']:.1f}。")
    zero_test = [
        name for name, counts in (dataset.get("class_instances") or {}).items()
        if int((counts or {}).get("test") or 0) == 0
    ]
    if zero_test and split_images.get("test"):
        warnings.append(f"以下类别在测试集中没有实例，测试指标不覆盖它们：{'、'.join(zero_test)}。")
    if quality.get("blockers"):
        warnings.append("数据集扫描发现阻断项：" + "、".join(str(item) for item in quality["blockers"]) + "。")

    if training is not None:
        if training.get("seed") is None:
            warnings.append("该训练记录没有保存随机种子，无法逐位复现同一结果。")
        if training.get("status") != "completed":
            warnings.append(f"训练运行状态为 {training.get('status')}，不是 completed。")
        stopped_early = (training.get("quality_report") or {}).get("stopped_early")
        if stopped_early:
            warnings.append("训练提前停止（未跑满设定轮数），最佳轮次见训练章节。")

    if gates is not None and gates.get("report_available") is False:
        warnings.append("尚未生成 ONNX 一致性校验报告，模型门禁结论不完整。")

    if evaluation is None:
        warnings.append("尚未运行阈值评估：报告不包含推荐置信度与逐类精确率/召回率。")
    elif evaluation.get("split") != "test":
        warnings.append(
            f"阈值评估使用的是 {evaluation.get('split') or '未知'} 集而不是测试集，"
            "该组精确率/召回率可能偏乐观。"
        )

    if (training or {}).get("test_metrics") and (training or {}).get("test_metrics", {}).get("per_class"):
        weak = [
            item for item in training["test_metrics"]["per_class"]
            if item.get("map50") is not None and float(item["map50"]) < 0.5
        ]
        if weak:
            names = "、".join(f"{item.get('class_name')}(mAP50 {float(item['map50']):.3f})" for item in weak)
            warnings.append(f"测试集 mAP50 低于 0.5 的类别：{names}。")
    return warnings


def build_delivery_report(
    registry,
    storage_root: Path,
    *,
    release_id: str,
    training_run_id: str | None = None,
    model_id: str | None = None,
    evaluation_id: str | None = None,
) -> dict:
    root = Path(storage_root).resolve()
    training_repository = TrainingRunRepository(registry)
    model_repository = ModelVersionRepository(registry)
    evaluation_repository = EvaluationRunRepository(registry)

    with session_scope(registry) as session:
        release = session.get(DatasetRelease, release_id)
        if release is None:
            raise DeliveryReportError("数据集版本不存在", 404)
        task = session.get(Task, release.task_id)
        if task is None:
            raise DeliveryReportError("数据集对应的业务任务已不存在", 409)
        release_payload = {
            "id": release.id,
            "task_id": release.task_id,
            "version": release.version,
            "display_name": release.display_name,
            "release_path": release.release_path,
            "annotation_export_id": release.annotation_export_id,
            "created_at": release.created_at,
        }
        task_payload = {
            "id": task.id,
            "display_name": task.display_name,
            "task_type": task.task_type,
            "classes_json": task.classes_json,
        }
    class_names, display_names = decode_task_classes(task_payload["classes_json"])
    # A published release owns its class contract; the task may have grown since.
    release_dir = _inside(root, root / release_payload["release_path"])
    data = _read_yaml(release_dir / "data.yaml") if release_dir else None
    names = (data or {}).get("names")
    if isinstance(names, list):
        class_names = [str(name) for name in names]
    elif isinstance(names, dict):
        try:
            class_names = [str(names[key]) for key in sorted(names, key=int)]
        except (TypeError, ValueError):
            pass
    display_names = {name: display_names[name] for name in class_names if name in display_names}

    model = None
    if model_id:
        try:
            model = model_repository.get_required(model_id)
        except KeyError as exc:
            raise DeliveryReportError("模型版本不存在", 404) from exc
        if model.spec.dataset_release_id != release_id:
            raise DeliveryReportError("所选模型不是用这个数据集版本训练的", 409)
        if training_run_id and training_run_id != model.spec.training_run_id:
            raise DeliveryReportError("所选训练运行与模型记录不一致", 409)
        training_run_id = model.spec.training_run_id

    run = None
    if training_run_id:
        try:
            run = training_repository.get_required(training_run_id)
        except KeyError as exc:
            raise DeliveryReportError("训练运行不存在", 404) from exc
        if run.spec.dataset_release_id != release_id:
            raise DeliveryReportError("所选训练运行使用的不是这个数据集版本", 409)
    else:
        completed = [
            candidate for candidate in training_repository.list(status="completed")
            if candidate.spec.dataset_release_id == release_id
        ]
        run = completed[0] if completed else None

    if model is not None and run is not None and model.spec.training_run_id != run.id:
        # Derived from the model; only reachable if records disagree.
        raise DeliveryReportError("模型与训练运行记录不一致", 409)

    evaluation_run = None
    if evaluation_id:
        matches = [item for item in evaluation_repository.list(kind="threshold", limit=500) if item["id"] == evaluation_id]
        if not matches:
            raise DeliveryReportError("评估记录不存在", 404)
        evaluation_run = matches[0]
        if evaluation_run["status"] != "completed":
            raise DeliveryReportError("该评估尚未完成，无法进入报告", 409)
        if model is not None and evaluation_run.get("model_version_id") != model.id:
            raise DeliveryReportError("所选评估不属于该模型", 409)
    elif model is not None:
        candidates = evaluation_repository.list(
            kind="threshold", status="completed", model_version_id=model.id, limit=20
        )
        # Prefer an evaluation on the held-out test split: it is the evidence the
        # acceptance checklist asks for, and a val-split curve would be reported
        # as a warning instead of a conclusion.
        evaluation_run = next(
            (item for item in candidates if (item.get("config") or {}).get("split") == "test"),
            candidates[0] if candidates else None,
        )

    false_alarm = None
    if model is not None:
        from yolo_factory.inference.repository import InferenceRunRepository
        inference_runs = InferenceRunRepository(registry)
        for candidate in evaluation_repository.list(kind="false_alarm", status="completed", limit=500):
            try:
                source = inference_runs.get_required(candidate.get("inference_run_id") or "")
            except KeyError:
                continue
            if source.get("model_version_id") != model.id:
                continue
            result_path = _inside(root, Path(candidate["result_path"])) if candidate.get("result_path") else None
            raw = _read_json(result_path) if result_path and result_path.is_file() else None
            payload = (raw or {}).get("result", raw)
            if isinstance(payload, dict):
                false_alarm = {"evaluation_id": candidate["id"], "inference_run_id": candidate["inference_run_id"], "totals": payload.get("totals") or {}, "video": payload.get("video") or {}}
                break

    dataset = _dataset_section(
        root=root,
        release=release_payload,
        class_names=class_names,
        run=run,
    )
    training = _training_section(run=run, root=root)
    gates = _gate_section(root=root, model=model)
    evaluation = _evaluation_section(root=root, run=evaluation_run)
    verdict = _verdict(dataset=dataset, training=training, gates=gates, evaluation=evaluation)
    warnings = _warnings(dataset=dataset, training=training, gates=gates, evaluation=evaluation)

    evidence: list[dict] = []
    for item in (training or {}).get("packaged", []):
        evidence.append({
            "label": item["label"],
            "path": _display_path(root, item["source"]),
            "size_bytes": item["size_bytes"],
            "sha256": item["sha256"],
            "included": True,
        })
    for label, relpath in (
        ("模型门禁报告", gates.get("report_path") if gates else None),
        ("阈值评估结果", evaluation.get("result_path") if evaluation else None),
        ("阈值评估错例明细", evaluation.get("errors_path") if evaluation else None),
    ):
        if not relpath:
            continue
        candidate = _inside(root, Path(relpath) if Path(relpath).is_absolute() else root / relpath)
        if candidate is None or not candidate.is_file():
            continue
        evidence.append({
            "label": label,
            "path": _display_path(root, candidate),
            "size_bytes": candidate.stat().st_size,
            "sha256": _sha256(candidate),
            "included": True,
        })
    for key, label in (("pt", "PyTorch 权重"), ("onnx", "ONNX 模型")):
        artifact = (gates or {}).get("artifacts", {}).get(key) or {}
        if artifact.get("sha256"):
            evidence.append({
                "label": label,
                "path": _display_path(root, Path(artifact.get("path", ""))) if artifact.get("path") else "",
                "size_bytes": artifact.get("size_bytes"),
                "sha256": artifact.get("sha256"),
                "included": False,
                "note": "随模型导出包单独交付",
            })

    generated = _now()
    selection_key = "|".join([release_id, training_run_id or "", model_id or "", evaluation_id or ""])
    serial = hashlib.sha1(selection_key.encode("utf-8")).hexdigest()[:6]
    report_id = f"DR-{generated.astimezone(_BEIJING_TZ).strftime('%Y%m%d')}-{serial}"

    task_label = task_payload["display_name"] or task_payload["id"]
    model_label = f"{model.spec.name} v{model.spec.version}" if model else "（未关联模型）"
    filename_base = f"交付报告-{task_payload['id']}-v{release_payload['version']}-{report_id}"

    return {
        "schema_version": 1,
        "report_id": report_id,
        "generated_at": generated.astimezone(_BEIJING_TZ).isoformat(timespec="seconds"),
        "generator": {"name": "TrainForge", "version": APP_VERSION},
        "project": {
            "task_id": task_payload["id"],
            "task_name": task_label,
            "task_type": task_payload["task_type"],
            "classes": class_names,
            "display_names": display_names,
        },
        "selection": {
            "release_id": release_id,
            "training_run_id": training_run_id,
            "model_id": model_id,
            "evaluation_id": evaluation_run["id"] if evaluation_run else None,
        },
        "dataset": dataset,
        "training": training,
        "model": gates,
        "evaluation": evaluation,
        "false_alarm": false_alarm,
        "verdict": verdict,
        "warnings": warnings,
        "evidence": evidence,
        "filename": f"{filename_base}.zip",
        "title": f"{task_label} · 模型交付报告",
        "subtitle": f"{model_label} / 数据集 v{release_payload['version']}",
    }


def _csv_text(rows: list[list[str]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    for row in rows:
        writer.writerow(row)
    # Excel opens UTF-8 CSVs correctly only with a BOM.
    return ("﻿" + buffer.getvalue()).encode("utf-8")


def _metrics_csv(report: dict) -> bytes:
    rows: list[list[str]] = [["来源", "指标", "数值"]]
    training = report.get("training") or {}
    for key, value in (training.get("validation_metrics") or {}).items():
        rows.append(["训练集验证", key, "" if value is None else f"{value:.6f}"])
    overall = ((training.get("test_metrics") or {}).get("overall") or {})
    for key, value in overall.items():
        rows.append(["独立测试集", key, "" if value is None else f"{float(value):.6f}"])
    best = (report.get("evaluation") or {}).get("best") or {}
    for key in ("threshold", "precision", "recall", "f1", "true_positive", "false_positive", "false_negative"):
        if key in best and best[key] is not None:
            rows.append(["阈值评估", key, f"{float(best[key]):.6f}" if isinstance(best[key], (int, float)) else str(best[key])])
    return _csv_text(rows)


def _per_class_csv(report: dict) -> bytes:
    rows: list[list[str]] = [["类别", "来源", "支持实例数", "mAP50", "mAP50-95", "precision", "recall", "推荐阈值"]]
    training = report.get("training") or {}
    for item in ((training.get("test_metrics") or {}).get("per_class") or []):
        rows.append([
            str(item.get("class_name")), "独立测试集", "",
            "" if item.get("map50") is None else f"{float(item['map50']):.6f}",
            "" if item.get("map50_95") is None else f"{float(item['map50_95']):.6f}",
            "" if item.get("precision") is None else f"{float(item['precision']):.6f}",
            "" if item.get("recall") is None else f"{float(item['recall']):.6f}",
            "",
        ])
    for item in ((report.get("evaluation") or {}).get("per_class") or []):
        best = item.get("best") or {}
        rows.append([
            str(item.get("class_name")), f"阈值评估({(report.get('evaluation') or {}).get('split') or '?'})",
            str(item.get("support") if item.get("support") is not None else ""),
            "",
            "",
            "" if best.get("precision") is None else f"{float(best['precision']):.4f}",
            "" if best.get("recall") is None else f"{float(best['recall']):.4f}",
            "" if best.get("threshold") is None else f"{float(best['threshold']):.4f}",
        ])
    return _csv_text(rows)


def _curve_csv(report: dict) -> bytes:
    rows: list[list[str]] = [["threshold", "precision", "recall", "f1", "true_positive", "false_positive", "false_negative"]]
    for item in ((report.get("evaluation") or {}).get("curve") or []):
        rows.append([
            str(item.get("threshold")),
            "" if item.get("precision") is None else f"{float(item['precision']):.6f}",
            "" if item.get("recall") is None else f"{float(item['recall']):.6f}",
            "" if item.get("f1") is None else f"{float(item['f1']):.6f}",
            str(item.get("true_positive", "")),
            str(item.get("false_positive", "")),
            str(item.get("false_negative", "")),
        ])
    return _csv_text(rows)


def _manifest_text(report: dict, packaged: list[tuple[str, bytes]]) -> str:
    lines = [
        f"# {report['title']}",
        "",
        f"- 报告编号：{report['report_id']}",
        f"- 生成时间：{report['generated_at']}",
        f"- 生成工具：TrainForge {report['generator']['version']}",
        f"- 业务任务：{report['project']['task_name']}（{report['project']['task_id']}）",
        f"- 数据集版本：v{report['dataset']['version']}（{report['dataset']['id']}）",
    ]
    if report.get("model"):
        lines.append(f"- 模型版本：{report['model']['name']} v{report['model']['version']}（{report['model']['model_id']}）")
    if report.get("training"):
        lines.append(f"- 训练运行：{report['training']['name']}（{report['training']['run_id']}）")
    if report.get("evaluation"):
        lines.append(f"- 评估记录：{report['evaluation']['evaluation_id']}（{report['evaluation']['split']} 集）")
    lines += ["", "## 包内文件", "", "| 文件 | 字节数 | sha256 |", "| --- | ---: | --- |"]
    for name, payload in packaged:
        lines.append(f"| {name} | {len(payload)} | {hashlib.sha256(payload).hexdigest()} |")
    lines += [
        "",
        "## 未包含在包内的文件",
        "",
        "模型权重（.pt / .onnx）通过平台「模型中心 → 导出」单独交付；"
        "其 sha256 见报告附录，可与本包交叉核对。",
        "",
        "## 验收依据",
        "",
        f"结论：{report['verdict']['headline']}",
    ]
    for check in report["verdict"]["checks"]:
        lines.append(f"- [{'x' if check['passed'] else ' '}] {check['label']}：{check['note']}")
    lines.append("")
    return "\n".join(lines)


def build_report_package(report: dict, storage_root: Path) -> bytes:
    """Render the standalone HTML and zip it together with the evidence files."""
    from yolo_factory.reports.document import render_report_html

    root = Path(storage_root).resolve()
    buffer = io.BytesIO()
    packaged: list[tuple[str, bytes]] = []

    html = render_report_html(report).encode("utf-8")
    packaged.append(("report.html", html))
    packaged.append(("数据/metrics.csv", _metrics_csv(report)))
    packaged.append(("数据/per-class.csv", _per_class_csv(report)))
    packaged.append(("数据/threshold-curve.csv", _curve_csv(report)))

    training = report.get("training") or {}
    for item in training.get("packaged", []):
        source = Path(item["source"])
        if not source.is_file() or source.stat().st_size > 20_000_000:
            continue
        packaged.append((item["target"], source.read_bytes()))
    for label, path_value, target in (
        ("模型门禁报告", report.get("model", {}).get("report_path") if report.get("model") else None, "证据/gate-report.json"),
        ("阈值评估结果", (report.get("evaluation") or {}).get("result_path"), "证据/threshold-result.json"),
        ("阈值评估错例", (report.get("evaluation") or {}).get("errors_path"), "证据/threshold-errors.json"),
    ):
        if not path_value:
            continue
        candidate = _inside(root, Path(path_value) if Path(path_value).is_absolute() else root / path_value)
        if candidate is None or not candidate.is_file() or candidate.stat().st_size > 20_000_000:
            continue
        packaged.append((target, candidate.read_bytes()))

    data_yaml = root / report["dataset"]["release_path"] / "data.yaml"
    if data_yaml.is_file():
        packaged.append(("证据/data.yaml", data_yaml.read_bytes()))
    release_manifest = root / report["dataset"]["release_path"] / "manifest.yaml"
    if release_manifest.is_file():
        packaged.append(("证据/release-manifest.yaml", release_manifest.read_bytes()))

    packaged.append(("交付清单.md", _manifest_text(report, packaged).encode("utf-8")))

    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in packaged:
            archive.writestr(name, payload)
    return buffer.getvalue()


def content_disposition(filename: str) -> str:
    ascii_fallback = "delivery-report.zip"
    return f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{quote(filename)}"

def summarize_report(report: dict) -> dict:
    """Small JSON projection for the builder page (no base64 images)."""
    training = report.get("training") or {}
    model = report.get("model") or {}
    evaluation = report.get("evaluation") or {}
    return {
        "schema_version": report["schema_version"],
        "report_id": report["report_id"],
        "generated_at": report["generated_at"],
        "title": report["title"],
        "subtitle": report["subtitle"],
        "filename": report["filename"],
        "project": report["project"],
        "selection": report["selection"],
        "verdict": report["verdict"],
        "warnings": report["warnings"],
        "evidence_count": len(report.get("evidence") or []),
        "dataset": {
            "id": report["dataset"]["id"],
            "version": report["dataset"]["version"],
            "sample_count": report["dataset"]["sample_count"],
            "split_images": report["dataset"]["split_images"],
        },
        "training": {
            "run_id": training.get("run_id"),
            "name": training.get("name"),
            "status": training.get("status"),
            "best_epoch": training.get("best_epoch"),
        } if training else None,
        "model": {
            "model_id": model.get("model_id"),
            "name": model.get("name"),
            "version": model.get("version"),
            "status": model.get("status"),
        } if model else None,
        "evaluation": {
            "evaluation_id": evaluation.get("evaluation_id"),
            "split": evaluation.get("split"),
            "best": evaluation.get("best"),
        } if evaluation else None,
    }
