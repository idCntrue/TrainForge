"""Run a real threshold evaluation against a published model's labelled split.

This is the reproducible companion to the "模型评估" feature: it starts the API
in-process (auth disabled, local storage root), creates a threshold evaluation
through the same endpoint the UI calls, waits for the out-of-process runner,
and prints the curve's best point next to the production default (0.25).

The evaluation itself still runs through ``yolo_factory.evaluation.runner`` and
``OnnxDetector`` -- the ONNX graph, not ultralytics -- so the numbers describe
the inference path that production actually serves.

Example:

    python scripts/evaluation/run_threshold_eval.py \
        --model-id model-a60899c6e5bf4f9d9103dc4edd0ff84d \
        --splits val test --storage-root D:/YOLO_DATA
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from yolo_factory.api.app import create_app

TERMINAL = {"completed", "failed", "cancelled"}


def _wait(client: TestClient, run_id: str, timeout_seconds: float) -> dict:
    deadline = time.monotonic() + timeout_seconds
    last = None
    while time.monotonic() < deadline:
        response = client.post(f"/api/evaluations/{run_id}/refresh")
        response.raise_for_status()
        run = response.json()
        if run["status"] != (last or {}).get("status"):
            print(f"  [{run_id}] {run['status']} {run.get('progress', 0):.0f}% {run.get('message', '')}")
        last = run
        if run["status"] in TERMINAL:
            return run
        time.sleep(1.0)
    raise TimeoutError(f"evaluation {run_id} did not finish within {timeout_seconds:.0f}s; last={last}")


def _curve_at(result: dict, threshold: float) -> dict | None:
    for entry in result.get("curve") or []:
        if abs(float(entry["threshold"]) - threshold) < 1e-6:
            return entry
    return None


def _summary(run: dict, compare: float) -> dict:
    result = run.get("result") or {}
    best = result.get("best")
    point = _curve_at(result, compare)
    dataset = result.get("dataset") or {}
    return {
        "evaluation_id": run["id"],
        "model_version_id": run.get("model_version_id"),
        "split": result.get("split"),
        "status": run["status"],
        "images_evaluated": dataset.get("evaluated_images"),
        "images_listed": dataset.get("image_count"),
        "missing_label_files": dataset.get("missing_label_files"),
        "failed_images": dataset.get("failed_images"),
        "unmapped_ground_truth": dataset.get("unmapped_ground_truth"),
        "predictions": result.get("prediction_count"),
        "ground_truth": result.get("ground_truth_count"),
        "best": best,
        "at_compare": point,
        "compare_threshold": compare,
        "per_class": result.get("per_class") or [],
        "method": result.get("method") or {},
        "output_directory": run.get("output_directory"),
        "result_path": run.get("result_path"),
    }


def _markdown(model_id: str, summaries: list[dict], compare: float) -> str:
    generated = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    lines = [
        "# 阈值推荐实测：楼板缺板 1.0.0",
        "",
        f"- 模型：`{model_id}`",
        "- 推理路径：`OnnxDetector`（onnxruntime + OpenCV，生产同一条路径）",
        f"- 生成时间：{generated}",
        "",
        "同条件口径：同一划分、同一 IoU=0.5 匹配、同一 ONNX 图、置信度下限 0.01。"
        f"对比值为生产默认 {compare}。",
        "",
    ]
    for item in summaries:
        split = item["split"]
        lines += [
            f"## {split} 划分",
            "",
            f"- 图片：列出 {item['images_listed']}，实际评估 {item['images_evaluated']}，"
            f"缺标签 {item['missing_label_files']}，读图失败 {item['failed_images']}",
            f"- 标注框 {item['ground_truth']}，模型在 conf>=0.01 下的预测 {item['predictions']}",
            f"- 未映射标注：{item['unmapped_ground_truth'] or '无'}",
            "",
        ]
        best = item["best"] or {}
        point = item["at_compare"] or {}
        if best:
            lines += [
                "| 阈值 | precision | recall | F1 | TP | FP | FN |",
                "|---|---|---|---|---|---|---|",
                f"| 推荐 {best['threshold']} | {best['precision']} | {best['recall']} | "
                f"{best['f1']} | {best['true_positive']} | {best['false_positive']} | {best['false_negative']} |",
            ]
        if point:
            lines.append(
                f"| 默认 {point['threshold']} | {point['precision']} | {point['recall']} | "
                f"{point['f1']} | {point['true_positive']} | {point['false_positive']} | {point['false_negative']} |"
            )
        if best and point:
            lines += [
                "",
                f"- F1 差：{round(float(best['f1']) - float(point['f1']), 4)}；"
                f"precision 差：{round(float(best['precision']) - float(point['precision']), 4)}；"
                f"recall 差：{round(float(best['recall']) - float(point['recall']), 4)}；"
                f"误报(FP)差：{int(best['false_positive']) - int(point['false_positive'])}；"
                f"漏检(FN)差：{int(best['false_negative']) - int(point['false_negative'])}",
            ]
        for cls in item["per_class"]:
            cls_best = cls.get("best") or {}
            lines.append(
                f"- 类别 `{cls['class_name']}`（support {cls['support']}）："
                + (
                    f"推荐 {cls_best['threshold']}，P {cls_best['precision']} / R {cls_best['recall']} / F1 {cls_best['f1']}"
                    if cls_best
                    else "无标注，不给推荐"
                )
            )
        lines += ["", f"- 评估记录：`{item['evaluation_id']}`", ""]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--splits", nargs="+", default=["val"], choices=["val", "test"])
    parser.add_argument("--storage-root", default=None, help="Defaults to the app's configured root")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--compare", type=float, default=0.25, help="Production default to compare against")
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--md-out", default=None)
    args = parser.parse_args()

    storage_root = Path(args.storage_root).resolve() if args.storage_root else None
    app = create_app(storage_root=storage_root, auth_enabled=False)

    summaries = []
    with TestClient(app) as client:
        for split in args.splits:
            payload = {"kind": "threshold", "model_version_id": args.model_id, "split": split}
            if args.max_images:
                payload["max_images"] = args.max_images
            print(f"Creating threshold evaluation for {args.model_id} on {split} ...")
            response = client.post("/api/evaluations", json=payload)
            if response.status_code != 201:
                print(f"ERROR {response.status_code}: {response.text}", file=sys.stderr)
                return 2
            created = response.json()
            run = _wait(client, created["id"], args.timeout)
            if run["status"] != "completed":
                print(f"ERROR evaluation {run['id']} ended {run['status']}: {run.get('message')}", file=sys.stderr)
                return 3
            detail = client.get(f"/api/evaluations/{run['id']}").json()
            summary = _summary(detail, args.compare)
            summaries.append(summary)
            best = summary["best"] or {}
            point = summary["at_compare"] or {}
            print(f"  best={best.get('threshold')} F1={best.get('f1')}  "
                  f"vs {args.compare}: F1={point.get('f1')}  "
                  f"images={summary['images_evaluated']}")

    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "model_version_id": args.model_id,
              "compare_threshold": args.compare, "splits": summaries}
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON: {Path(args.json_out).resolve()}")
    if args.md_out:
        Path(args.md_out).write_text(_markdown(args.model_id, summaries, args.compare), encoding="utf-8")
        print(f"Markdown: {Path(args.md_out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
