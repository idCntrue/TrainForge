"""Render the delivery report as one standalone, print-ready HTML document.

This file owns its own visual language on purpose.  The platform UI is a cool,
glass-and-grid operator console; a document a client signs off on should read
like a paper dossier: warm paper, ink, serif headings, numbered sections and a
verification stamp.  Nothing here imports app styles.

The document is self-contained — charts are inline SVG, figures are data URIs —
so the HTML file can be emailed and opened without the platform running.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from html import escape as _e
from math import isfinite

from yolo_factory.reports.charts import format_value, line_chart, stacked_bars

_INK = "#1b1a17"
_MUTED = "#6f6a5e"
_SEA = "#245c4f"
_VERMILION = "#a2432f"
_GOLD = "#8a6a2f"

_STATUS_LABEL = {
    "ready": "通过验收",
    "trial": "可试用",
    "insufficient": "证据不足",
}

_STATUS_CLASS = {
    "ready": "ok",
    "trial": "warn",
    "insufficient": "bad",
}

# Training-time quality verdicts (src/yolo_factory/training/quality_report.py).
_QUALITY_LABEL = {
    "ready": "可用于验收",
    "trial": "可试用",
    "needs_improvement": "需要改进",
    "insufficient_evidence": "证据不足",
}

_METRIC_LABELS = {
    "map50": "mAP50",
    "map50_95": "mAP50-95",
    "map50_box": "mAP50 (box)",
    "map50_95_box": "mAP50-95 (box)",
    "map50_mask": "mAP50 (mask)",
    "map50_95_mask": "mAP50-95 (mask)",
    "precision": "Precision",
    "recall": "Recall",
    "precision_box": "Precision (box)",
    "recall_box": "Recall (box)",
    "precision_mask": "Precision (mask)",
    "recall_mask": "Recall (mask)",
    "box_map50": "mAP50 (box)",
    "box_precision": "Precision (box)",
    "box_recall": "Recall (box)",
    "mask_map50": "mAP50 (mask)",
    "mask_precision": "Precision (mask)",
    "mask_recall": "Recall (mask)",
}

_GATE_LABELS = {
    "training": "训练完成",
    "pt": "PT 权重可用",
    "onnx": "ONNX 导出成功",
    "consistency": "PT / ONNX 检测一致性",
    "mask_consistency": "PT / ONNX 掩码一致性",
    "independent_test_available": "独立测试集可用",
    "quality_recommended": "质量结论推荐交付",
}

_TASK_TYPE_LABEL = {"detect": "目标检测", "segment": "实例分割"}


def _pct(value) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "—"


def _num(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _int(value) -> str:
    if value is None:
        return "—"
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "—"


def _bytes(value) -> str:
    if value is None:
        return "—"
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _quality_text(verdict) -> str:
    if not verdict:
        return "—"
    label = _QUALITY_LABEL.get(str(verdict))
    return f"{label}（{verdict}）" if label else str(verdict)


def _ratios(value) -> str:
    """Render a split-ratio mapping as percentages, train → val → test."""
    if not isinstance(value, dict) or not value:
        return "—"
    # Manifests carry either percentages (70) or fractions (0.7); render both as %.
    split_values = [float(value[key]) for key in ("train", "val", "test") if key in value]
    scale = 100.0 if split_values and all(item <= 1.0 for item in split_values) else 1.0
    parts: list[str] = []
    for key in ("train", "val", "test"):
        if key not in value:
            continue
        number = float(value[key]) * scale
        text = f"{number:.0f}" if abs(number - round(number)) < 1e-9 else f"{number:.1f}"
        parts.append(f"{key} {text}%")
    for key, raw in value.items():
        if key not in {"train", "val", "test"}:
            parts.append(f"{key} {raw}")
    return " · ".join(parts)


def _duration(seconds) -> str:
    if not seconds:
        return "—"
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} 小时 {minutes} 分"
    if minutes:
        return f"{minutes} 分 {sec} 秒"
    return f"{sec} 秒"


def _short_time(value: str | None) -> str:
    if not value:
        return "—"
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S") + " (UTC+08:00)"
    except (TypeError, ValueError):
        return value.replace("T", " ")[:19]


def _table(headers: list[str], rows: list[list[str]], *, numeric: set[int] | None = None, cls: str = "") -> str:
    numeric = numeric or set()
    head = "".join(
        f'<th class="{"num" if index in numeric else ""}">{_e(header)}</th>'
        for index, header in enumerate(headers)
    )
    body = []
    for row in rows:
        cells = "".join(
            f'<td class="{"num" if index in numeric else ""}">{cell}</td>'
            for index, cell in enumerate(row)
        )
        body.append(f"<tr>{cells}</tr>")
    return (
        f'<table class="data {cls}"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table>"
    )


def _facts(items: list[tuple[str, str, str]]) -> str:
    cells = "".join(
        f'<div class="fact"><span class="fact-label">{_e(label)}</span>'
        f'<strong class="fact-value">{value}</strong>'
        f'<small class="fact-note">{_e(note)}</small></div>'
        for label, value, note in items
    )
    return f'<div class="facts">{cells}</div>'


def _section(number: str, title: str, kicker: str, body: str, *, sheet_class: str = "") -> str:
    return (
        f'<section class="sheet {sheet_class}">'
        f'<header class="sec-head"><span class="sec-no">{_e(number)}</span>'
        f'<div><h2>{_e(title)}</h2><p class="sec-kicker">{_e(kicker)}</p></div></header>'
        f"{body}"
        f'<footer class="sheet-foot"><span>TrainForge 交付档案</span><span>第 {_e(number)} 章</span></footer>'
        "</section>"
    )


def _figure(svg_or_uri: str, caption: str, *, image: bool = False) -> str:
    if not svg_or_uri:
        return ""
    inner = f'<img src="{svg_or_uri}" alt="{_e(caption)}"/>' if image else svg_or_uri
    return f'<figure class="figure">{inner}<figcaption>{_e(caption)}</figcaption></figure>'


def _cover(report: dict) -> str:
    project = report["project"]
    dataset = report["dataset"]
    model = report.get("model")
    training = report.get("training")
    evaluation = report.get("evaluation")
    verdict = report["verdict"]
    status = verdict["status"]

    meta_rows = [
        ("报告编号", report["report_id"]),
        ("生成时间", _short_time(report["generated_at"])),
        ("业务任务", f'{project["task_name"]}（{project["task_id"]}）'),
        ("任务类型", _TASK_TYPE_LABEL.get(project["task_type"], project["task_type"])),
        ("数据集版本", f'v{dataset["version"]} · {dataset["id"]}'),
    ]
    if model:
        meta_rows.append(("模型版本", f'{model["name"]} v{model["version"]}'))
    if training:
        meta_rows.append(("训练运行", f'{training["name"]} · {training["run_id"][:20]}…'))
    if evaluation:
        meta_rows.append(("独立评估", f'{evaluation["evaluation_id"][:20]}… · {evaluation["split"] or "?"} 集'))
    meta_rows.append(("生成工具", f'TrainForge {report["generator"]["version"]}'))

    meta_html = "".join(
        f'<div class="meta-row"><dt>{_e(label)}</dt><dd>{_e(value)}</dd></div>'
        for label, value in meta_rows
    )

    return f"""
<section class="sheet cover">
  <div class="cover-band"><span class="wordmark">TRAINFORGE</span><span class="cover-band-note">模型工程平台 · 交付档案</span></div>
  <div class="cover-main">
    <p class="cover-eyebrow">MODEL DELIVERY DOSSIER</p>
    <h1>{_e(project["task_name"])}<br/><span>模型交付报告</span></h1>
    <p class="cover-sub">{_e(report["subtitle"])}</p>
    <dl class="cover-meta">{meta_html}</dl>
  </div>
  <div class="stamp {_STATUS_CLASS[status]}">
    <span class="stamp-small">交付结论</span>
    <strong>{_e(_STATUS_LABEL[status])}</strong>
    <span class="stamp-id">{_e(report["report_id"])}</span>
  </div>
  <div class="cover-foot">
    <p>{_e(report["verdict"]["headline"])}</p>
    <p class="cover-fine">本文档由 TrainForge 自动生成。所有指标均可回溯至附录所列的证据文件；包内每个文件的 sha256 见附录。</p>
  </div>
</section>
"""


def _fraction(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) and 0 <= number <= 1 else None


def _plain_metric(label: str, value, description: str, source: str, raw_label: str) -> str:
    number = _fraction(value)
    if number is None:
        return (f'<div class="plain-metric"><strong>{_e(label)}</strong><b>—</b>'
                f'<p>{_e(description)}</p><small>没有可用的评估数据 · {_e(raw_label)}：—</small></div>')
    return (f'<div class="plain-metric"><strong>{_e(label)}</strong><b>{_pct(number)}</b>'
            f'<div class="plain-bar"><span style="width:{number * 100:.1f}%"></span></div>'
            f'<p>{_e(description)}</p><small>{_e(source)} · {_e(raw_label)}：{_num(number, 4)}</small></div>')


def _reader_section(report: dict) -> str:
    project = report.get("project") or {}
    dataset = report.get("dataset") or {}
    training = report.get("training") or {}
    evaluation = report.get("evaluation") or {}
    best = evaluation.get("best") or {}
    overall = (training.get("test_metrics") or {}).get("overall") or {}
    verdict = report["verdict"]
    status = verdict.get("status")
    conclusion = {
        "ready": "已满足本报告的交付验收条件，可作为交付基线。使用前仍需在实际现场验证。",
        "trial": "可以先试用，但还有验收条件未满足；正式使用前请处理后文列出的事项。",
        "insufficient": "现有证据不足，暂不能作为交付验收版本；请先补齐后文列出的检查和评估。",
    }.get(status, "现有信息不足以判断是否适合交付，请查看后文的验收依据。")
    task = project.get("task_type")
    capability = {
        "detect": "在图片或视频画面中寻找目标，并用框标出位置。",
        "segment": "在图片或视频画面中寻找目标，并标出目标的具体轮廓。",
    }.get(task, "未记录可说明的模型任务类型。")
    if not training:
        capability = "当前没有训练记录。数据集的任务设定：" + capability
    raw_names = (dataset.get("data_yaml") or {}).get("names") or dataset.get("class_names") or []
    if isinstance(raw_names, dict):
        raw_names = list(raw_names.values())
    if not isinstance(raw_names, list):
        raw_names = []
    selected = training.get("selected_classes") or raw_names
    display_names = project.get("display_names") or {}
    names = [str(display_names.get(str(name)) or name) for name in selected if name is not None]
    objects = ("找的是：" + "、".join(names)) if names else "识别对象：未记录类别。"
    if not training:
        objects = ("数据集列出的对象：" + "、".join(names)) if names else "数据集类别未记录。"
    size = training.get("image_size")
    size_text = f"训练输入尺寸为 {_int(size)} 像素。" if _int(size) != "—" else "训练输入尺寸未记录。"
    threshold = _fraction(best.get("threshold"))
    threshold_text = (f"建议阈值 {_pct(threshold)}：只保留置信度达到这个值的检测结果；置信度不是准确概率。"
                      if threshold is not None else "尚无可用的推荐阈值，请先完成阈值评估。")
    split = str(evaluation.get("split") or "未知")
    source = f"阈值评估（{split} 集）"
    def rate(key: str) -> tuple[object, str, str]:
        if _fraction(best.get(key)) is not None:
            return best[key], source, key.title()
        suffix = "mask" if task == "segment" else "box"
        for candidate in (f"{key}_{suffix}", f"{suffix}_{key}", key):
            if _fraction(overall.get(candidate)) is not None:
                return overall[candidate], "独立测试集", candidate
        return None, source, key.title()

    recall_value, recall_source, recall_label = rate("recall")
    precision_value, precision_source, precision_label = rate("precision")
    combined_value, combined_source, combined_label = best.get("f1"), source, "F1"
    combined_description = "综合考虑找得全和报得准，不能单独代表现场效果。"
    if _fraction(combined_value) is None:
        suffix = "mask" if task == "segment" else "box"
        for candidate in (f"map50_95_{suffix}", "map50_95"):
            if _fraction(overall.get(candidate)) is not None:
                combined_value, combined_source, combined_label = overall[candidate], "独立测试集", candidate
                combined_description = "在不同严格程度下综合衡量识别和位置贴合标注的表现。"
                break
    # Never mix scores from different evaluations without identifying their source.
    metric_cards = "".join([
        _plain_metric("找得全不全", recall_value, "在评估标注中真实存在的目标里，找出了多少。", recall_source, recall_label),
        _plain_metric("报得准不准", precision_value, "在模型报出的目标里，有多少与标注相符。", precision_source, precision_label),
        _plain_metric("综合表现", combined_value, combined_description, combined_source, combined_label),
    ])
    quality = (training.get("quality_report") or {}).get("verdict")
    quality_note = f'训练质量结论：{_e(_quality_text(quality))}。' if quality else "没有记录训练质量结论。"
    warnings = report.get("warnings") or []
    warning_items = "".join(f'<li>{_e(str(item))}</li>' for item in warnings[:3])
    risk = f'<ul>{warning_items}</ul>' if warning_items else '<p>未记录具体风险提示；这不代表现场使用没有风险。</p>'
    if len(warnings) > 3:
        risk += f'<p>另有 {len(warnings) - 3} 条提示，详见后面的风险与局限。</p>'
    pending = [check for check in verdict.get("checks", []) if not check.get("passed")]
    if pending and pending[0].get("action"):
        risk += f'<p>建议先做：{_e(str(pending[0]["action"]))}。其他待办见后文。</p>'
    errors = evaluation.get("errors") or {}
    counts = errors.get("counts") or {}
    if errors.get("available") and any(counts.get(key) is not None for key in ("false_positive", "false_negative", "wrong_class")):
        error_text = (f'已记录错例：误报 {_int(counts.get("false_positive"))}，漏掉 {_int(counts.get("false_negative"))}，'
                      f'类别报错 {_int(counts.get("wrong_class"))}；这些是本次评估中的数量。')
    else:
        error_text = "没有可用的错例统计，无法判断误报或漏报的规律。"
    body = f"""
<div class="verdict-box {_STATUS_CLASS.get(status, 'bad')}"><div class="verdict-title"><strong>{_e(conclusion)}</strong></div>
<p class="verdict-meta">{_e(str(verdict.get('headline') or ''))} {quality_note}</p></div>
<div class="plain-capabilities"><div><strong>模型能做什么</strong><p>{_e(capability)}</p><p>{_e(objects)}</p></div>
<div><strong>怎么使用</strong><p>输入：图片或视频。{_e(size_text)}</p><p>{_e(threshold_text)}</p></div></div>
<h3 class="sub-head">效果怎么样</h3><div class="plain-metrics">{metric_cards}</div>
<p class="fineprint">以上效果仅对应标注数据和各卡片所示的评估来源，计算口径可能不同，不保证现场效果。独立测试集指标与逐类数据见技术附录。</p>
<h3 class="sub-head">使用时要知道的</h3><div class="plain-risks">{risk}<p>{_e(error_text)}</p><p>更换现场、输入尺寸或设备后，请重新验证效果和延迟。</p></div>
"""
    return _section("01", "一页看懂", "模型能做什么、效果怎么样、使用时要注意什么", body, sheet_class="reader-sheet")


def _summary_section(report: dict) -> str:
    verdict = report["verdict"]
    training = report.get("training") or {}
    evaluation = report.get("evaluation") or {}
    dataset = report["dataset"]

    overall = (training.get("test_metrics") or {}).get("overall") or {}
    best = evaluation.get("best") or {}
    facts = [
        ("测试集 mAP50", _num(overall.get("map50") if "map50" in overall else overall.get("map50_box"), 3), "test-metrics.json"),
        ("测试集 mAP50-95", _num(overall.get("map50_95") if "map50_95" in overall else overall.get("map50_95_box"), 3), "test-metrics.json"),
        ("推荐阈值", _num(best.get("threshold"), 2), "阈值评估"),
        ("阈值下 Precision", _pct(best.get("precision")), "阈值评估"),
        ("阈值下 Recall", _pct(best.get("recall")), "阈值评估"),
        ("测试集样本", _int(dataset["split_images"].get("test")), "张图片"),
    ]
    facts_html = _facts(facts)

    checks = "".join(
        f'<li class="{"pass" if check["passed"] else "fail"}">'
        f'<span class="check-mark">{"✓" if check["passed"] else "✗"}</span>'
        f'<div><strong>{_e(check["label"])}</strong><small>{_e(check["note"])}</small></div></li>'
        for check in verdict["checks"]
    )

    score = {
        "ready": "交付基线",
        "trial": "试用版本",
        "insufficient": "不可验收",
    }[verdict["status"]]

    body = f"""
<div class="verdict-box {_STATUS_CLASS[verdict["status"]]}">
  <div class="verdict-title"><span>{_e(score)}</span><strong>{_e(verdict["headline"])}</strong></div>
  <p class="verdict-meta">结论由 {len(verdict["checks"])} 项验收条件计算得出，逐项依据见下表；本报告不含主观评分。</p>
</div>
{facts_html}
<h3 class="sub-head">验收条件</h3>
<ol class="checklist">{checks}</ol>
<p class="fineprint">指标口径：mAP 与 Precision/Recall 取自训练完成时冻结的独立测试集评估（test-metrics.json）；推荐阈值与对应 Precision/Recall 来自阈值评估记录。两者数据集划分不同时会分别标注。</p>
"""
    return _section("02", "技术附录：交付结论", "验收条件与原始指标", body)


def _dataset_section(report: dict) -> str:
    dataset = report["dataset"]
    quality = dataset.get("quality") or {}
    split_images = dataset["split_images"]
    split_instances = dataset["split_instances"]
    total_images = max(dataset["sample_count"], 1)

    split_rows = []
    for split in ("train", "val", "test"):
        images = int(split_images.get(split) or 0)
        instances = int(split_instances.get(split) or 0)
        split_rows.append([
            {"train": "训练集 train", "val": "验证集 val", "test": "测试集 test"}[split],
            _int(images),
            _int(instances),
            _pct(images / total_images),
        ])
    split_table = _table(["划分", "图片数", "标注实例数", "图片占比"], split_rows, numeric={1, 2, 3})

    class_instances = dataset["class_instances"]
    class_rows = []
    for name, counts in sorted(
        class_instances.items(),
        key=lambda item: -sum(int(v or 0) for v in (item[1] or {}).values()),
    ):
        counts = counts or {}
        train = int(counts.get("train") or 0)
        val = int(counts.get("val") or 0)
        test = int(counts.get("test") or 0)
        class_rows.append([_e(name), _int(train), _int(val), _int(test), _int(train + val + test)])
    class_table = _table(["类别", "train", "val", "test", "合计"], class_rows, numeric={1, 2, 3, 4})

    chart_rows = [
        (name, [int((counts or {}).get(split) or 0) for split in ("train", "val", "test")])
        for name, counts in class_instances.items()
    ]
    chart_rows.sort(key=lambda item: -sum(item[1]))
    class_chart = _figure(
        stacked_bars(chart_rows, [("train", "#245c4f"), ("val", "#8a6a2f"), ("test", "#a2432f")], title="各类别标注实例数（按划分）"),
        "图 3-1　类别实例分布。仅按标注计数，不代表样本质量。",
    ) if chart_rows else ""

    manifest = dataset.get("manifest") or {}
    source_note = "训练时冻结的数据集快照" if dataset.get("quality_source") == "training_snapshot" else "按当前发布目录现场扫描"

    issues = []
    for blocker in (quality.get("blockers") or [])[:8]:
        issues.append(f'<li class="fail">{_e(str(blocker))}</li>')
    for warning in (quality.get("warnings") or [])[:8]:
        issues.append(f'<li class="warn">{_e(str(warning))}</li>')
    issues_html = f'<ul class="notes">{"".join(issues)}</ul>' if issues else '<p class="fineprint">数据集扫描未发现阻断项。</p>'

    body = f"""
<div class="grid2">
  <div>
    {_table(["项目", "内容"], [
        ["数据集版本", f'v{_e(dataset["version"])}'],
        ["版本记录", _e(dataset["id"])],
        ["发布时间", _e(_short_time(dataset["created_at"]))],
        ["标注来源", _e(dataset["annotation_export_id"])],
        ["发布目录", f'<span class="mono">{_e(dataset["release_path"])}</span>'],
    ], cls="kv")}
  </div>
  <div>
    {_table(["划分参数", "内容"], [
        ["目标比例", _e(_ratios(manifest.get("requested_ratios")))],
        ["实际比例", _e(_ratios(manifest.get("actual_ratios")))],
        ["划分种子", _e(str(manifest.get("split_seed") if manifest.get("split_seed") is not None else "—"))],
        ["分组策略", _e(str(manifest.get("grouping_strategy") or "—"))],
        ["质量数据来源", _e(source_note)],
    ], cls="kv")}
  </div>
</div>
<h3 class="sub-head">划分规模</h3>
{split_table}
<h3 class="sub-head">类别分布</h3>
{class_table}
{class_chart}
<h3 class="sub-head">数据质量检查</h3>
{issues_html}
<p class="fineprint">空标注文件 {_int(len(quality.get("empty_label_files") or []))} 个（通常为背景帧），缺失标注 {_int(len(quality.get("missing_label_files") or []))} 个。类别不平衡比：{_num(quality.get("imbalance_ratio"), 2)}。</p>
"""
    return _section("03", "数据集", "训练实际使用的数据版本与分布", body)


def _metric_rows(metrics: dict) -> list[list[str]]:
    rows = []
    for key, label in _METRIC_LABELS.items():
        if key in metrics and metrics[key] is not None:
            rows.append([label, _num(metrics[key], 4)])
    return rows


def _training_section(report: dict) -> str:
    training = report.get("training")
    if not training:
        body = '<p class="empty-note">这个数据集版本还没有训练记录。</p>'
        return _section("04", "训练过程", "训练配置与逐轮表现", body)

    config_rows = [
        ["基础模型", _e(training["base_model"])],
        ["训练轮数", _int(training["epochs"])],
        ["Batch", _int(training["batch"])],
        ["输入尺寸", f'{_int(training["image_size"])} px'],
        ["设备", _e(training["device"])],
        ["优化器", _e(training["optimizer"])],
        ["随机种子", _int(training["seed"]) if training["seed"] is not None else "未记录"],
        ["确定性模式", "是" if training["deterministic"] else ("否" if training["deterministic"] is False else "未记录")],
        ["增广方案", _e(training["augment_profile"])],
        ["早停耐心", _int(training["patience"])],
    ]
    quality = training.get("quality_report") or {}
    completion_rows = [
        ["开始时间", _e(_short_time(training["created_at"]))],
        ["结束时间", _e(_short_time(training["finished_at"]))],
        ["总耗时", _e(_duration(training["duration_seconds"]))],
        ["最佳轮次", _int(training.get("best_epoch"))],
        ["实际完成轮次", _int(training.get("epoch"))],
        ["训练质量结论", _e(_quality_text(quality.get("verdict")))],
    ]

    history = training.get("history") or []
    charts = ""
    if history:
        is_segment = training["task_type"] == "segment"
        quality_series = []
        if is_segment:
            quality_series.append({"name": "mAP50-95 (mask)", "color": _SEA,
                                   "points": [(row["epoch"], row.get("map50_95_mask")) for row in history]})
        quality_series.append({"name": "mAP50-95 (box)", "color": _GOLD,
                               "points": [(row["epoch"], row.get("map50_95_box")) for row in history]})
        quality_series.append({"name": "Precision", "color": "#5b6f86",
                               "points": [(row["epoch"], row.get("precision_box")) for row in history]})
        quality_series.append({"name": "Recall", "color": _VERMILION,
                               "points": [(row["epoch"], row.get("recall_box")) for row in history]})
        loss_series = [
            {"name": "train box loss", "color": _SEA,
             "points": [(row["epoch"], row.get("train_box_loss")) for row in history]},
            {"name": "val box loss", "color": _VERMILION,
             "points": [(row["epoch"], row.get("val_box_loss")) for row in history]},
        ]
        charts = (
            '<div class="grid2 charts">'
            + _figure(line_chart(quality_series, title="验证集指标 / epoch", height=240), "图 4-1　验证集 mAP 与 P/R 随轮次变化。")
            + _figure(line_chart(loss_series, title="box loss / epoch", height=240), "图 4-2　训练与验证损失。")
            + "</div>"
        )

    test_metrics = training.get("test_metrics") or {}
    overall = test_metrics.get("overall") or {}
    test_rows = _metric_rows(overall)
    if test_rows:
        test_table = _table(["测试集指标", "数值"], test_rows, numeric={1})
    else:
        test_table = '<p class="empty-note">没有生成 test-metrics.json，本报告不提供测试集指标。</p>'

    per_class_rows = []
    for item in test_metrics.get("per_class") or []:
        per_class_rows.append([
            _e(str(item.get("class_name"))),
            _num(item.get("map50")),
            _num(item.get("map50_95")),
            _num(item.get("precision")),
            _num(item.get("recall")),
        ])
    per_class_table = (
        _table(["类别", "mAP50", "mAP50-95", "Precision", "Recall"], per_class_rows, numeric={1, 2, 3, 4})
        if per_class_rows else ""
    )

    images = training.get("images") or {}
    figures = ""
    curve_image = images.get("ultralytics/results.png")
    confusion = images.get("ultralytics/confusion_matrix.png")
    if curve_image or confusion:
        figures = '<div class="grid2 figures">' + "".join(filter(None, [
            _figure(curve_image, "图 4-3　Ultralytics 训练结果总览。", image=True) if curve_image else "",
            _figure(confusion, "图 4-4　验证集混淆矩阵（绝对计数）。", image=True) if confusion else "",
        ])) + "</div>"

    body = f"""
<div class="grid2">
  <div>{_table(["训练配置", "值"], config_rows, cls="kv")}</div>
  <div>{_table(["运行记录", "值"], completion_rows, cls="kv")}</div>
</div>
<h3 class="sub-head">逐轮表现</h3>
{charts if charts else '<p class="empty-note">该运行没有保存逐轮 results.csv。</p>'}
<h3 class="sub-head">独立测试集指标</h3>
{test_table}
{per_class_table}
{figures}
"""
    return _section("04", "训练过程", "配置、收敛过程与独立测试结果", body)


def _model_section(report: dict) -> str:
    model = report.get("model")
    if not model:
        body = '<p class="empty-note">这份报告未关联模型版本，只覆盖数据集与训练记录。</p>'
        return _section("05", "模型验收", "导出产物与一致性门禁", body)

    gate_rows = [
        [_e(_GATE_LABELS.get(key, key)), "通过" if value else "未通过"]
        for key, value in (model.get("gates") or {}).items()
    ]
    gates_table = _table(["门禁项", "结论"], gate_rows, cls="gates")

    environment = model.get("report_environment") or model.get("environment") or {}
    env_rows = [[_e(str(key)), f'<span class="mono">{_e(str(value))}</span>'] for key, value in environment.items()]
    env_table = _table(["环境", "版本"], env_rows, cls="kv") if env_rows else ""

    artifact_rows = []
    for key, label in (("pt", "best.pt"), ("onnx", "source.onnx")):
        artifact = (model.get("artifacts") or {}).get(key) or {}
        artifact_rows.append([
            label,
            _bytes(artifact.get("size_bytes")),
            f'<span class="mono hash">{_e(str(artifact.get("sha256") or "—"))}</span>',
        ])
    artifact_table = _table(["产物", "大小", "sha256"], artifact_rows, numeric={1})

    consistency = model.get("consistency")
    consistency_html = ""
    if consistency:
        consistency_html = _facts([
            ("一致性抽样", _int(consistency.get("samples")), "张图片"),
            ("比对框对", _int(consistency.get("pairs")), "个检测对"),
            ("box IoU 最小", _num(consistency.get("box_iou_min"), 4), "PT vs ONNX"),
            ("box IoU 均值", _num(consistency.get("box_iou_mean"), 4), "PT vs ONNX"),
            ("置信度最大偏差", _num(consistency.get("confidence_delta_max"), 5), "绝对值"),
        ])

    status_label = {"candidate": "候选", "published": "已发布", "blocked": "已阻断", "archived": "已归档"}.get(
        model.get("status"), model.get("status")
    )

    # A gate report can predate a later registry flag (e.g. quality_recommended),
    # so the overall verdict must agree with the detail rows above it.
    failed_gates = [key for key, value in (model.get("gates") or {}).items() if not value]
    if model.get("report_passed") is True:
        gate_overall = f"部分未通过（{len(failed_gates)} 项）" if failed_gates else "通过"
    elif model.get("report_passed") is False:
        gate_overall = "未通过"
    else:
        gate_overall = "未生成"
    gate_source = "门禁报告与注册表" if failed_gates else "来自门禁报告"

    body = f"""
{_facts([
    ("模型", _e(f'{model["name"]}'), _e(f'v{model["version"]}')),
    ("状态", _e(str(status_label)), _e(model["model_id"][:24] + "…")),
    ("门禁总评", gate_overall, gate_source),
    ("发布时间", _e(_short_time(model.get("published_at"))), "模型中心"),
])}
<h3 class="sub-head">门禁明细</h3>
{gates_table}
<h3 class="sub-head">导出产物</h3>
{artifact_table}
<p class="fineprint">权重文件不随本报告打包，通过平台「模型中心 → 导出」单独交付；请用上表 sha256 核对两份交付是否一致。</p>
{('<h3 class="sub-head">PT / ONNX 一致性</h3>' + consistency_html) if consistency_html else ''}
{('<h3 class="sub-head">导出环境</h3>' + env_table) if env_table else ''}
"""
    return _section("05", "模型验收", "导出产物、门禁结论与推理一致性", body)


def _evaluation_section(report: dict) -> str:
    evaluation = report.get("evaluation")
    if not evaluation:
        body = (
            '<p class="empty-note">尚未运行阈值评估，本章不提供推荐置信度与逐类精确率/召回率。</p>'
            '<p class="fineprint">在「模型评估」页选择该模型、运行一次阈值推荐即可补齐本章。</p>'
        )
        return _section("06", "独立评估", "推荐阈值、逐类指标与错例", body)

    best = evaluation.get("best") or {}
    counts = (evaluation.get("errors") or {}).get("counts") or {}

    facts = _facts([
        ("评估集", _e(str(evaluation.get("split") or "?")), f'{_int(evaluation.get("sample_count"))} 张'),
        ("推荐阈值", _num(best.get("threshold"), 2), "使 F1 最大的置信度"),
        ("Precision", _pct(best.get("precision")), "该阈值下"),
        ("Recall", _pct(best.get("recall")), "该阈值下"),
        ("F1", _num(best.get("f1"), 4), "该阈值下"),
    ])

    curve = evaluation.get("curve") or []
    curve_figure = ""
    if curve:
        series = [
            {"name": "Precision", "color": _SEA, "points": [(item["threshold"], item.get("precision")) for item in curve]},
            {"name": "Recall", "color": _GOLD, "points": [(item["threshold"], item.get("recall")) for item in curve]},
            {"name": "F1", "color": _VERMILION, "points": [(item["threshold"], item.get("f1")) for item in curve]},
        ]
        if best.get("threshold") is not None:
            series.append({
                "name": "推荐阈值", "color": "#8a857a", "dashed": True,
                "points": [(float(best["threshold"]), 0.0), (float(best["threshold"]), 1.0)],
            })
        curve_figure = _figure(
            line_chart(series, y_min=0.0, y_max=1.0, x_label="confidence threshold", height=280),
            "图 6-1　不同置信度阈值下的 Precision / Recall / F1。",
        )

    per_class_rows = []
    for item in evaluation.get("per_class") or []:
        class_best = item.get("best") or {}
        per_class_rows.append([
            _e(str(item.get("class_name"))),
            _int(item.get("support")),
            _num(class_best.get("threshold"), 2),
            _pct(class_best.get("precision")),
            _pct(class_best.get("recall")),
            _num(class_best.get("f1"), 3),
        ])
    per_class_table = (
        _table(["类别", "支持实例", "推荐阈值", "Precision", "Recall", "F1"], per_class_rows, numeric={1, 2, 3, 4, 5})
        if per_class_rows else ""
    )

    errors_html = ""
    if evaluation.get("errors", {}).get("available"):
        error_images = sorted(
            evaluation["errors"].get("images") or [],
            key=lambda item: -(
                int(item.get("false_positive") or 0) + int(item.get("false_negative") or 0) + int(item.get("wrong_class") or 0)
            ),
        )
        rows = []
        for item in error_images[:14]:
            rows.append([
                f'<span class="mono file">{_e(str(item.get("image_name")))}</span>',
                _int(item.get("true_positive")),
                _int(item.get("false_positive")),
                _int(item.get("false_negative")),
                _int(item.get("wrong_class")),
            ])
        table = _table(["图片", "TP", "误检", "漏检", "类别错"], rows, numeric={1, 2, 3, 4})
        truncated = '<p class="fineprint">仅列出错例最多的一部分；完整清单见包内 threshold-errors.json。</p>' if evaluation["errors"].get("truncated") else ""
        errors_html = f"""
<h3 class="sub-head">错例分布（阈值 {_num((evaluation.get("errors") or {}).get("threshold"), 2)}）</h3>
{_facts([
    ("错误图片", _int(counts.get("error_images")), "至少一个错误"),
    ("误检框", _int(counts.get("false_positive")), "无对应标注"),
    ("漏检框", _int(counts.get("false_negative")), "标注未被检出"),
    ("类别错", _int(counts.get("wrong_class")), "检到但类别不符"),
])}
{table}
{truncated}
<p class="fineprint">每张错例都会记录在平台「模型评估 → 错例」中，可从卡片直接跳到标注页修正后回流训练。</p>
"""
    else:
        errors_html = (
            '<p class="fineprint">本次评估记录没有保存错例明细文件，无法列出误检与漏检图片；'
            '在「模型评估」页重新运行一次阈值推荐即可生成。</p>'
        )

    body = f"""
{facts}
{curve_figure}
<h3 class="sub-head">逐类阈值表现</h3>
{per_class_table}
{errors_html}
"""
    return _section("06", "独立评估", "在什么阈值下、每类错在哪", body)


def _false_alarm_section(report: dict) -> str:
    record = report.get("false_alarm")
    if not record:
        return ""
    totals = record.get("totals") or {}
    body = f"<p>误报测试：{_e(record.get('evaluation_id'))}；推理记录：{_e(record.get('inference_run_id'))}</p>"
    body += _facts([("每小时误报", _num(totals.get("alarms_per_hour"), 3), "按实际处理帧数计算"), ("每千帧误报", _num(totals.get("alarms_per_1000_frames"), 3), "报警次数 / 实际处理帧数 × 1000"), ("已处理帧数", _int(totals.get("processed_frames")), "")])
    if (record.get('video') or {}).get('incomplete'):
        body += '<p>视频未完整处理；误报率按实际处理帧数计算。</p>'
    return _section("", "真实视频误报", "报警统计", body)


def _risk_section(report: dict) -> str:
    warnings = report.get("warnings") or []
    verdict = report["verdict"]
    actions = [check for check in verdict["checks"] if not check["passed"]]

    warning_html = (
        '<ul class="notes">' + "".join(f'<li class="warn">{_e(item)}</li>' for item in warnings) + "</ul>"
        if warnings else "<p>未记录到需要提示的风险。</p>"
    )
    action_html = (
        '<ol class="actions">' + "".join(
            f'<li><strong>{_e(check["label"])}</strong>'
            f'<span class="action-note">{_e(check["note"])}</span>'
            f'<span>{_e(check["action"])}</span></li>'
            for check in actions
        ) + "</ol>"
        if actions else '<p class="fineprint">全部验收条件已满足，无需补充动作。</p>'
    )

    body = f"""
<h3 class="sub-head">已知局限</h3>
{warning_html}
<h3 class="sub-head">补齐验收的建议动作</h3>
{action_html}
<h3 class="sub-head">使用边界</h3>
<p class="fineprint">本报告只描述所列数据集版本、训练运行与模型版本；换数据集、换输入尺寸或换部署硬件后，指标不自动成立。若用于现场告警，请按部署环境实测延迟与误报率后再调整置信度阈值。</p>
"""
    return _section("07", "风险与局限", "把不确定性写清楚", body)


def _evidence_section(report: dict) -> str:
    rows = []
    for item in report.get("evidence") or []:
        included = "随包交付" if item.get("included") else "单独交付"
        rows.append([
            f'<strong>{_e(str(item.get("label")))}</strong>'
            f'<br/><span class="mono file">{_e(str(item.get("path") or "—"))}</span>',
            _e(included),
            _bytes(item.get("size_bytes")),
            f'<span class="mono hash">{_e(str(item.get("sha256") or "—"))}</span>',
        ])
    table = _table(["证据文件", "交付方式", "大小", "sha256"], rows, numeric={2}, cls="evidence")

    body = f"""
<p class="fineprint">下表列出本报告引用的全部证据文件。包内文件与本节 sha256 一一对应；单独交付的权重请在收到后核对同一哈希。</p>
{table}
<p class="fineprint">复现说明：训练记录中的数据集版本、随机种子、训练参数与完整命令（args.yaml）随包提供；评估使用同一模型与同一划分，阈值扫描范围与 IoU 规则见 threshold-result.json 的 method 字段。</p>
"""
    return _section("08", "附录：证据清单", "可核对、可复现的文件与哈希", body)


def _glossary_section() -> str:
    entries = [
        ("检测与分割", "检测用矩形框标出对象的位置；分割进一步标出对象的轮廓和区域。"),
        ("置信度阈值", "模型为每个结果给出置信度分数，低于设定阈值的结果会被过滤。分数并不等于结果真实正确的概率。"),
        ("Precision（精确率）", "模型报出的结果中，与标注相符的比例；误报多时通常会降低。"),
        ("Recall（召回率）", "标注中真实存在的目标里被找到的比例；漏检多时通常会降低。"),
        ("F1", "精确率和召回率的调和平均，用于同时观察误报和漏报的平衡。"),
        ("mAP50", "IoU 衡量预测位置与标注重叠的程度。mAP50 在 IoU 0.50 的匹配标准下汇总各类别表现，数值越高表示该评估集上整体表现越好。"),
        ("mAP50-95", "在多个从宽到严的位置匹配标准下取平均，更关注定位或分割区域是否贴合标注。"),
        ("TP、误检、漏检", "TP 是与标注正确匹配的结果；误检是报出但未匹配的结果，漏检是标注中存在却没有匹配到的目标。"),
        ("门禁、PT 与 ONNX 一致性", "门禁是交付前的一组检查。PT 和 ONNX 是模型文件格式；一致性检查比较两种格式在抽样数据上的输出，并不保证所有现场输入都相同。"),
    ]
    body = '<dl class="glossary">' + ''.join(f'<div><dt>{_e(term)}</dt><dd>{_e(explanation)}</dd></div>' for term, explanation in entries) + '</dl>'
    return _section("09", "术语小词典", "报告中常见说法的简单解释", body)


_CSS = """
:root{
  --paper:#fcfbf7; --ink:#1b1a17; --muted:#6f6a5e; --rule:#d9d3c4;
  --accent:#a2432f; --sea:#245c4f; --gold:#8a6a2f; --wash:#f2eee4;
  --serif:"Songti SC","STSong","Noto Serif CJK SC","Source Han Serif SC",SimSun,serif;
  --mono:"SF Mono","Cascadia Mono",Consolas,"Liberation Mono",monospace;
}
*{box-sizing:border-box;}
html{background:#e7e2d6;}
body{margin:0;padding:26px 0 46px;background:#e7e2d6;color:var(--ink);font-family:var(--serif);font-size:10.5pt;line-height:1.8;}
.toolbar{max-width:210mm;margin:0 auto 14px;padding:12px 18px;display:flex;align-items:center;justify-content:space-between;gap:12px;border:1px solid var(--rule);background:var(--paper);font-family:system-ui,sans-serif;font-size:12px;color:var(--muted);}
.toolbar strong{color:var(--ink);font-size:13px;letter-spacing:.02em;}
.toolbar button{font:inherit;font-size:12px;padding:7px 14px;border:1px solid var(--ink);background:var(--ink);color:#fcfbf7;cursor:pointer;border-radius:2px;}
.toolbar button:hover{background:#000;}
.sheet{position:relative;width:210mm;min-height:297mm;margin:0 auto 14px;padding:20mm 18mm 18mm;background:var(--paper);box-shadow:0 12px 34px -18px rgba(30,24,14,.55);display:flex;flex-direction:column;overflow:hidden;}
.sheet::before{content:"";position:absolute;inset:9mm 9mm auto;height:1px;background:repeating-linear-gradient(90deg,var(--rule) 0 3px,transparent 3px 7px);opacity:.5;}
.sheet-foot{margin-top:auto;padding-top:10mm;display:flex;justify-content:space-between;font-size:8pt;letter-spacing:.14em;color:#a39c8c;border-top:1px solid var(--rule);}
.cover{padding-top:16mm;}
.cover-band{display:flex;align-items:baseline;justify-content:space-between;padding-bottom:6mm;border-bottom:2px solid var(--ink);}
.wordmark{font-family:var(--mono);font-size:11pt;font-weight:700;letter-spacing:.34em;}
.cover-band-note{font-size:8.5pt;letter-spacing:.18em;color:var(--muted);}
.cover-main{margin-top:22mm;}
.cover-eyebrow{font-family:var(--mono);font-size:8pt;letter-spacing:.3em;color:var(--accent);margin:0 0 6mm;}
.cover h1{margin:0;font-size:34pt;line-height:1.28;font-weight:700;letter-spacing:.02em;}
.cover h1 span{font-size:26pt;color:#3a372f;}
.cover-sub{margin:7mm 0 0;font-size:12pt;color:var(--muted);}
.cover-meta{margin:14mm 0 0;border-top:1px solid var(--rule);}
.meta-row{display:grid;grid-template-columns:34mm 1fr;gap:4mm;padding:2.6mm 0;border-bottom:1px solid var(--rule);}
.meta-row dt{margin:0;color:var(--muted);font-size:9.5pt;letter-spacing:.06em;}
.meta-row dd{margin:0;font-size:10pt;word-break:break-all;}
.stamp{position:absolute;right:20mm;bottom:64mm;width:46mm;height:46mm;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:1.5mm;border:1.2mm double currentColor;color:var(--accent);transform:rotate(-5deg);opacity:.92;text-align:center;}
.stamp.ok{color:var(--sea);}
.stamp.warn{color:var(--gold);}
.stamp.bad{color:var(--accent);}
.stamp-small{font-size:8pt;letter-spacing:.3em;}
.stamp strong{font-size:15pt;letter-spacing:.12em;}
.stamp-id{font-family:var(--mono);font-size:7pt;letter-spacing:.04em;}
.cover-foot{margin-top:auto;padding-top:10mm;border-top:2px solid var(--ink);font-size:9.5pt;color:#3a372f;}
.cover-fine{font-size:8pt;color:var(--muted);margin-top:2mm;}
.sec-head{display:flex;gap:7mm;align-items:flex-start;padding-bottom:5mm;border-bottom:2px solid var(--ink);margin-bottom:8mm;}
.sec-no{font-family:var(--mono);font-size:26pt;line-height:1;color:var(--accent);font-weight:700;}
.sec-head h2{margin:0;font-size:20pt;letter-spacing:.04em;}
.sec-kicker{margin:1.5mm 0 0;font-size:9pt;color:var(--muted);letter-spacing:.06em;}
h3.sub-head{margin:9mm 0 3mm;font-size:11.5pt;letter-spacing:.1em;display:flex;align-items:center;gap:3mm;}
h3.sub-head::after{content:"";flex:1;height:1px;background:var(--rule);}
h3.sub-head:first-child{margin-top:0;}
table.data{width:100%;border-collapse:collapse;font-size:9pt;line-height:1.55;}
table.data th{font-weight:600;font-size:8pt;letter-spacing:.12em;color:var(--muted);text-align:left;padding:2mm 2.5mm;border-bottom:1.4px solid var(--ink);}
table.data td{padding:2.1mm 2.5mm;border-bottom:1px solid var(--rule);vertical-align:top;}
table.data tr:last-child td{border-bottom:1px solid var(--rule);}
table.data .num{text-align:right;font-family:var(--mono);font-size:8.5pt;font-variant-numeric:tabular-nums;white-space:nowrap;}
table.data th.num{text-align:right;}
table.kv td:first-child{width:32%;color:var(--muted);}
table.gates td:last-child{font-weight:600;}
table.evidence td:nth-child(2){white-space:nowrap;}
table.evidence td:nth-child(3){white-space:nowrap;}
.mono{font-family:var(--mono);font-size:8pt;}
.hash{font-size:6.6pt;line-height:1.5;word-break:break-all;color:#5f5a4e;}
.file{font-size:7.6pt;word-break:break-all;color:#5f5a4e;}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(30mm,1fr));border:1px solid var(--ink);margin:0 0 6mm;}
.fact{padding:4mm 4.5mm 3.5mm;border-right:1px solid var(--rule);}
.fact:last-child{border-right:0;}
.fact-label{display:block;font-size:7.8pt;letter-spacing:.14em;color:var(--muted);}
.fact-value{display:block;font-family:var(--mono);font-size:16pt;line-height:1.3;margin-top:1.5mm;letter-spacing:-.02em;}
.fact-note{display:block;font-size:7.6pt;color:#8f897b;margin-top:.5mm;}
.verdict-box{background:var(--wash);border-left:1.4mm solid var(--sea);padding:5mm 6mm;margin-bottom:6mm;}
.verdict-box.warn{border-left-color:var(--gold);}
.verdict-box.bad{border-left-color:var(--accent);}
.verdict-title{display:flex;align-items:baseline;gap:4mm;}
.verdict-title span{font-size:8.5pt;letter-spacing:.28em;color:var(--muted);}
.verdict-title strong{font-size:13pt;line-height:1.6;}
.verdict-meta{margin:2mm 0 0;font-size:8.5pt;color:var(--muted);}
.checklist{list-style:none;margin:0;padding:0;}
.checklist li{display:flex;gap:4mm;align-items:flex-start;padding:2.4mm 0;border-bottom:1px solid var(--rule);}
.checklist li:last-child{border-bottom:0;}
.checklist .check-mark{flex:0 0 6mm;text-align:center;font-weight:700;font-size:11pt;}
.checklist li.pass .check-mark{color:var(--sea);}
.checklist li.fail .check-mark{color:var(--accent);}
.checklist strong{display:block;font-size:9.8pt;}
.checklist small{display:block;color:var(--muted);font-size:8.5pt;margin-top:.4mm;}
.notes{margin:0;padding:0;list-style:none;}
.notes li{padding:2.2mm 0 2.2mm 5mm;border-bottom:1px solid var(--rule);position:relative;font-size:9.5pt;}
.notes li::before{content:"—";position:absolute;left:0;color:var(--muted);}
.notes li.fail::before{content:"!";color:var(--accent);font-weight:700;}
.notes li.warn::before{color:var(--gold);}
.actions{margin:0;padding-left:6mm;}
.actions li{margin-bottom:3.5mm;}
.actions strong{display:block;font-size:9.8pt;}
.actions span{display:block;color:var(--muted);font-size:9pt;}
.actions span.action-note{color:var(--ink);}
.fineprint{font-size:8pt;color:var(--muted);line-height:1.7;}
.empty-note{padding:8mm;border:1px dashed var(--rule);color:var(--muted);text-align:center;}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:6mm;}
.grid2.kv-small{grid-template-columns:1fr 1fr;}
.charts,.figures{margin-top:4mm;}
.plain-capabilities{display:grid;grid-template-columns:1fr 1fr;gap:4mm;}
.plain-capabilities>div,.plain-metric{padding:3mm 4mm;border:1px solid var(--rule);background:#faf8f2;}
.plain-capabilities strong,.plain-metric strong{font-size:9.5pt;color:var(--sea);}
.plain-capabilities p,.plain-metric p,.plain-risks p{margin:1mm 0;font-size:9pt;line-height:1.5;}
.plain-metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:3mm;}
.plain-metric b{display:block;font-family:var(--mono);font-size:17pt;line-height:1.3;}
.plain-metric small{display:block;font-size:7.5pt;color:var(--muted);line-height:1.4;}
.plain-bar{height:2mm;background:#e6e0d3;margin:2mm 0;}.plain-bar span{display:block;height:100%;background:var(--sea);}
.plain-risks{font-size:9pt;line-height:1.5;}.plain-risks ul{margin:0;padding-left:5mm;}.plain-risks li{margin:1mm 0;overflow-wrap:anywhere;}
.reader-sheet .sec-head{margin-bottom:4mm;}.reader-sheet h3.sub-head{margin:4mm 0 2mm;}.reader-sheet .verdict-box{margin-bottom:4mm;padding:3mm 4mm;}.reader-sheet .sheet-foot{padding-top:3mm;}
.glossary{margin:0;}.glossary>div{padding:3mm 0;border-bottom:1px solid var(--rule);break-inside:avoid;}.glossary dt{font-weight:700;color:var(--sea);}.glossary dd{margin:1mm 0 0;}
figure.figure{margin:4mm 0;break-inside:avoid;}
figure.figure svg{width:100%;height:auto;display:block;}
figure.figure img{width:100%;height:auto;display:block;border:1px solid var(--rule);}
figcaption{margin-top:1.6mm;font-size:7.8pt;color:var(--muted);letter-spacing:.05em;}
@page{size:A4;margin:15mm 14mm;}
@media print{
  html,body{background:#fff;padding:0;}
  .toolbar{display:none;}
  .sheet{width:auto;min-height:0;margin:0;padding:0;background:#fff;box-shadow:none;overflow:visible;break-after:page;}
  .sheet::before{display:none;}
  .sheet:last-of-type{break-after:auto;}
  .sheet-foot{border-top:1px solid var(--rule);}
  table.data,.facts,figure.figure,.checklist li,.verdict-box,.plain-metric,.plain-capabilities>div{break-inside:avoid;}
  a{color:inherit;text-decoration:none;}
}
"""


def render_report_html(report: dict) -> str:
    title = report["title"]
    sections = "".join([
        _reader_section(report),
        _summary_section(report),
        _dataset_section(report),
        _training_section(report),
        _model_section(report),
        _evaluation_section(report),
        _false_alarm_section(report),
        _risk_section(report),
        _evidence_section(report),
        _glossary_section(),
    ])
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{_e(title)} · {_e(report["report_id"])}</title>
<style>{_CSS}</style>
</head>
<body>
<div class="toolbar no-print">
  <div><strong>{_e(title)}</strong><br/>报告编号 {_e(report["report_id"])} · 生成于 {_e(_short_time(report["generated_at"]))}</div>
  <button type="button" id="print-btn">打印 / 另存为 PDF</button>
</div>
{_cover(report)}
{sections}
<script>
(function(){{
  var button = document.getElementById('print-btn');
  if (button) button.addEventListener('click', function(){{ window.print(); }});
  if (new URLSearchParams(window.location.search).get('print') === '1') {{
    window.addEventListener('load', function(){{ window.print(); }});
  }}
}})();
</script>
</body>
</html>
"""
