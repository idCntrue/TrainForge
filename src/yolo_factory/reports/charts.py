"""Tiny dependency-free SVG charts for the delivery report.

The report is printed and archived, so charts must be vector, self-contained
and readable in greyscale.  These helpers emit plain SVG strings; colours come
from the caller (the report palette), and every label is escaped here.
"""

from __future__ import annotations

from html import escape
from math import ceil, floor
from typing import Iterable, Sequence

Number = float | int
Point = tuple[float, float]


def format_value(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    if value == int(value) and abs(value) < 1_000_000:
        return f"{int(value)}"
    return f"{value:.{digits}f}"


def _nice_step(span: float, target_ticks: int) -> float:
    if span <= 0:
        return 1.0
    raw = span / max(target_ticks, 1)
    magnitude = 10 ** floor(_log10(raw))
    for multiplier in (1, 2, 2.5, 5, 10):
        if raw <= magnitude * multiplier:
            return magnitude * multiplier
    return magnitude * 10


def _log10(value: float) -> float:
    # math.log10 refuses zero/negatives; the caller only passes positive spans.
    from math import log10

    return log10(value)


def _domain(values: Iterable[float], *, pad: float = 0.05) -> tuple[float, float]:
    finite = [value for value in values if value is not None]
    if not finite:
        return 0.0, 1.0
    low, high = min(finite), max(finite)
    if low == high:
        delta = abs(low) * 0.1 or 1.0
        return low - delta, high + delta
    span = high - low
    return low - span * pad, high + span * pad


def line_chart(
    series: Sequence[dict],
    *,
    width: int = 720,
    height: int = 260,
    y_min: float | None = None,
    y_max: float | None = None,
    y_digits: int = 2,
    x_label: str = "epoch",
    y_label: str = "",
    x_ticks: int = 5,
    y_ticks: int = 4,
    title: str = "",
) -> str:
    """Multi-series line chart.

    ``series`` items are ``{"name": str, "color": str, "points": [(x, y), ...]}``
    with optional ``dashed: True``.  Missing y values are allowed and simply
    break the line.
    """
    padding_left = 44
    padding_right = 14
    padding_top = 34 if title else 18
    padding_bottom = 30
    plot_w = max(width - padding_left - padding_right, 10)
    plot_h = max(height - padding_top - padding_bottom, 10)

    xs = [x for item in series for x, y in item["points"] if y is not None]
    ys = [y for item in series for x, y in item["points"] if y is not None]
    x_low, x_high = _domain(xs, pad=0.02)
    if y_min is None or y_max is None:
        auto_low, auto_high = _domain(ys, pad=0.08)
        y_low = auto_low if y_min is None else y_min
        y_high = auto_high if y_max is None else y_max
    else:
        y_low, y_high = y_min, y_max

    def sx(value: float) -> float:
        if x_high == x_low:
            return padding_left + plot_w / 2
        return padding_left + (value - x_low) / (x_high - x_low) * plot_w

    def sy(value: float) -> float:
        if y_high == y_low:
            return padding_top + plot_h / 2
        return padding_top + (1 - (value - y_low) / (y_high - y_low)) * plot_h

    parts: list[str] = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'xmlns="http://www.w3.org/2000/svg" font-family="inherit">'
    ]
    if title:
        parts.append(
            f'<text x="{padding_left}" y="16" font-size="11" font-weight="600" '
            f'fill="#3b3833">{escape(title)}</text>'
        )

    # Horizontal grid lines and y labels.
    step = _nice_step(y_high - y_low, y_ticks)
    tick = ceil(y_low / step) * step
    while tick <= y_high + step * 1e-6:
        y = sy(tick)
        parts.append(
            f'<line x1="{padding_left}" y1="{y:.1f}" x2="{padding_left + plot_w}" '
            f'y2="{y:.1f}" stroke="#e6e1d6" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{padding_left - 6}" y="{y + 3.5:.1f}" font-size="9.5" '
            f'text-anchor="end" fill="#8a857a">{format_value(tick, y_digits)}</text>'
        )
        tick += step

    # Vertical ticks (x labels only).
    x_step = _nice_step(x_high - x_low, x_ticks)
    x_tick = ceil(x_low / x_step) * x_step if x_step else x_low
    while x_tick <= x_high + x_step * 1e-6:
        x = sx(x_tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{padding_top + plot_h}" x2="{x:.1f}" '
            f'y2="{padding_top + plot_h + 4}" stroke="#b9b3a6" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{padding_top + plot_h + 16}" font-size="9.5" '
            f'text-anchor="middle" fill="#8a857a">{format_value(x_tick)}</text>'
        )
        x_tick += x_step

    parts.append(
        f'<line x1="{padding_left}" y1="{padding_top + plot_h}" '
        f'x2="{padding_left + plot_w}" y2="{padding_top + plot_h}" '
        f'stroke="#9a9488" stroke-width="1"/>'
    )
    if y_label:
        parts.append(
            f'<text x="{padding_left - 6}" y="{padding_top - 6}" font-size="9" '
            f'text-anchor="end" fill="#8a857a">{escape(y_label)}</text>'
        )
    if x_label:
        parts.append(
            f'<text x="{padding_left + plot_w}" y="{padding_top + plot_h + 27}" '
            f'font-size="9" text-anchor="end" fill="#8a857a">{escape(x_label)}</text>'
        )

    for item in series:
        color = item.get("color", "#245c4f")
        dash = ' stroke-dasharray="5 3"' if item.get("dashed") else ""
        segments: list[list[str]] = [[]]
        for x, y in item["points"]:
            if y is None:
                if segments[-1]:
                    segments.append([])
                continue
            segments[-1].append(f"{sx(x):.1f},{sy(y):.1f}")
        for segment in segments:
            if len(segment) < 2:
                if len(segment) == 1:
                    cx, cy = segment[0].split(",")
                    parts.append(
                        f'<circle cx="{cx}" cy="{cy}" r="1.6" fill="{color}"/>'
                    )
                continue
            parts.append(
                f'<polyline points="{" ".join(segment)}" fill="none" stroke="{color}" '
                f'stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"{dash}/>'
            )

    if len(series) > 1 or title == "":
        legend_x = padding_left
        for item in series:
            color = item.get("color", "#245c4f")
            parts.append(
                f'<line x1="{legend_x}" y1="{padding_top - 8}" x2="{legend_x + 14}" '
                f'y2="{padding_top - 8}" stroke="{color}" stroke-width="2"/>'
            )
            parts.append(
                f'<text x="{legend_x + 19}" y="{padding_top - 4.5}" font-size="9.5" '
                f'fill="#5c574d">{escape(str(item.get("name", "")))}</text>'
            )
            legend_x += 24 + 9 * len(str(item.get("name", "")))

    parts.append("</svg>")
    return "".join(parts)


def stacked_bars(
    rows: Sequence[tuple[str, Sequence[Number]]],
    series: Sequence[tuple[str, str]],
    *,
    width: int = 720,
    row_height: int = 22,
    label_width: int = 190,
    title: str = "",
    value_digits: int = 0,
) -> str:
    """Horizontal stacked bars: one row per class, one segment per split."""
    top = 32 if title else 12
    bottom = 26
    height = top + row_height * len(rows) + bottom
    chart_w = max(width - label_width - 8, 10)
    totals = [sum(values) for _, values in rows]
    max_total = max(totals, default=0) or 1

    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'xmlns="http://www.w3.org/2000/svg" font-family="inherit">'
    ]
    if title:
        parts.append(
            f'<text x="0" y="14" font-size="11" font-weight="600" fill="#3b3833">'
            f"{escape(title)}</text>"
        )

    for index, (label, values) in enumerate(rows):
        y = top + index * row_height
        parts.append(
            f'<text x="{label_width - 8}" y="{y + row_height / 2 + 3.5}" font-size="9.5" '
            f'text-anchor="end" fill="#3b3833">{escape(label)}</text>'
        )
        offset = 0.0
        for (name, color), value in zip(series, values):
            if not value:
                continue
            segment_w = value / max_total * chart_w
            parts.append(
                f'<rect x="{label_width + offset:.1f}" y="{y + 4}" width="{segment_w:.1f}" '
                f'height="{row_height - 8}" fill="{color}"><title>{escape(name)}: '
                f"{format_value(value, value_digits)}</title></rect>"
            )
            offset += segment_w
        parts.append(
            f'<text x="{label_width + offset + 6:.1f}" y="{y + row_height / 2 + 3.5}" '
            f'font-size="9" fill="#8a857a">{format_value(sum(values), value_digits)}</text>'
        )

    legend_x = label_width
    for name, color in series:
        parts.append(
            f'<rect x="{legend_x}" y="{height - 16}" width="9" height="9" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{legend_x + 13}" y="{height - 8}" font-size="9.5" fill="#5c574d">'
            f"{escape(name)}</text>"
        )
        legend_x += 24 + 10 * len(name)
    parts.append("</svg>")
    return "".join(parts)
