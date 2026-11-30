"""Client-facing delivery documents built from registry evidence."""

from yolo_factory.reports.delivery import (
    DeliveryReportError,
    build_delivery_report,
    build_report_package,
    content_disposition,
    summarize_report,
)
from yolo_factory.reports.document import render_report_html

__all__ = [
    "DeliveryReportError",
    "build_delivery_report",
    "build_report_package",
    "content_disposition",
    "render_report_html",
    "summarize_report",
]
