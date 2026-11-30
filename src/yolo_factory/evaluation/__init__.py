"""Model evaluation jobs: confidence-threshold recommendation and false-alarm tests.

Both features were identified in the Wulabel survey (docs/reviews/
2026-11-30-wulabel-survey.md) as the two P0 data-quality gaps.  They share one
background-job surface so the compute lane, progress reporting and lifecycle
handling exist only once.
"""

from yolo_factory.evaluation.false_alarm import analyze_alarms, iter_result_items
from yolo_factory.evaluation.thresholds import build_threshold_recommendation

__all__ = ["analyze_alarms", "build_threshold_recommendation", "iter_result_items"]
