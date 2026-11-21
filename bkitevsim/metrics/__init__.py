"""Performance-measurement and analysis components for the queueing DES."""

from .analysis import (
    METRIC_NAMES,
    SCENARIOS,
    SCENARIOS_BY_ID,
    QueueScenario,
    confidence_intervals,
    little_law_gaps,
    student_t_critical_95,
    summarize_replications,
    theoretical_metrics,
)
from .collector import MetricsCollector

__all__ = [
    "MetricsCollector",
    "QueueScenario",
    "SCENARIOS",
    "SCENARIOS_BY_ID",
    "METRIC_NAMES",
    "student_t_critical_95",
    "theoretical_metrics",
    "confidence_intervals",
    "little_law_gaps",
    "summarize_replications",
]
