"""Structured results and trace records for single-server simulations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TraceRecord:
    timestamp: float
    event_type: str
    job_id: str
    admitted: bool | None = None


@dataclass(frozen=True)
class QueueRunResult:
    lambda_rate: float
    mu: float
    end_time: float
    seed: int
    servers: int | None
    capacity: int | None
    offered_jobs: int
    admitted_jobs: int
    blocked_jobs: int
    started_jobs: int
    completed_jobs: int
    waiting_jobs_at_end: int
    busy_servers_at_end: int
    max_busy_servers: int
    dispatcher_events_processed: int
    final_dispatcher_time: float
    trace: tuple[TraceRecord, ...]


@dataclass(frozen=True)
class MM1RunResult(QueueRunResult):
    """M/M/1 result with the existing public fields."""


@dataclass(frozen=True)
class MM1KRunResult(MM1RunResult):
    """M/M/1/K result; blocking_probability is a finite-run estimate."""

    k: int
    blocking_probability: float | None


@dataclass(frozen=True)
class MMInfinityRunResult(QueueRunResult):
    """M/M/infinity result; max_busy_servers is the observed peak."""


def format_trace(record: TraceRecord) -> str:
    """Format one queue lifecycle record for CLI output."""
    line = f"[t={record.timestamp:.6f}] {record.event_type:<16} job={record.job_id}"
    if record.admitted is not None:
        line += f" admitted={record.admitted}"
    return line


@dataclass(frozen=True)
class QueueObservationResult:
    """Full-cohort measurements plus whole-run diagnostics after drain."""

    run: QueueRunResult
    metrics: dict
    arrival_seed: int
    service_seed: int
