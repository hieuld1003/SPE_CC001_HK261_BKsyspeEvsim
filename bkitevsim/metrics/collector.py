"""Event-driven queue metrics over a fixed simulation-time observation window.

The four public callbacks match QueueingLogicalProcess in bkitevsim.models.queueing.
One collector instance measures one simulation replication.
"""
from __future__ import annotations

import math
from numbers import Real
from typing import Any


class MetricsCollector:
    """Accumulate state-time areas, window event counts, and observation-cohort delays.

    Args:
        observation_start: Start of the measurement window (inclusive).
        observation_end: End of the measurement window (exclusive).
        servers: Finite positive number of servers; None means M/M/infinity.

    A simulation must finish the observation-admitted cohort (drain) before
    calling result() with its default require_complete=True setting.
    """

    def __init__(
        self,
        observation_start: float,
        observation_end: float,
        servers: int | None,
    ) -> None:
        self.t0 = self._valid_time(observation_start)
        self.t1 = self._valid_time(observation_end)
        if self.t1 <= self.t0:
            raise ValueError("observation_end must be after observation_start")
        if servers is not None and (
            isinstance(servers, bool) or not isinstance(servers, int) or servers <= 0
        ):
            raise ValueError("servers must be a positive integer or None")
        self.servers = servers

        # Piecewise-constant queue and busy-server state.
        self._last_state_time = 0.0
        self._queue_length = 0
        self._busy_servers = 0
        self._queue_area = 0.0
        self._busy_area = 0.0
        self._sealed = False
        self._last_callback_time = 0.0

        # Counts are restricted to [t0, t1).
        self.offered = 0
        self.admitted = 0
        self.blocked = 0
        self.departures = 0

        # Only observation-arrival admitted jobs belong to delay averages.
        self._observed: set[str] = set()
        self._pending: dict[str, tuple[float, float | None]] = {}
        self._waiting_times: list[float] = []
        self._response_times: list[float] = []

    @staticmethod
    def _valid_time(timestamp: float) -> float:
        if isinstance(timestamp, bool) or not isinstance(timestamp, Real):
            raise ValueError("simulation timestamp must be a finite nonnegative number")
        t = float(timestamp)
        if not math.isfinite(t) or t < 0:
            raise ValueError("simulation timestamp must be a finite nonnegative number")
        return t

    def _check_callback(self, timestamp: float) -> float:
        if self._sealed:
            raise RuntimeError("collector already finalized")
        t = self._valid_time(timestamp)
        if t < self._last_callback_time:
            raise ValueError("callback timestamps must be nondecreasing")
        return t

    def _in_window(self, t: float) -> bool:
        return self.t0 <= t < self.t1

    def _integrate_to(self, t: float) -> None:
        if t < self._last_state_time:
            raise ValueError("state-change timestamps must be nondecreasing")
        start = max(self._last_state_time, self.t0)
        end = min(t, self.t1)
        if end > start:
            duration = end - start
            self._queue_area += self._queue_length * duration
            self._busy_area += self._busy_servers * duration
        self._last_state_time = t

    def on_arrival(self, job_id: str, t: float, admitted: bool) -> None:
        """Record an offered arrival and its admission decision."""
        t = self._check_callback(t)
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a nonempty string")
        if not isinstance(admitted, bool):
            raise ValueError("admitted must be a bool")
        if self._in_window(t) and job_id in self._observed:
            raise ValueError(f"duplicate observed job_id: {job_id!r}")
        self._last_callback_time = t
        if not self._in_window(t):
            return
        self._observed.add(job_id)
        self.offered += 1
        if admitted:
            self.admitted += 1
            self._pending[job_id] = (t, None)
        else:
            self.blocked += 1

    def on_service_start(self, job_id: str, t: float) -> None:
        """Record service start for an observation-arrival job."""
        t = self._check_callback(t)
        if job_id not in self._pending:
            if job_id in self._observed:
                raise ValueError(f"invalid service start for {job_id!r}")
            self._last_callback_time = t
            return  # Warm-up arrivals are excluded from delay cohorts.
        arrival, previous_start = self._pending[job_id]
        if previous_start is not None or t < arrival:
            raise ValueError(f"invalid service start for {job_id!r}")
        self._last_callback_time = t
        self._pending[job_id] = (arrival, t)

    def on_completion(self, job_id: str, t: float) -> None:
        """Count in-window departures and complete observation-arrival job delays."""
        t = self._check_callback(t)
        record = self._pending.get(job_id)
        if record is None and job_id in self._observed:
            raise ValueError(f"invalid job lifecycle for {job_id!r}")
        if record is not None:
            arrival, start = record
            if start is None or not (arrival <= start <= t):
                raise ValueError(f"invalid job lifecycle for {job_id!r}")
        self._last_callback_time = t
        if self._in_window(t):
            self.departures += 1
        if record is not None:
            del self._pending[job_id]
            self._waiting_times.append(start - arrival)
            self._response_times.append(t - arrival)

    def on_state_change(self, t: float, queue_length: int, busy_servers: int) -> None:
        """Integrate the old state, then replace it with the new snapshot."""
        t = self._check_callback(t)
        for name, value in (("queue_length", queue_length), ("busy_servers", busy_servers)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.servers is not None and busy_servers > self.servers:
            raise ValueError("busy_servers exceeds finite server capacity")
        if self.servers is None and queue_length:
            raise ValueError("infinite-server model cannot have waiting jobs")
        self._integrate_to(t)
        self._last_callback_time = t
        self._queue_length = queue_length
        self._busy_servers = busy_servers

    def result(self, *, require_complete: bool = True) -> dict[str, Any]:
        """Finalize the fixed window and produce run-level metrics.

        The default rejects missing observation-cohort completions. This detects
        a missing drain, rather than silently computing partial W and Wq means.
        """
        if require_complete and self._pending:
            raise RuntimeError(
                f"{len(self._pending)} admitted observation job(s) have not completed; "
                "run the drain phase first"
            )
        if not self._sealed:
            if self._last_state_time < self.t1:
                self._integrate_to(self.t1)
            self._sealed = True
        duration = self.t1 - self.t0
        mean_busy = self._busy_area / duration
        return {
            "Lq": self._queue_area / duration,
            "L": (self._queue_area + self._busy_area) / duration,
            "Wq": sum(self._waiting_times) / len(self._waiting_times)
            if self._waiting_times else None,
            "W": sum(self._response_times) / len(self._response_times)
            if self._response_times else None,
            "X": self.departures / duration,
            "U": mean_busy / self.servers if self.servers is not None else None,
            "Pblock": self.blocked / self.offered if self.offered else None,
            "lambda_eff": self.admitted / duration,
            "mean_busy_servers": mean_busy,
            "offered": self.offered,
            "admitted": self.admitted,
            "blocked": self.blocked,
            "departures": self.departures,
            "cohort_completed": len(self._response_times),
            "cohort_pending": len(self._pending),
            "observation_start": self.t0,
            "observation_end": self.t1,
        }
