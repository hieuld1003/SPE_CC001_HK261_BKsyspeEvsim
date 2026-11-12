"""Generic FCFS queue/server lifecycle for discrete-event simulations."""
from __future__ import annotations

from collections import deque
import math
from numbers import Real
from typing import Callable, Deque, Dict, Optional, Set

from bkitevsim.core.event import Event
from bkitevsim.core.logical_process import BkSysLogicalProcess


class QueueingLogicalProcess(BkSysLogicalProcess):
    """Process arrivals and service completions using FCFS scheduling.

    The dispatcher owns the event loop. This LP only updates queue/server state
    and schedules service-completion events through ``send_event``.
    """

    ARRIVAL = "ARRIVAL"
    SERVICE_COMPLETE = "SERVICE_COMPLETE"

    def __init__(
        self,
        lp_id: int,
        service_time_sampler: Callable[[str], float],
        servers: Optional[int] = 1,
        capacity: Optional[int] = None,
        on_arrival: Optional[Callable[[str, float, bool], None]] = None,
        on_service_start: Optional[Callable[[str, float], None]] = None,
        on_completion: Optional[Callable[[str, float], None]] = None,
        on_state_change: Optional[Callable[[float, int, int], None]] = None,
    ):
        super().__init__(lp_id)
        if servers is not None and (
            isinstance(servers, bool) or not isinstance(servers, int) or servers <= 0
        ):
            raise ValueError("servers must be a positive integer or None")
        if capacity is not None and (
            isinstance(capacity, bool)
            or not isinstance(capacity, int)
            or capacity <= 0
        ):
            raise ValueError("capacity must be a positive integer or None")
        if servers is not None and capacity is not None and capacity < servers:
            raise ValueError("capacity must be at least servers")
        if not callable(service_time_sampler):
            raise TypeError("service_time_sampler must be callable")

        self.servers = servers
        self.capacity = capacity
        self.service_time_sampler = service_time_sampler
        self.on_arrival = on_arrival
        self.on_service_start = on_service_start
        self.on_completion = on_completion
        self.on_state_change = on_state_change
        self._waiting_jobs: Deque[str] = deque()
        self._in_service: Dict[str, float] = {}
        self._seen_job_ids: Set[str] = set()

    @property
    def queue_length(self) -> int:
        return len(self._waiting_jobs)

    @property
    def busy_servers(self) -> int:
        return len(self._in_service)

    @property
    def system_size(self) -> int:
        return self.queue_length + self.busy_servers

    def initialize(self) -> None:
        if self.on_state_change:
            self.on_state_change(0.0, self.queue_length, self.busy_servers)

    def handle_event(self, event: Event) -> None:
        previous_state = (self.queue_length, self.busy_servers)

        if event.event_type == self.ARRIVAL:
            self._handle_arrival(event)
        elif event.event_type == self.SERVICE_COMPLETE:
            self._handle_service_complete(event)
        else:
            raise ValueError(f"Unsupported queueing event type: {event.event_type}")

        current_state = (self.queue_length, self.busy_servers)
        if current_state != previous_state and self.on_state_change:
            self.on_state_change(event.timestamp, *current_state)

    def _handle_arrival(self, event: Event) -> None:
        job_id = self._get_job_id(event)
        if job_id in self._seen_job_ids:
            raise ValueError(f"Duplicate arrival for job_id {job_id!r}")
        self._seen_job_ids.add(job_id)

        admitted = self.capacity is None or self.system_size < self.capacity
        if self.on_arrival:
            self.on_arrival(job_id, event.timestamp, admitted)

        if admitted:
            self._waiting_jobs.append(job_id)
            self._start_waiting_jobs(event.timestamp)

    def _handle_service_complete(self, event: Event) -> None:
        job_id = self._get_job_id(event)
        if job_id not in self._in_service:
            raise ValueError(f"Completion for job not in service: {job_id!r}")
        if event.timestamp != self._in_service[job_id]:
            raise ValueError(
                f"Service completion for job {job_id!r} must occur at "
                f"{self._in_service[job_id]}"
            )

        del self._in_service[job_id]
        if self.on_completion:
            self.on_completion(job_id, event.timestamp)
        self._start_waiting_jobs(event.timestamp)

    def _start_waiting_jobs(self, timestamp: float) -> None:
        while self._waiting_jobs and (
            self.servers is None or self.busy_servers < self.servers
        ):
            job_id = self._waiting_jobs[0]
            service_duration = self.service_time_sampler(job_id)
            if (
                isinstance(service_duration, bool)
                or not isinstance(service_duration, Real)
                or not math.isfinite(service_duration)
                or service_duration <= 0
            ):
                raise ValueError("service duration must be positive and finite")

            completion_time = timestamp + float(service_duration)
            if not math.isfinite(completion_time):
                raise ValueError("service completion timestamp must be finite")
            self.send_event(
                Event(
                    timestamp=completion_time,
                    sender_id=self.lp_id,
                    receiver_id=self.lp_id,
                    event_type=self.SERVICE_COMPLETE,
                    payload={"job_id": job_id},
                )
            )
            self._waiting_jobs.popleft()
            self._in_service[job_id] = completion_time
            if self.on_service_start:
                self.on_service_start(job_id, timestamp)

    @staticmethod
    def _get_job_id(event: Event) -> str:
        payload = event.payload
        if not isinstance(payload, dict):
            raise ValueError(f"{event.event_type} payload must contain job_id")
        job_id = payload.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            raise ValueError(f"{event.event_type} payload must contain a non-empty job_id")
        return job_id
