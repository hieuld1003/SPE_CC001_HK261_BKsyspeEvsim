"""Coroutine service adapter for the shared queue lifecycle and client notifications."""
from __future__ import annotations

import math

from bkitevsim.core import BkSysCoLogicalProcess, Event
from bkitevsim.models import QueueingLogicalProcess


class QueueServiceLP(BkSysCoLogicalProcess):
    """Own a queue LP at the same ID and forward its terminal outcomes to clients.

    Queue callbacks remain available for observers. The adapter wraps arrival
    and completion hooks and routes queue self-events through the coroutine DES
    loop. Construct a fresh, unused queue for each adapter/replication.
    """

    def __init__(self, lp_id: int, queue: QueueingLogicalProcess,
                 transmission_delay: float = 0.001):
        super().__init__(lp_id)
        if not isinstance(queue, QueueingLogicalProcess) or queue.lp_id != lp_id:
            raise ValueError("queue must be a QueueingLogicalProcess with the adapter LP ID")
        if not math.isfinite(transmission_delay) or transmission_delay <= 0:
            raise ValueError("transmission_delay must be finite and positive")
        self.queue = queue
        self.transmission_delay = transmission_delay
        self.clients = {}
        self._arrival_hook = queue.on_arrival
        self._completion_hook = queue.on_completion
        queue.on_arrival = self._on_arrival
        queue.on_completion = self._on_completion
        queue.send_event = self._schedule_completion

    async def coroutine_run(self) -> None:
        self.queue.initialize()
        await self.wait_until(self._event_loop.end_time)

    def _schedule_completion(self, event: Event) -> None:
        self.send_event(Event(event.timestamp, self.lp_id, self.lp_id,
                              "SERVICE_DONE", event.payload))

    def handle_event(self, event: Event) -> None:
        if event.receiver_id != self.lp_id:
            raise ValueError("service event addressed to another LP")
        self.queue.set_local_virt_time(event.timestamp)
        if event.event_type in ("REQUEST", "APP_DATA"):
            payload = event.payload
            if not isinstance(payload, dict):
                raise ValueError("request payload must contain request_id")
            request_id = payload.get("request_id")
            if (isinstance(request_id, bool) or not isinstance(request_id, (str, int))
                    or request_id == ""):
                raise ValueError("request_id must be a nonempty string or integer")
            job_id = f"{event.sender_id}:{request_id!r}"
            if job_id in self.clients:
                raise ValueError("duplicate pending client request")
            self.clients[job_id] = (event.sender_id, request_id)
            self.queue.handle_event(Event(event.timestamp, event.sender_id, self.lp_id,
                                          self.queue.ARRIVAL, {"job_id": job_id}))
        elif event.event_type == "SERVICE_DONE":
            self.queue.handle_event(Event(event.timestamp, self.lp_id, self.lp_id,
                                          self.queue.SERVICE_COMPLETE, event.payload))
        else:
            super().handle_event(event)

    def _notify(self, job_id: str, timestamp: float, outcome: str) -> None:
        client_id, request_id = self.clients.pop(job_id)
        self.send_event(Event(
            timestamp + self.transmission_delay, self.lp_id, client_id, outcome,
            {"request_id": request_id, "job_id": job_id, "service_timestamp": timestamp,
             "result": job_id} if outcome == "RESULT" else
            {"request_id": request_id, "job_id": job_id, "service_timestamp": timestamp,
             "reason": "capacity full"},
        ))

    def _on_arrival(self, job_id: str, timestamp: float, admitted: bool) -> None:
        if self._arrival_hook is not None:
            self._arrival_hook(job_id, timestamp, admitted)
        if not admitted:
            self._notify(job_id, timestamp, "REJECTED")

    def _on_completion(self, job_id: str, timestamp: float) -> None:
        if self._completion_hook is not None:
            self._completion_hook(job_id, timestamp)
        self._notify(job_id, timestamp, "RESULT")
