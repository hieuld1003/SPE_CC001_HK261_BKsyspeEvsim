"""Request coordination using BkitEvsim events and simulation-time deadlines.

This component schedules APP_DATA (or REQUEST) and REQUEST_TIMEOUT events. It
handles APP_ACK, queue RESULT, and queue REJECTED notifications through its
owning coroutine Logical Process's ``handle_event`` method.
It does not create a second simulation event loop or use wall-clock timeouts.

Integration contract for the owning BkSysCoLogicalProcess:

* Call ``send_request`` from ``coroutine_run`` (inside an asyncio loop).
* Forward received events to ``handle_event`` before the default LP handler.
* Await ``collect(self, request_ids)`` to coordinate request-level tasks while
  the framework advances simulation time using its registered LP waits.
* The receiver must echo ``request_id`` in response payloads.

Every terminal request state is recorded once. Requests at their deadline are
already expired, independently of equal-timestamp event insertion order.
"""
from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Hashable, Iterable

from bkitevsim.core import BkSysCoEventLoop, BkSysCoLogicalProcess, BkSysFuture, Event


class RequestState(str, Enum):
    PENDING = "PENDING"
    COMPLETED = "COMPLETED"
    REJECTED = "REJECTED"
    TIMED_OUT = "TIMED_OUT"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


class SimulationTimeoutError(TimeoutError):
    """A request exceeded its deadline on the virtual simulation clock."""


class SimulationRejectedError(Exception):
    """The service node rejected a request at its capacity boundary."""


@dataclass
class RequestRecord:
    request_id: Hashable
    future: BkSysFuture
    sent_time: float
    deadline: float
    state: RequestState = RequestState.PENDING
    ended_time: float | None = None
    result: Any = None
    error: BaseException | None = None


class AsyncTaskScheduler:
    """Coordinate request Futures through the existing coroutine DES event loop.

    ``owner_lp_id`` is the ID of the registered sender LP. Its ``handle_event``
    must forward received events to this object before its default handler.
    The sender LP must use ``collect`` to keep its registered LP waiting state
    consistent while request-level asyncio Tasks are awaiting Futures.
    """

    DATA_TYPE = "APP_DATA"
    ACK_TYPE = "APP_ACK"
    RESULT_TYPE = "RESULT"
    REJECT_TYPE = "REJECTED"
    TIMEOUT_TYPE = "REQUEST_TIMEOUT"
    STATE_TYPE = "REQUEST_STATE_CHANGED"

    def __init__(
        self,
        event_loop: BkSysCoEventLoop,
        owner_lp_id: int,
        receiver_lp_id: int,
        *,
        timeout: float = 10.0,
        transmission_delay: float = 0.001,
        request_event_type: str = "APP_DATA",
    ) -> None:
        if not isinstance(event_loop, BkSysCoEventLoop):
            raise TypeError("event_loop must be a BkSysCoEventLoop")
        if not all(isinstance(lp_id, int) and not isinstance(lp_id, bool) and lp_id >= 0
                   for lp_id in (owner_lp_id, receiver_lp_id)):
            raise ValueError("LP IDs must be nonnegative integers")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        if not math.isfinite(transmission_delay) or transmission_delay <= 0:
            raise ValueError("transmission_delay must be positive and finite")
        if request_event_type not in (self.DATA_TYPE, "REQUEST"):
            raise ValueError("request_event_type must be APP_DATA or REQUEST")
        self.request_event_type = request_event_type
        self.event_loop = event_loop
        self.owner_lp_id = owner_lp_id
        self.receiver_lp_id = receiver_lp_id
        self.timeout = float(timeout)
        self.transmission_delay = float(transmission_delay)
        self.requests: dict[Hashable, RequestRecord] = {}

    def send_request(self, request_id: Hashable, data: Any) -> BkSysFuture:
        """Send a request and schedule its virtual-time deadline."""
        asyncio.get_running_loop()  # Future must belong to the active asyncio run.
        if not isinstance(request_id, (str, int)) or isinstance(request_id, bool):
            raise ValueError("request_id must be a string or integer")
        if isinstance(request_id, str) and not request_id:
            raise ValueError("request_id must not be empty")
        if request_id in self.requests:
            raise ValueError(f"Duplicate request_id: {request_id!r}")

        sent_time = self.event_loop.current_time
        deadline = sent_time + self.timeout
        future = self.event_loop.create_future()
        self.requests[request_id] = RequestRecord(
            request_id=request_id,
            future=future,
            sent_time=sent_time,
            deadline=deadline,
        )
        self.event_loop.schedule_event(Event(
            timestamp=sent_time + self.transmission_delay,
            sender_id=self.owner_lp_id,
            receiver_id=self.receiver_lp_id,
            event_type=self.request_event_type,
            payload={"request_id": request_id, "data": data},
        ))
        self.event_loop.schedule_event(Event(
            timestamp=deadline,
            sender_id=self.owner_lp_id,
            receiver_id=self.owner_lp_id,
            event_type=self.TIMEOUT_TYPE,
            payload={"request_id": request_id},
        ))
        return future

    def handle_event(self, event: Event) -> bool:
        """Consume a sender-targeted response or timeout; return True if handled.

        Unrecognized/duplicate responses do not change terminal requests.
        Response sender is checked before resolving a pending request.
        """
        if event.receiver_id != self.owner_lp_id:
            return False
        if event.event_type == self.STATE_TYPE:
            return event.sender_id == self.owner_lp_id
        if event.event_type not in (self.ACK_TYPE, self.RESULT_TYPE, self.REJECT_TYPE, self.TIMEOUT_TYPE):
            return False
        payload = event.payload
        if not isinstance(payload, dict) or "request_id" not in payload:
            return False
        request_id = payload["request_id"]
        try:
            record = self.requests.get(request_id)
        except TypeError:  # unhashable incoming ID
            return False
        if record is None or record.state != RequestState.PENDING:
            return True
        if event.event_type in (self.ACK_TYPE, self.RESULT_TYPE, self.REJECT_TYPE):
            if event.sender_id != self.receiver_lp_id:
                return False
            if event.timestamp < record.sent_time:
                return False
            if event.timestamp >= record.deadline:
                self._transition(record, RequestState.TIMED_OUT, record.deadline)
            elif event.event_type == self.REJECT_TYPE:
                self._transition(record, RequestState.REJECTED, event.timestamp,
                                 error=SimulationRejectedError(str(payload.get("reason", "capacity full"))))
            else:
                self._transition(record, RequestState.COMPLETED, event.timestamp,
                                 result=payload.get("result"))
        elif event.timestamp >= record.deadline:
            self._transition(record, RequestState.TIMED_OUT, record.deadline)
        return True

    def cancel(self, request_id: Hashable) -> bool:
        """Cancel an outstanding simulated request. Terminal states are immutable."""
        record = self.requests[request_id]
        changed = self._transition(record, RequestState.CANCELLED,
                                   self.event_loop.current_time)
        if changed:
            self._wake_collection(request_id)
        return changed

    def fail(self, request_id: Hashable, error: BaseException) -> bool:
        """Record a request failure and propagate it through its Future."""
        if not isinstance(error, Exception):
            raise TypeError("error must be an Exception instance")
        record = self.requests[request_id]
        changed = self._transition(record, RequestState.FAILED,
                                   self.event_loop.current_time, error=error)
        if changed:
            self._wake_collection(request_id)
        return changed

    def _wake_collection(self, request_id: Hashable) -> None:
        # A local state change has no receiver ACK to wake the LP's DES wait.
        self.event_loop.schedule_event(Event(
            self.event_loop.current_time, self.owner_lp_id, self.owner_lp_id,
            self.STATE_TYPE, {"request_id": request_id},
        ))

    def _transition(
        self,
        record: RequestRecord,
        state: RequestState,
        ended_time: float,
        *,
        result: Any = None,
        error: Exception | None = None,
    ) -> bool:
        if record.state != RequestState.PENDING:
            return False
        record.state = state
        record.ended_time = ended_time
        record.result = result
        record.error = error
        if state == RequestState.COMPLETED:
            record.future.set_result(result)
        elif state == RequestState.TIMED_OUT:
            exc = SimulationTimeoutError(
                f"Request {record.request_id!r} expired at simulation time {record.deadline}"
            )
            record.error = exc
            record.future.set_exception(exc)
        elif state in (RequestState.FAILED, RequestState.REJECTED):
            record.future.set_exception(error or RuntimeError("Request failed"))
        elif state == RequestState.CANCELLED:
            record.future.cancel()
        return True

    @staticmethod
    async def _await_request(record: RequestRecord) -> RequestRecord:
        """Consume Future completion, cancellation, or failure as a record."""
        try:
            await asyncio.shield(record.future)
        except asyncio.CancelledError:
            if not record.future.cancelled():
                raise
        except Exception:
            pass
        return record

    async def _drive_lp_waits(
        self, owner_lp: BkSysCoLogicalProcess, records: list[RequestRecord]
    ) -> None:
        """Register LP event waits so that virtual time can advance.

        The framework advances time only when LPs have WAITING_EVENT/WAITING_TIME
        status. This driver is the bridge between request Futures and those
        registered waits, without relying on private framework attributes.
        """
        while any(record.state == RequestState.PENDING for record in records):
            await owner_lp.wait_for_multiple([
                self.ACK_TYPE, self.RESULT_TYPE, self.REJECT_TYPE,
                self.TIMEOUT_TYPE, self.STATE_TYPE,
            ])

    async def collect(
        self,
        owner_lp: BkSysCoLogicalProcess,
        request_ids: Iterable[Hashable],
    ) -> list[RequestRecord]:
        """Return records in completion order using TaskGroup and as_completed.

        Call from the registered owner's ``coroutine_run`` after send_request.
        Request failures and timeouts are returned as states; they do not
        cancel unrelated requests in the TaskGroup.
        """
        if owner_lp.lp_id != self.owner_lp_id or owner_lp._event_loop is not self.event_loop:
            raise ValueError("owner_lp must be the registered LP for this scheduler")
        ids = list(request_ids)
        if len(ids) != len(set(ids)):
            raise ValueError("Repeated request_id in collection")
        records = [self.requests[req_id] for req_id in ids]
        if not records:
            return []
        completed: list[RequestRecord] = []
        async with asyncio.TaskGroup() as group:
            waiters = [group.create_task(self._await_request(rec)) for rec in records]
            driver = group.create_task(self._drive_lp_waits(owner_lp, records))
            try:
                for task in asyncio.as_completed(waiters):
                    completed.append(await task)
            finally:
                driver.cancel()
                await asyncio.gather(driver, return_exceptions=True)
        return completed
