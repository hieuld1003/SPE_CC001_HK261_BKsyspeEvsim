"""Run a standalone request/ACK scenario on the coroutine DES event loop.

Usage:
    python -m scenarios.async_task_demo
    python -m scenarios.async_task_demo --trace
"""
from __future__ import annotations

import argparse
from typing import Sequence

from bkitevsim.coordination import AsyncTaskScheduler, RequestRecord, RequestState
from bkitevsim.core import BkSysCoEventLoop, BkSysCoLogicalProcess, Event


REQUEST_IDS = ("A", "B", "C", "D")
ACK_DELAYS = {"A": 1.2, "B": 0.2, "D": 3.0}
TIMEOUT = 2.0
END_TIME = 4.0


class RequesterLP(BkSysCoLogicalProcess):
    """Send requests and collect their terminal states in completion order."""

    def __init__(self, lp_id: int, receiver_id: int, trace: list[str]):
        super().__init__(lp_id)
        self.receiver_id = receiver_id
        self.trace = trace
        self.scheduler: AsyncTaskScheduler | None = None
        self.completed_order: list[RequestRecord] | None = None

    def handle_event(self, event: Event) -> None:
        if self.scheduler is not None and event.event_type in (
            self.scheduler.ACK_TYPE, self.scheduler.TIMEOUT_TYPE,
        ):
            request_id = event.payload["request_id"]
            before = self.scheduler.requests[request_id].state
            handled = self.scheduler.handle_event(event)
            after = self.scheduler.requests[request_id].state
            if handled:
                effect = after.value if after != before else "ignored"
                self.trace.append(
                    f"t={event.timestamp:.3f} {event.event_type} "
                    f"request_id={request_id} outcome={effect}"
                )
                return
        super().handle_event(event)

    async def coroutine_run(self) -> None:
        self.scheduler = AsyncTaskScheduler(
            self._event_loop,
            owner_lp_id=self.lp_id,
            receiver_lp_id=self.receiver_id,
            timeout=TIMEOUT,
            transmission_delay=0.001,
        )
        for request_id in REQUEST_IDS:
            self.scheduler.send_request(request_id, f"payload:{request_id}")
            self.trace.append(
                f"t={self._event_loop.current_time:.3f} SEND request_id={request_id}"
            )
        self.completed_order = await self.scheduler.collect(self, REQUEST_IDS)


class ResponderLP(BkSysCoLogicalProcess):
    """Acknowledge A and B, omit C, and acknowledge D after its deadline."""

    def __init__(self, lp_id: int, requester_id: int, trace: list[str]):
        super().__init__(lp_id)
        self.requester_id = requester_id
        self.trace = trace

    def handle_event(self, event: Event) -> None:
        if event.event_type != AsyncTaskScheduler.DATA_TYPE:
            super().handle_event(event)
            return
        request_id = event.payload["request_id"]
        self.trace.append(
            f"t={event.timestamp:.3f} APP_DATA request_id={request_id}"
        )
        if request_id not in ACK_DELAYS:
            return
        self.send_event(Event(
            timestamp=event.timestamp + ACK_DELAYS[request_id],
            sender_id=self.lp_id,
            receiver_id=self.requester_id,
            event_type=AsyncTaskScheduler.ACK_TYPE,
            payload={"request_id": request_id, "result": f"ack:{request_id}"},
        ))

    async def coroutine_run(self) -> None:
        # Keep the receiver registered until the late ACK has been delivered.
        await self.wait_until(self._event_loop.end_time)


def run_demo() -> tuple[list[RequestRecord], list[str], dict]:
    """Run a deterministic scenario without network access or wall-clock waits."""
    trace: list[str] = []
    event_loop = BkSysCoEventLoop(end_time=END_TIME)
    requester = RequesterLP(10, 20, trace)
    responder = ResponderLP(20, 10, trace)
    requester.set_event_loop(event_loop)
    responder.set_event_loop(event_loop)
    event_loop.register_lp(requester)
    event_loop.register_lp(responder)
    stats = event_loop.run(max_iterations=200)
    if requester.completed_order is None:
        raise RuntimeError("Requester did not complete request collection")
    return requester.completed_order, trace, stats


def format_result(records: list[RequestRecord], stats: dict, trace: list[str],
                  *, include_trace: bool = False) -> str:
    """Format the request states and optional chronological event trace."""
    lines = [
        "AsyncTaskScheduler demo",
        f"Configuration: timeout={TIMEOUT} end_time={END_TIME} "
        f"requests={len(REQUEST_IDS)}",
        "Completion order:",
    ]
    for record in records:
        result = f" result={record.result}" if record.state == RequestState.COMPLETED else ""
        lines.append(
            f"  request_id={record.request_id} state={record.state.value} "
            f"ended_at={record.ended_time:.3f}{result}"
        )
    completed = sum(r.state == RequestState.COMPLETED for r in records)
    timed_out = sum(r.state == RequestState.TIMED_OUT for r in records)
    lines.extend([
        "Run summary:",
        f"  completed={completed} timed_out={timed_out}",
        f"  events_processed={stats['events_processed']}",
    ])
    if include_trace:
        lines.append("Event trace:")
        lines.extend(f"  {item}" for item in trace)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the demo and optionally print its event trace."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trace", action="store_true", help="print event trace")
    args = parser.parse_args(argv)
    records, trace, stats = run_demo()
    print(format_result(records, stats, trace, include_trace=args.trace))


if __name__ == "__main__":
    main()
