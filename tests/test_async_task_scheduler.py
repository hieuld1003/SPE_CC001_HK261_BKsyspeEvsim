"""Independent and real-loop tests for the Dev 4 AsyncTaskScheduler."""
from __future__ import annotations

import asyncio
import unittest

from bkitevsim.core import BkSysCoEventLoop, BkSysCoLogicalProcess, Event
from bkitevsim.coordination import (
    AsyncTaskScheduler, RequestState, SimulationTimeoutError,
)


class _ReceiverLP(BkSysCoLogicalProcess):
    def __init__(self, lp_id: int, sender_id: int, *, delays=None, duplicates=None,
                 ignore=None):
        super().__init__(lp_id)
        self.sender_id = sender_id
        self.delays = delays or {}
        self.duplicates = set(duplicates or ())
        self.ignore = set(ignore or ())
        self.received = []

    async def coroutine_run(self):
        # Real LP wait ensures BkSysCoEventLoop remains event-driven.
        await self.wait_until(self._event_loop.end_time)

    def handle_event(self, event):
        if event.event_type != "APP_DATA":
            return
        rid = event.payload["request_id"]
        self.received.append((rid, event.timestamp))
        if rid in self.ignore:
            return
        # The ACK is a new scheduled event on the same simulation clock.
        delay = self.delays.get(rid, 0.001)
        self.send_event(Event(
            timestamp=event.timestamp + delay,
            sender_id=self.lp_id,
            receiver_id=self.sender_id,
            event_type="APP_ACK",
            payload={"request_id": rid, "result": f"ok:{rid}"},
        ))
        if rid in self.duplicates:
            self.send_event(Event(
                timestamp=event.timestamp + delay + 0.5,
                sender_id=self.lp_id,
                receiver_id=self.sender_id,
                event_type="APP_ACK",
                payload={"request_id": rid, "result": "duplicate"},
            ))


class _SenderLP(BkSysCoLogicalProcess):
    def __init__(self, lp_id, receiver_id, *, ids, timeout=2.0,
                 transmission_delay=0.001):
        super().__init__(lp_id)
        self.receiver_id = receiver_id
        self.ids = list(ids)
        self.timeout = timeout
        self.transmission_delay = transmission_delay
        self.scheduler = None
        self.collected = None
        self.futures = {}

    def handle_event(self, event):
        if self.scheduler and self.scheduler.handle_event(event):
            return
        super().handle_event(event)

    async def coroutine_run(self):
        self.scheduler = AsyncTaskScheduler(
            self._event_loop, self.lp_id, self.receiver_id,
            timeout=self.timeout, transmission_delay=self.transmission_delay,
        )
        self.futures = {rid: self.scheduler.send_request(rid, f"data:{rid}")
                        for rid in self.ids}
        self.collected = await self.scheduler.collect(self, self.ids)


def _simulate(ids, *, receiver_options=None, timeout=2.0, end_time=5.0):
    loop = BkSysCoEventLoop(end_time=end_time)
    sender = _SenderLP(10, 20, ids=ids, timeout=timeout)
    receiver = _ReceiverLP(20, 10, **(receiver_options or {}))
    sender.set_event_loop(loop)
    receiver.set_event_loop(loop)
    loop.register_lp(sender)
    loop.register_lp(receiver)
    stats = loop.run(max_iterations=200)
    return sender, receiver, loop, stats


class AsyncTaskSchedulerTests(unittest.TestCase):
    def test_one_request_completes_through_real_coroutine_event_loop(self):
        sender, receiver, loop, stats = _simulate(["A"])
        self.assertEqual([r.request_id for r in sender.collected], ["A"])
        r = sender.scheduler.requests["A"]
        self.assertEqual(r.state, RequestState.COMPLETED)
        self.assertEqual(r.result, "ok:A")
        self.assertAlmostEqual(r.ended_time, 0.002)
        self.assertEqual(sender.futures["A"].result(), "ok:A")
        self.assertEqual(receiver.received, [("A", 0.001)])
        self.assertGreaterEqual(stats["events_processed"], 3)

    def test_as_completed_returns_actual_simulated_completion_order(self):
        sender, receiver, loop, stats = _simulate(
            ["A", "B", "C"],
            receiver_options={"delays": {"A": 0.6, "B": 0.1, "C": 0.3}},
        )
        self.assertEqual([r.request_id for r in sender.collected], ["B", "C", "A"])
        self.assertTrue(all(r.state == RequestState.COMPLETED for r in sender.collected))

    def test_timeout_is_simulation_time_not_wall_clock(self):
        sender, receiver, loop, stats = _simulate(
            ["A", "B"], receiver_options={"ignore": {"B"}},
        )
        self.assertEqual(sender.scheduler.requests["A"].state, RequestState.COMPLETED)
        r = sender.scheduler.requests["B"]
        self.assertEqual(r.state, RequestState.TIMED_OUT)
        self.assertEqual(r.ended_time, 2.0)
        with self.assertRaises(SimulationTimeoutError):
            sender.futures["B"].result()
        self.assertEqual([r.request_id for r in sender.collected], ["A", "B"])

    def test_ack_at_deadline_is_late_even_if_ack_event_was_scheduled_first(self):
        sender, _, _, _ = _simulate(
            ["A"], timeout=2.0,
            receiver_options={"delays": {"A": 1.999}},
        )
        r = sender.scheduler.requests["A"]
        self.assertEqual(r.state, RequestState.TIMED_OUT)
        self.assertEqual(r.ended_time, 2.0)

    def test_duplicate_and_late_ack_do_not_change_terminal_state(self):
        sender, _, _, _ = _simulate(
            ["A", "B"], timeout=2.0,
            receiver_options={"duplicates": {"A"}, "delays": {"B": 3.0}},
        )
        a = sender.scheduler.requests["A"]
        b = sender.scheduler.requests["B"]
        self.assertEqual(a.state, RequestState.COMPLETED)
        self.assertEqual(a.result, "ok:A")
        self.assertEqual(b.state, RequestState.TIMED_OUT)
        self.assertEqual(b.ended_time, 2.0)

    def test_cancel_failure_validation_and_unrecognized_ack(self):
        async def exercise():
            loop = BkSysCoEventLoop(end_time=10)
            scheduler = AsyncTaskScheduler(loop, owner_lp_id=10, receiver_lp_id=20)
            cancel_future = scheduler.send_request("cancel", "x")
            fail_future = scheduler.send_request("fail", "x")
            self.assertTrue(scheduler.cancel("cancel"))
            self.assertTrue(scheduler.fail("fail", ValueError("failed")))
            self.assertEqual(scheduler.requests["cancel"].state, RequestState.CANCELLED)
            self.assertEqual(scheduler.requests["fail"].state, RequestState.FAILED)
            self.assertTrue(cancel_future.cancelled())
            with self.assertRaises(ValueError):
                fail_future.result()
            self.assertFalse(scheduler.cancel("cancel"))
            self.assertFalse(scheduler.fail("fail", ValueError("ignored")))
            self.assertTrue(scheduler.handle_event(Event(
                timestamp=1, sender_id=20, receiver_id=10,
                event_type="APP_ACK", payload={"request_id": "unknown"})))
            with self.assertRaises(ValueError):
                scheduler.send_request("cancel", "duplicate")
            self.assertTrue(scheduler.handle_event(Event(
                timestamp=1, sender_id=99, receiver_id=10,
                event_type="APP_ACK", payload={"request_id": "unknown"})))

        asyncio.run(exercise())

    def test_invalid_ack_sender_and_configuration(self):
        async def exercise():
            loop = BkSysCoEventLoop(end_time=5)
            scheduler = AsyncTaskScheduler(loop, 10, 20)
            f = scheduler.send_request("A", "data")
            self.assertFalse(scheduler.handle_event(Event(
                timestamp=0.5, sender_id=99, receiver_id=10,
                event_type="APP_ACK", payload={"request_id": "A", "result": "bad"})))
            self.assertFalse(f.done())
            with self.assertRaises(ValueError):
                scheduler.send_request("", "no")
            with self.assertRaises(ValueError):
                scheduler.send_request(True, "no")
            with self.assertRaises(ValueError):
                AsyncTaskScheduler(loop, 10, 20, timeout=0)
        asyncio.run(exercise())

    def test_all_requests_timeout_without_ack(self):
        sender, _, _, _ = _simulate(
            ["A", "B"], receiver_options={"ignore": {"A", "B"}},
        )
        self.assertEqual([r.request_id for r in sender.collected], ["A", "B"])
        self.assertTrue(all(r.state == RequestState.TIMED_OUT
                            for r in sender.collected))
        self.assertTrue(all(r.ended_time == 2.0 for r in sender.collected))

    def test_collection_consumes_cancelled_and_failed_futures(self):
        class _StoppedSender(_SenderLP):
            async def coroutine_run(self):
                self.scheduler = AsyncTaskScheduler(
                    self._event_loop, self.lp_id, self.receiver_id,
                    timeout=2.0,
                )
                self.futures = {
                    rid: self.scheduler.send_request(rid, f"data:{rid}")
                    for rid in self.ids
                }
                self.scheduler.cancel("A")
                self.scheduler.fail("B", RuntimeError("simulated failure"))
                self.collected = await self.scheduler.collect(self, self.ids)

        loop = BkSysCoEventLoop(end_time=3.0)
        sender = _StoppedSender(10, 20, ids=["A", "B"])
        receiver = _ReceiverLP(20, 10)
        sender.set_event_loop(loop)
        receiver.set_event_loop(loop)
        loop.register_lp(sender)
        loop.register_lp(receiver)
        loop.run(max_iterations=200)
        self.assertEqual([r.state for r in sender.collected],
                         [RequestState.CANCELLED, RequestState.FAILED])
        self.assertTrue(sender.futures["A"].cancelled())
        with self.assertRaises(RuntimeError):
            sender.futures["B"].result()

    def test_callback_interface_does_not_handle_other_event_types(self):
        async def exercise():
            loop = BkSysCoEventLoop(end_time=5)
            scheduler = AsyncTaskScheduler(loop, 10, 20)
            self.assertFalse(scheduler.handle_event(Event(
                timestamp=0, sender_id=20, receiver_id=10,
                event_type="APP_DATA", payload={"request_id": "no"})))
        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
