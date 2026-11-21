"""Regression tests for Core DES coroutine waits, failure propagation, cutoff, and registry."""
from __future__ import annotations

import asyncio
import unittest

from bkitevsim.core import BkSysCoEventLoop, BkSysCoLogicalProcess, Event, Simulation
from bkitevsim.dispatchers import DistributedEventDispatcher, SequentialEventDispatcher
from bkitevsim.models import MM1Queue, PoissonArrivalLP


class RuntimeRegressionTests(unittest.TestCase):
    def _run_lp(self, lp: BkSysCoLogicalProcess, end_time: float = 3.0) -> BkSysCoEventLoop:
        loop = BkSysCoEventLoop(end_time=end_time)
        loop.register_lp(lp)
        loop.run(max_iterations=30)
        return loop

    def test_event_consumed_once_across_wait_methods_and_same_timestamp(self):
        class Receiver(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                self.send_event(Event(1, 1, 1, "A"))
                self.send_event(Event(2, 1, 1, "B"))
                self.first_pair = [await self.wait_for_multiple(["A", "B"])]
                self.first_pair.append(await self.wait_for_multiple(["A", "B"]))

        lp = Receiver(1)
        self._run_lp(lp)
        self.assertEqual([e.event_type for e in lp.first_pair], ["A", "B"])
        self.assertEqual(lp._pending_events, [])

        class SameTimestampReceiver(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                self.send_event(Event(1, 1, 1, "A"))
                self.send_event(Event(1, 1, 1, "B"))
                self.events = [await self.wait_for_multiple(["A", "B"])]
                self.events.append(await self.wait_for_multiple(["A", "B"]))

        same_ts = SameTimestampReceiver(1)
        self._run_lp(same_ts)
        self.assertEqual([e.event_type for e in same_ts.events], ["A", "B"])
        self.assertEqual(same_ts._pending_events, [])

    def test_wait_for_reads_event_buffered_before_wait_in_fifo_order(self):
        class Receiver(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                self.send_event(Event(0.5, 1, 1, "A", payload="first"))
                self.send_event(Event(0.6, 1, 1, "A", payload="second"))
                await self.wait_until(1.0)
                self.first = await self.wait_for("A")
                self.second = await self.wait_for("A")

        lp = Receiver(1)
        self._run_lp(lp)
        self.assertEqual((lp.first.timestamp, lp.first.payload), (0.5, "first"))
        self.assertEqual((lp.second.timestamp, lp.second.payload), (0.6, "second"))
        self.assertEqual(lp._pending_events, [])

    def test_cancelled_and_timed_out_waits_cleanup_only_their_future(self):
        test_case = self

        class Receiver(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                kept = asyncio.create_task(self.wait_for("B"))
                cancelled = asyncio.create_task(self.wait_for_multiple(["A", "B"]))
                await asyncio.sleep(0)
                cancelled.cancel()
                with test_case.assertRaises(asyncio.CancelledError):
                    await cancelled
                self.kept_still_registered = any(
                    owner == self.lp_id for owner, _ in self._event_loop._event_waiters["B"]
                )
                test_case.assertEqual(self._event_loop._event_waiters["A"], [])
                self.send_event(Event(1, 1, 1, "B", payload="delivered"))
                self.kept_event = await kept

        lp = Receiver(1)
        loop = self._run_lp(lp)
        self.assertTrue(lp.kept_still_registered)
        self.assertEqual(lp.kept_event.payload, "delivered")
        self.assertTrue(all(not waiters for waiters in loop._event_waiters.values()))

        async def check_wall_clock_timeout():
            with self.assertRaises(TimeoutError):
                await lp.wait_for("C", timeout=0)
            self.assertTrue(all(not waiters for waiters in loop._event_waiters.values()))

        asyncio.run(check_wall_clock_timeout())

    def test_handler_failure_propagates_and_cleans_up_remaining_tasks(self):
        cleaned = {"cancelled": False}

        class HandlerFailure(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                self.send_event(Event(1, 1, 1, "A"))
                await self.wait_until(2)

            def handle_event(self, event):
                raise ValueError("handler failed")

        class InnocentPeer(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                try:
                    await self.wait_until(2.5)
                except asyncio.CancelledError:
                    cleaned["cancelled"] = True
                    raise

        loop = BkSysCoEventLoop(end_time=3)
        loop.register_lp(HandlerFailure(1))
        loop.register_lp(InnocentPeer(2))
        with self.assertRaisesRegex(ValueError, "handler failed"):
            loop.run(max_iterations=30)
        self.assertTrue(cleaned["cancelled"])

    def test_coroutine_failure_propagates_and_cleans_up_remaining_tasks(self):
        cleaned = {"cancelled": False}

        class CoroutineFailure(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                raise ValueError("coroutine failed")

        class InnocentPeer(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                try:
                    await self.wait_until(2.5)
                except asyncio.CancelledError:
                    cleaned["cancelled"] = True
                    raise

        loop = BkSysCoEventLoop(end_time=3)
        loop.register_lp(CoroutineFailure(1))
        loop.register_lp(InnocentPeer(2))
        with self.assertRaisesRegex(ValueError, "coroutine failed"):
            loop.run(max_iterations=30)
        self.assertTrue(cleaned["cancelled"])

    def test_reject_past_or_nonfinite_events_and_preserve_cutoff_queue(self):
        for cls in (SequentialEventDispatcher, DistributedEventDispatcher):
            with self.subTest(dispatcher=cls.__name__):
                d = cls(end_time=0)
                station = MM1Queue(1, lambda job: 1)
                d.register_lp(station)
                d.schedule_event(Event(0, 0, 1, "ARRIVAL", {"job_id": "A"}))
                stats = d.run()
                self.assertEqual(stats["events_processed"], 1)
                self.assertEqual(station.busy_servers, 1)
                queue = d.event_queue if cls is SequentialEventDispatcher else d._lp_queues[1]
                self.assertEqual(queue.peek().timestamp, 1)

                d.current_time = 2.0
                for bad_ts in (1.0, float("inf"), float("nan")):
                    with self.assertRaises(ValueError):
                        d.schedule_event(Event(bad_ts, 0, 1, "ARRIVAL", {"job_id": "B"}))

        loop = BkSysCoEventLoop()
        loop._current_time = 2.0
        for bad_ts in (1.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                loop.schedule_event(Event(bad_ts, 0, 1, "A"))

    def test_registry_passes_model_params_rejects_duplicate_id_and_binds_loop(self):
        sim = Simulation(models={"source": PoissonArrivalLP, "queue": MM1Queue})
        source = sim.create_lp(
            0,
            "source",
            receiver_id=1,
            lambda_rate=1,
            seed=42,
            model_params={"end_time": 10},
        )
        self.assertEqual(source.end_time, 10)
        sim.create_lp(1, "queue", service_time_sampler=lambda job: 1)
        with self.assertRaises(ValueError):
            sim.create_lp(1, "queue", service_time_sampler=lambda job: 2)
        extra = sim.create_lps("queue", 2, service_time_sampler=lambda job: 1)
        self.assertEqual([lp.lp_id for lp in extra], [2, 3])

        class BoundChecker(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                self.bound_during_run = self._event_loop

        lp = BoundChecker(5)
        loop = BkSysCoEventLoop(end_time=1)
        loop.register_lp(lp)
        self.assertIs(lp._event_loop, loop)
        loop.run()
        self.assertIs(lp.bound_during_run, loop)

    def test_runnable_lp_yielding_beyond_fixed_turns_completes_event(self):
        class YieldingReceiver(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                for _ in range(10):
                    await asyncio.sleep(0)
                self.send_event(Event(0, self.lp_id, self.lp_id, "A"))
                self.received = await self.wait_for("A")

        loop = BkSysCoEventLoop(end_time=2)
        lp = YieldingReceiver(1)
        loop.register_lp(lp)
        stats = loop.run(max_iterations=20)
        self.assertEqual(stats["events_processed"], 1)
        self.assertEqual(lp.received.event_type, "A")

    def test_nested_task_group_chain_keeps_lp_runnable_until_des_wait(self):
        class NestedGroupReceiver(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                async def leaf():
                    for _ in range(6):
                        await asyncio.sleep(0)
                    self.send_event(Event(0.5, self.lp_id, self.lp_id, "DONE", payload="nested"))

                async def middle():
                    async with asyncio.TaskGroup() as inner:
                        inner.create_task(leaf())

                async with asyncio.TaskGroup() as outer:
                    outer.create_task(middle())
                self.received = await self.wait_for("DONE")

        loop = BkSysCoEventLoop(end_time=2)
        lp = NestedGroupReceiver(1)
        loop.register_lp(lp)
        stats = loop.run(max_iterations=20)
        self.assertEqual(stats["events_processed"], 1)
        self.assertEqual(lp.received.event_type, "DONE")
        self.assertEqual(lp.received.payload, "nested")


if __name__ == "__main__":
    unittest.main()
