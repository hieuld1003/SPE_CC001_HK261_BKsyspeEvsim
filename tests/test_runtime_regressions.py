import asyncio
import unittest

from bkitevsim.core import BkSysCoEventLoop, BkSysCoLogicalProcess, Event, Simulation
from bkitevsim.dispatchers import SequentialEventDispatcher, DistributedEventDispatcher
from bkitevsim.models import MM1, PoissonArrivalLP


class RuntimeRegressions(unittest.TestCase):
    def run_lp(self, lp):
        loop = BkSysCoEventLoop(end_time=3)
        loop.register_lp(lp)
        loop.run(max_iterations=30)
        return loop

    def test_event_consumed_once_across_wait_methods_and_same_timestamp(self):
        class Receiver(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                for name in ('A', 'B'):
                    self.send_event(Event(1, 1, 1, name))
                self.events = [await self.wait_for_multiple(['A', 'B'])]
                self.events.append(await self.wait_for_multiple(['A', 'B']))
        lp = Receiver(1)
        self.run_lp(lp)
        self.assertEqual([e.event_type for e in lp.events], ['A', 'B'])
        self.assertEqual(lp._pending_events, [])

    def test_wait_for_reads_event_buffered_before_wait(self):
        class Receiver(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                self.send_event(Event(0.5, 1, 1, 'A'))
                await self.wait_until(1)
                self.event = await self.wait_for('A')
        lp = Receiver(1)
        self.run_lp(lp)
        self.assertEqual(lp.event.timestamp, 0.5)

    def test_handler_and_coroutine_failures_propagate(self):
        class HandlerFailure(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                self.send_event(Event(1, 1, 1, 'A'))
                await self.wait_until(2)
            def handle_event(self, event):
                raise ValueError('handler failed')
        class CoroutineFailure(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                raise ValueError('coroutine failed')
        for lp in (HandlerFailure(1), CoroutineFailure(1)):
            with self.subTest(lp=type(lp).__name__), self.assertRaises(ValueError):
                self.run_lp(lp)

    def test_cancelled_and_timed_out_waits_cleanup(self):
        class Receiver(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                task = asyncio.create_task(self.wait_for_multiple(['A', 'B']))
                await asyncio.sleep(0)
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                self.cancelled_clean = all(not x for x in self._event_loop._event_waiters.values())
        lp = Receiver(1)
        loop = self.run_lp(lp)
        self.assertTrue(lp.cancelled_clean)

        async def check_wall_clock_api():
            with self.assertRaises(TimeoutError):
                await lp.wait_for('C', timeout=0)
            self.assertTrue(all(not x for x in loop._event_waiters.values()))
        asyncio.run(check_wall_clock_api())

    def test_reject_past_events_and_preserve_cutoff(self):
        for cls in (SequentialEventDispatcher, DistributedEventDispatcher):
            d = cls(end_time=0)
            d.register_lp(MM1(1, lambda job: 1))
            d.schedule_event(Event(0, 0, 1, 'ARRIVAL', {'job_id': 'A'}))
            d.run()
            queue = d.event_queue if cls is SequentialEventDispatcher else d._lp_queues[1]
            self.assertEqual(queue.peek().timestamp, 1)
            d.current_time = 2
            with self.assertRaises(ValueError):
                d.schedule_event(Event(1, 0, 1, 'ARRIVAL', {'job_id': 'B'}))
        loop = BkSysCoEventLoop()
        loop._current_time = 2
        with self.assertRaises(ValueError):
            loop.schedule_event(Event(1, 0, 1, 'A'))

    def test_registry_passes_explicit_model_options_and_rejects_duplicate_id(self):
        sim = Simulation(models={'source': PoissonArrivalLP, 'queue': MM1})
        source = sim.create_lp(0, 'source', receiver_id=1, lambda_rate=1, seed=42,
                               model_params={'end_time': 10})
        self.assertEqual(source.end_time, 10)
        sim.create_lp(1, 'queue', service_time_sampler=lambda job: 1)
        with self.assertRaises(ValueError):
            sim.create_lp(1, 'queue', service_time_sampler=lambda job: 2)
        extra = sim.create_lps('queue', 2, service_time_sampler=lambda job: 1)
        self.assertEqual([lp.lp_id for lp in extra], [2, 3])
