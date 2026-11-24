"""Regressions for collector atomicity and real request-to-queue integration."""
import asyncio
import unittest

from bkitevsim.coordination import AsyncTaskScheduler, QueueServiceLP, RequestState
from bkitevsim.core import BkSysCoEventLoop, BkSysCoLogicalProcess, Event
from bkitevsim.metrics import MetricsCollector
from bkitevsim.models import MMcQueue
from scenarios.queue_async_demo import MODELS, RequesterLP, run_demo


class Dev4IntegrationRegressions(unittest.TestCase):
    def test_duplicate_arrival_does_not_change_counts_or_clock(self):
        collector = MetricsCollector(0, 10, 1)
        collector.on_arrival('A', 1, True)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            collector.on_arrival('A', 5, True)
        # A rejected callback must not prevent a valid earlier callback.
        collector.on_service_start('A', 2)
        collector.on_completion('A', 3)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            collector.on_arrival('A', 4, False)
        collector.on_arrival('B', 4, False)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            collector.on_arrival('B', 5, False)
        result = collector.result()
        self.assertEqual((result['offered'], result['admitted'], result['blocked']), (2, 1, 1))
        self.assertEqual(result['Wq'], 1)

    def test_invalid_completion_preserves_pending_cohort_and_departures(self):
        collector = MetricsCollector(0, 10, 1)
        collector.on_arrival('A', 1, True)
        with self.assertRaisesRegex(ValueError, 'lifecycle'):
            collector.on_completion('A', 5)
        collector.on_service_start('A', 2)
        collector.on_completion('A', 3)
        with self.assertRaisesRegex(ValueError, 'lifecycle'):
            collector.on_completion('A', 4)
        result = collector.result()
        self.assertEqual(result['departures'], 1)
        self.assertEqual(result['cohort_completed'], 1)
        self.assertEqual(result['W'], 2)

    def test_all_six_models_use_real_service_outcomes(self):
        expected = {
            'mm1': (3, 0, 1.0), 'mm1k': (2, 1, .5),
            'mminfinity': (3, 0, 0.0), 'mmc': (3, 0, 1/3),
            'mmck': (2, 1, 0.0), 'mmnn': (2, 1, 0.0),
        }
        for model in MODELS:
            with self.subTest(model=model):
                result = run_demo(model)
                metrics, records = result['metrics'], result['requests']
                admitted, blocked, wait = expected[model]
                self.assertEqual(sum(r['state'] == 'COMPLETED' for r in records), admitted)
                self.assertEqual(sum(r['state'] == 'REJECTED' for r in records), blocked)
                self.assertEqual(metrics['cohort_completed'], admitted)
                self.assertEqual(metrics['cohort_pending'], 0)
                self.assertAlmostEqual(metrics['Wq'], wait)
                self.assertAlmostEqual(metrics['X'], admitted/5)
                self.assertAlmostEqual(metrics['Pblock'], blocked/3)
                for record in records:
                    if record['state'] == 'REJECTED':
                        self.assertAlmostEqual(record['ended_time'], .002)
                    else:
                        self.assertGreater(record['ended_time'], 1)

    def test_two_clients_can_reuse_request_ids_without_job_collisions(self):
        loop = BkSysCoEventLoop(end_time=5)
        queue = MMcQueue(20, lambda job: 1, maxServer=2)
        service = QueueServiceLP(20, queue)
        clients = [RequesterLP(lp_id, 20) for lp_id in (10, 11)]
        for lp in [*clients, service]:
            loop.register_lp(lp)
        loop.run(max_iterations=200)
        self.assertTrue(all(len(lp.records) == 3 for lp in clients))
        self.assertTrue(all(r.state == RequestState.COMPLETED for lp in clients for r in lp.records))
        self.assertEqual(service.clients, {})
        self.assertEqual(queue.system_size, 0)

    def test_cancel_and_fail_during_collect_return_before_deadline(self):
        class Sender(BkSysCoLogicalProcess):
            def handle_event(self, event):
                if self.scheduler.handle_event(event):
                    return
                super().handle_event(event)

            async def coroutine_run(self):
                self.scheduler = AsyncTaskScheduler(self._event_loop, self.lp_id, 20, timeout=10)
                for rid in ('A', 'B'):
                    self.scheduler.send_request(rid, None)
                self.records = await self.scheduler.collect(self, ('A', 'B'))
                self.returned_at = self._event_loop.current_time

        class Stopper(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                await self.wait_until(1)
                sender.scheduler.cancel('A')
                sender.scheduler.fail('B', ValueError('service failed'))

        class SilentService(BkSysCoLogicalProcess):
            async def coroutine_run(self):
                await self.wait_until(2)

        loop = BkSysCoEventLoop(end_time=2)
        sender = Sender(10)
        for lp in (sender, SilentService(20), Stopper(30)):
            loop.register_lp(lp)
        loop.run(max_iterations=200)
        self.assertEqual(sender.returned_at, 1)
        self.assertEqual({r.state for r in sender.records}, {RequestState.CANCELLED, RequestState.FAILED})
        self.assertTrue(all(owner != 10 for waiters in loop._event_waiters.values() for owner, _ in waiters))

    def test_cancelling_collection_does_not_cancel_request_future(self):
        async def exercise():
            loop = BkSysCoEventLoop(end_time=5)
            sender = RequesterLP(10, 20)
            loop.register_lp(sender)
            scheduler = AsyncTaskScheduler(loop, 10, 20)
            future = scheduler.send_request('A', None)
            collection = asyncio.create_task(scheduler.collect(sender, ['A']))
            for _ in range(4):
                await asyncio.sleep(0)
            collection.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await collection
            self.assertFalse(future.cancelled())
            self.assertFalse(future.done())
            scheduler.handle_event(Event(1, 20, 10, 'RESULT', {'request_id': 'A', 'result': 'done'}))
            self.assertEqual(future.result(), 'done')
            self.assertTrue(all(not waiters for waiters in loop._event_waiters.values()))
        asyncio.run(exercise())


if __name__ == '__main__':
    unittest.main()
