"""Multi-server queue lifecycle, FCFS, capacity, and boundary regressions."""
import unittest
from unittest.mock import patch

from bkitevsim.core.event import Event
from bkitevsim.dispatchers import SequentialEventDispatcher
from bkitevsim.models import MMcKQueue, MMcQueue, MMnnQueue


class MultiServerTests(unittest.TestCase):
    def run_queue(self, model, arrivals, durations, *, end_time=float("inf"), **config):
        offered, starts, completions, states, sampled, trace = [], [], [], [], [], []

        def sample(job_id):
            sampled.append(job_id)
            return durations[job_id]

        queue = model(
            1,
            sample,
            on_arrival=lambda job, t, admitted: offered.append((job, t, admitted)),
            on_service_start=lambda job, t: starts.append((job, t)),
            on_completion=lambda job, t: completions.append((job, t)),
            on_state_change=lambda t, q, busy: states.append((t, q, busy)),
            **config,
        )
        dispatcher = SequentialEventDispatcher(end_time=end_time)
        dispatcher.register_lp(queue)
        for t, job in arrivals:
            dispatcher.schedule_event(Event(t, 0, 1, queue.ARRIVAL, {"job_id": job}))

        handle_event = queue.handle_event

        def record_event(event):
            handle_event(event)
            q, busy, size = queue.queue_length, queue.busy_servers, queue.system_size
            trace.append(
                (event.timestamp, event.event_type, event.payload["job_id"], q, busy, size)
            )
            self.assertGreaterEqual(q, 0)
            self.assertTrue(0 <= busy <= queue.servers)
            self.assertEqual(size, q + busy)
            if queue.capacity is not None:
                self.assertLessEqual(size, queue.capacity)
                self.assertLessEqual(q, queue.capacity - queue.servers)

        with patch.object(queue, "handle_event", side_effect=record_event):
            stats = dispatcher.run()

        admitted = {job for job, _, accepted in offered if accepted}
        blocked = {job for job, _, accepted in offered if not accepted}
        completed = {job for job, _ in completions}
        self.assertEqual(len(offered), len(admitted) + len(blocked))
        self.assertTrue(admitted.isdisjoint(blocked))
        self.assertEqual(len(offered), sum(t <= end_time for t, _ in arrivals))
        self.assertEqual(len(completions), len(completed))
        self.assertTrue(completed <= admitted)
        self.assertEqual(len(admitted), len(completed) + queue.system_size)
        self.assertEqual(sampled, [job for job, _ in starts])
        self.assertTrue(set(sampled) <= admitted)
        self.assertEqual(stats["events_processed"], len(offered) + len(completions))
        timestamps = [t for t, *_ in trace]
        self.assertEqual(timestamps, sorted(timestamps))
        return offered, starts, completions, states, trace

    def test_mmc_serves_waiting_jobs_fcfs(self):
        offered, starts, completions, states, trace = self.run_queue(
            MMcQueue,
            [(0, "A"), (0, "B"), (0.25, "C"), (0.5, "D")],
            {"A": 1, "B": 4, "C": 0.5, "D": 1},
            maxServer=2,
        )
        self.assertEqual(offered, [
            ("A", 0, True), ("B", 0, True), ("C", 0.25, True), ("D", 0.5, True),
        ])
        self.assertEqual(starts, [("A", 0), ("B", 0), ("C", 1), ("D", 1.5)])
        self.assertEqual(completions, [("A", 1), ("C", 1.5), ("D", 2.5), ("B", 4)])
        self.assertEqual(states, [
            (0, 0, 0), (0, 0, 1), (0, 0, 2), (0.25, 1, 2), (0.5, 2, 2),
            (1, 1, 2), (1.5, 0, 2), (2.5, 0, 1), (4, 0, 0),
        ])
        self.assertEqual([row[3:] for row in trace], [
            (0, 1, 1), (0, 2, 2), (1, 2, 3), (2, 2, 4),
            (1, 2, 3), (0, 2, 2), (0, 1, 1), (0, 0, 0),
        ])

    def test_mmck_limits_total_capacity_and_serves_fcfs(self):
        offered, starts, completions, _, trace = self.run_queue(
            MMcKQueue,
            [(0, job) for job in "ABCDE"],
            {"A": 1, "B": 2, "C": 3, "D": 1},
            maxServer=2,
            K=4,
        )
        self.assertEqual(offered, [(job, 0, job != "E") for job in "ABCDE"])
        self.assertEqual(starts, [("A", 0), ("B", 0), ("C", 1), ("D", 2)])
        self.assertEqual(completions, [("A", 1), ("B", 2), ("D", 3), ("C", 4)])
        self.assertEqual([row[3:] for row in trace], [
            (0, 1, 1), (0, 2, 2), (1, 2, 3), (2, 2, 4), (2, 2, 4),
            (1, 2, 3), (0, 2, 2), (0, 1, 1), (0, 0, 0),
        ])

    def test_mmnn_blocks_without_waiting_and_reuses_free_worker(self):
        arrivals = [(0, "A"), (0, "B"), (0, "C"), (1.5, "D")]
        offered, starts, completions, states, trace = self.run_queue(
            MMnnQueue, arrivals, {"A": 1, "B": 3, "D": 0.5}, maxServer=2,
        )
        self.assertEqual(offered, [(job, t, job != "C") for t, job in arrivals])
        self.assertEqual(starts, [(job, t) for job, t, admitted in offered if admitted])
        self.assertEqual(completions, [("A", 1), ("D", 2), ("B", 3)])
        self.assertTrue(all(q == 0 for _, q, _ in states))
        self.assertEqual([row[3:] for row in trace], [
            (0, 1, 1), (0, 2, 2), (0, 2, 2), (0, 1, 1),
            (0, 2, 2), (0, 1, 1), (0, 0, 0),
        ])

    def test_k_equals_c_is_loss_boundary_including_one_worker(self):
        for workers in (1, 2):
            with self.subTest(workers=workers):
                arrivals = [(0, job) for job in "ABC"]
                durations = {"A": 1, "B": 2}
                loss = self.run_queue(MMnnQueue, arrivals, durations, maxServer=workers)
                finite = self.run_queue(
                    MMcKQueue, arrivals, durations, maxServer=workers, K=workers,
                )
                self.assertEqual(finite, loss)
                self.assertEqual(sum(admitted for _, _, admitted in loss[0]), workers)

    def test_cutoff_counts_waiting_and_in_service_as_remaining(self):
        offered, starts, completions, _, trace = self.run_queue(
            MMcQueue,
            [(0, "A"), (0, "B"), (0.5, "C"), (1, "D")],
            {"A": 1, "B": 3, "C": 1},
            maxServer=2,
            end_time=1,
        )
        self.assertEqual(offered[-1], ("D", 1, True))
        self.assertEqual(starts, [("A", 0), ("B", 0), ("C", 1)])
        self.assertEqual(completions, [("A", 1)])
        self.assertEqual(trace[-1][3:], (1, 2, 3))

    def test_equal_timestamp_admission_follows_insertion_order(self):
        for completion_first in (False, True):
            with self.subTest(completion_first=completion_first):
                dispatcher = SequentialEventDispatcher()
                second = Event(1, 0, 1, MMnnQueue.ARRIVAL, {"job_id": "B"})
                observed = []

                def on_start(job, timestamp):
                    if completion_first and job == "A":
                        dispatcher.schedule_event(second)

                queue = MMnnQueue(
                    1, lambda job: 1, maxServer=1,
                    on_service_start=on_start,
                    on_arrival=lambda job, t, admitted: observed.append((t, job, admitted)),
                    on_completion=lambda job, t: observed.append((t, job, "complete")),
                )
                dispatcher.register_lp(queue)
                dispatcher.schedule_event(Event(0, 0, 1, queue.ARRIVAL, {"job_id": "A"}))
                if not completion_first:
                    dispatcher.schedule_event(second)
                dispatcher.run()

                expected = [(0, "A", True)]
                if completion_first:
                    expected += [(1, "A", "complete"), (1, "B", True), (2, "B", "complete")]
                else:
                    expected += [(1, "B", False), (1, "A", "complete")]
                self.assertEqual(observed, expected)

    def test_callbacks_expose_station_times_without_message_offset_in_wait(self):
        offset = 0.001
        sent = [(0, job) for job in "ABCD"] + [(0.25, "E"), (0.5, "F")]
        arrivals = [(t + offset, job) for t, job in sent]
        offered, starts, completions, states, _ = self.run_queue(
            MMcKQueue, arrivals, {"A": 1, "B": 2, "C": 3, "D": 4, "E": 0.5},
            maxServer=4, K=5,
        )
        self.assertEqual(offered, [(job, t, job != "F") for t, job in arrivals])
        self.assertEqual(starts, [(job, 0.001) for job in "ABCD"] + [("E", 1.001)])
        self.assertEqual(completions, [
            ("A", 1.001), ("E", 1.501), ("B", 2.001), ("C", 3.001), ("D", 4.001),
        ])
        self.assertEqual(states, [
            (0, 0, 0), (0.001, 0, 1), (0.001, 0, 2), (0.001, 0, 3),
            (0.001, 0, 4), (0.251, 1, 4), (1.001, 0, 4), (1.501, 0, 3),
            (2.001, 0, 2), (3.001, 0, 1), (4.001, 0, 0),
        ])
        admission = {job: t for job, t, accepted in offered if accepted}
        wait = {job: start - admission[job] for job, start in starts}
        self.assertEqual([wait[job] for job in "ABCD"], [0.0] * 4)
        self.assertAlmostEqual(wait["E"], 0.75)
        self.assertAlmostEqual(dict(starts)["E"] - 0.25, 0.751)
        self.assertNotIn("F", wait)

    def test_rejects_invalid_worker_counts_and_capacity(self):
        def sampler(job_id):
            return 1.0

        for model in (MMcQueue, MMcKQueue, MMnnQueue):
            config = {"K": 4} if model is MMcKQueue else {}
            for workers in (0, -1, True, False, 2.0, None):
                with self.subTest(model=model.__name__, maxServer=workers):
                    with self.assertRaisesRegex(
                        ValueError, "maxServer must be a positive integer"
                    ):
                        model(1, sampler, maxServer=workers, **config)
        for capacity in (0, -1, True, False, 4.5, None):
            with self.subTest(K=capacity):
                with self.assertRaisesRegex(ValueError, "K must be a positive integer"):
                    MMcKQueue(1, sampler, maxServer=2, K=capacity)
        with self.assertRaisesRegex(ValueError, "capacity must be at least servers"):
            MMcKQueue(1, sampler, maxServer=2, K=1)

    def test_rejects_invalid_service_duration_before_scheduling_completion(self):
        for duration in (-1, 0, float("inf"), float("-inf"), float("nan"), True, "1"):
            with self.subTest(duration=duration):
                queue = MMcQueue(1, lambda job: duration, maxServer=2)
                dispatcher = SequentialEventDispatcher()
                dispatcher.register_lp(queue)
                arrival = Event(0, 0, 1, queue.ARRIVAL, {"job_id": "A"})
                with self.assertRaisesRegex(
                    ValueError, "service duration must be positive and finite"
                ):
                    queue.handle_event(arrival)
                self.assertTrue(dispatcher.event_queue.is_empty())
                self.assertEqual(queue.busy_servers, 0)

    def test_rejects_duplicate_arrival_and_duplicate_completion(self):
        queue = MMnnQueue(1, lambda job: 1, maxServer=1)
        dispatcher = SequentialEventDispatcher()
        dispatcher.register_lp(queue)
        arrival = Event(0, 0, 1, queue.ARRIVAL, {"job_id": "A"})
        queue.handle_event(arrival)
        completion = dispatcher.event_queue.pop()
        self.assertIsNotNone(completion)
        with self.assertRaisesRegex(ValueError, "Duplicate arrival for job_id 'A'"):
            queue.handle_event(arrival)
        self.assertTrue(dispatcher.event_queue.is_empty())
        queue.handle_event(completion)
        with self.assertRaisesRegex(ValueError, "Completion for job not in service: 'A'"):
            queue.handle_event(completion)
        self.assertEqual(queue.system_size, 0)


if __name__ == "__main__":
    unittest.main()
