"""Verification tests covering Table 12.1 checks and the tandem queueing network."""
from __future__ import annotations

import random
import unittest
from unittest.mock import patch

from bkitevsim.core.event import Event
from bkitevsim.metrics import SCENARIOS_BY_ID
from bkitevsim.models import ExponentialServiceSampler
from bkitevsim.queues import LadderQueue, PriorityQueue
from scenarios.queue_async_demo import run_demo as run_queue_async_demo
from scenarios.queueing_experiment import (
    run_precision_experiments,
    run_replication,
    run_welch_trace,
)
from scenarios.tandem_queue_network import (
    run_tandem_experiment,
    run_tandem_replication,
    tandem_theoretical_metrics,
)


class Phase2VerificationTests(unittest.TestCase):
    def test_exponential_random_variates_large_sample_mean_within_one_percent(self):
        # Spec Table 12.1: sample mean within 1% of 1/lambda (or 1/mu) for 10^6 samples.
        n = 1_000_000
        service_sampler = ExponentialServiceSampler(mu=1.0, seed=101)
        service_mean = sum(service_sampler("j") for _ in range(n)) / n
        self.assertLessEqual(abs(service_mean - 1.0) / 1.0, 0.01)

        lam = 0.6
        arrival_rng = random.Random(202)
        arrival_mean = sum(arrival_rng.expovariate(lam) for _ in range(n)) / n
        expected_interarrival = 1.0 / lam
        self.assertLessEqual(abs(arrival_mean - expected_interarrival) / expected_interarrival, 0.01)

        # Distinct seeds must generate distinct streams.
        stream_a = [ExponentialServiceSampler(mu=1.0, seed=1)("j") for _ in range(10)]
        stream_b = [ExponentialServiceSampler(mu=1.0, seed=2)("j") for _ in range(10)]
        self.assertNotEqual(stream_a, stream_b)

    def test_ladder_queue_and_priority_queue_produce_identical_event_sequence_same_seed(self):
        # Spec Table 12.1: compare LadderQueue and PriorityQueue on the same seeded sequence.
        rng = random.Random(261)
        ladder = LadderQueue(bucket_width=1.0)
        priority = PriorityQueue(bucket_width=1.0)

        timestamps = [rng.uniform(0.0, 12_000.0) for _ in range(1_800)]
        # Inject ties at boundary timestamps (0, 1024, 1025, 11000) to verify FIFO tie-breaking.
        for tie_ts in (0.0, 1024.0, 1025.0, 11_000.0):
            timestamps.extend([tie_ts] * 50)

        for idx, ts in enumerate(timestamps):
            ev1 = Event(ts, 0, 1, "ARRIVAL", {"idx": idx}, event_id=f"ev-{idx}")
            ev2 = Event(ts, 0, 1, "ARRIVAL", {"idx": idx}, event_id=f"ev-{idx}")
            ladder.push(ev1)
            priority.push(ev2)

        seq_ladder = []
        while not ladder.is_empty():
            ev = ladder.pop()
            seq_ladder.append((ev.timestamp, ev.event_id))

        seq_priority = []
        while not priority.is_empty():
            ev = priority.pop()
            seq_priority.append((ev.timestamp, ev.event_id))

        self.assertEqual(len(seq_ladder), len(timestamps))
        self.assertEqual(seq_ladder, seq_priority)
        self.assertEqual([t for t, _ in seq_ladder], sorted(t for t, _ in seq_ladder))

    def test_determinism_and_mocked_wall_clock_independence(self):
        # Spec Table 12.1: identical outputs across repeated runs and mocked wall clock.
        scenario = SCENARIOS_BY_ID["S04"]
        baseline_seq = run_replication(scenario, seed=261_042, warmup=100.0, observation=500.0)
        repeat_seq = run_replication(scenario, seed=261_042, warmup=100.0, observation=500.0)
        self.assertEqual(baseline_seq, repeat_seq)

        ticks = iter(float(i * 1000.0) for i in range(1, 1000))
        with patch("bkitevsim.dispatchers.sequential_eventdispatcher.time.perf_counter", side_effect=ticks):
            mocked_seq = run_replication(scenario, seed=261_042, warmup=100.0, observation=500.0)
        self.assertEqual(baseline_seq, mocked_seq)

        baseline_async = run_queue_async_demo("mmck")
        async_ticks = iter(float(i * 777.0) for i in range(1, 1000))
        with patch("bkitevsim.core.logical_coProcess.time.perf_counter", side_effect=async_ticks):
            mocked_async = run_queue_async_demo("mmck")
        self.assertEqual(baseline_async, mocked_async)

    def test_tandem_queue_network_scripted_and_stochastic_burke_jackson(self):
        # Hand-calculated 2-stage tandem trace:
        # A arrives at t=0 (s1=1.0 -> exits Stage 1 at t=1.0, s2=2.0 -> exits Stage 2 at t=3.0)
        # B arrives at t=0.5 (waits 0.5 at Stage 1, starts t=1.0, s1=1.0 -> exits Stage 1 at t=2.0;
        #   waits 1.0 at Stage 2 until t=3.0, s2=1.0 -> exits Stage 2 at t=4.0)
        scripted = run_tandem_replication(
            arrival_rate=0.5,
            mu1=1.0,
            mu2=1.0,
            seed=1,
            warmup=0.0,
            observation=5.0,
            stage1_sampler={"A": 1.0, "B": 1.0}.__getitem__,
            stage2_sampler={"A": 2.0, "B": 1.0}.__getitem__,
            scripted_arrivals=[(0.0, "A"), (0.5, "B")],
        )
        self.assertEqual(scripted["forwarded_jobs"], 2)
        self.assertEqual(scripted["e2e_cohort_completed"], 2)
        self.assertAlmostEqual(scripted["Wq1"], 0.25)  # (0 + 0.5) / 2
        self.assertAlmostEqual(scripted["W1"], 1.25)   # (1.0 + 1.5) / 2
        self.assertAlmostEqual(scripted["Wq2"], 0.5)   # (0 + 1.0) / 2
        self.assertAlmostEqual(scripted["W2"], 2.0)    # (2.0 + 2.0) / 2
        self.assertAlmostEqual(scripted["W_e2e"], 3.25)  # (3.0 + 3.5) / 2 == W1 + W2

        # Stochastic Jackson/Burke check
        exp = run_tandem_experiment(
            arrival_rate=0.6, mu1=1.0, mu2=1.2, replications=4, warmup=200.0, observation=2_000.0
        )
        theory = tandem_theoretical_metrics(0.6, 1.0, 1.2)
        self.assertAlmostEqual(theory["W_e2e"], 1.0 / 0.4 + 1.0 / 0.6)
        self.assertAlmostEqual(
            exp["summary"]["W_e2e"]["mean"],
            exp["summary"]["W1"]["mean"] + exp["summary"]["W2"]["mean"],
            places=1,
        )
        self.assertLess(exp["summary"]["X1"]["rel_error_pct"], 10.0)
        self.assertLess(exp["summary"]["X2"]["rel_error_pct"], 10.0)

    def test_adaptive_precision_and_welch_trace_helpers(self):
        rows, audit = run_precision_experiments(
            [SCENARIOS_BY_ID["S02"]],
            initial_replications=2,
            warmup=50.0,
            observation=300.0,
            base_seed=261_000,
            target_rel_half_width=0.05,
            max_replications=4,
            batch_size=2,
            quiet=True,
        )
        self.assertEqual(len(audit), 1)
        self.assertGreaterEqual(audit[0]["final_replications"], 2)
        self.assertLessEqual(audit[0]["final_replications"], 4)
        self.assertEqual(len(rows), audit[0]["final_replications"])

        welch = run_welch_trace(
            SCENARIOS_BY_ID["S03"],
            seeds=[10, 11],
            horizon=400.0,
            bin_width=50.0,
            moving_window=2,
        )
        self.assertEqual(len(welch["bin_centers"]), 8)
        self.assertEqual(len(welch["welch_smoothed_N"]), 8)
        self.assertTrue(all(v >= 0.0 for v in welch["raw_mean_N"]))


if __name__ == "__main__":
    unittest.main()
