"""Dev 2's ten specified queue scenarios and essential event-order edge cases."""

import contextlib
import random
import unittest
from io import StringIO
from unittest.mock import patch

from bkitevsim.core.event import Event
from bkitevsim.core.logical_process import BkSysLogicalProcess
from bkitevsim.models import (
    MM1Queue as ExportedMM1Queue, MM1KQueue as ExportedMM1KQueue,
    MMInfQueue as ExportedMMInfQueue,
    PoissonArrivalLP as ExportedPoissonArrivalLP,
    ExponentialServiceSampler as ExportedExponentialServiceSampler,
)
from bkitevsim.models.single_queue import (
    MM1Queue as ModelMM1Queue, MM1KQueue as ModelMM1KQueue, MMInfQueue as ModelMMInfQueue,
)
from bkitevsim.models.common import ExponentialServiceSampler, PoissonArrivalLP
from scenarios.singleserver import (
    MM1Queue, MM1KQueue, MMInfQueue, MM1KRunResult, MM1RunResult, MMInfinityRunResult,
    QueueObserver, TraceRecord, run_mm1, run_mm1k, run_mm_infinity,
)
from scenarios.singleserver.cli import main


# Table 8.1, S01-S10. Finite-horizon implementation checks use T=100 and seed=42.
SCENARIOS = {
    "S01": (run_mm1, 0.3, None),
    "S02": (run_mm1, 0.6, None),
    "S03": (run_mm1, 0.9, None),
    "S04": (run_mm1k, 0.6, 5),
    "S05": (run_mm1k, 1.2, 5),
    "S06": (run_mm1k, 0.6, 20),
    "S07": (run_mm1k, 1.2, 20),
    "S08": (run_mm_infinity, 0.5, None),
    "S09": (run_mm_infinity, 2.0, None),
    "S10": (run_mm_infinity, 4.0, None),
}


class RecordingObserver:
    def __init__(self):
        self.lifecycle = []
        self.states = []

    def on_arrival(self, job_id, timestamp, admitted):
        self.lifecycle.append((timestamp, "ARRIVAL", job_id, admitted))

    def on_service_start(self, job_id, timestamp):
        self.lifecycle.append((timestamp, "SERVICE_START", job_id, None))

    def on_completion(self, job_id, timestamp):
        self.lifecycle.append((timestamp, "SERVICE_COMPLETE", job_id, None))

    def on_state_change(self, timestamp, waiting, busy):
        self.states.append((timestamp, waiting, busy))


class ScriptedSource(BkSysLogicalProcess):
    arrivals = []
    late_arrival = None

    def __init__(self, lp_id, receiver_id, lambda_rate, end_time, seed):
        super().__init__(lp_id)
        self.receiver_id = receiver_id

    def initialize(self):
        for timestamp, job_id in self.arrivals:
            self.send_event(Event(timestamp, self.lp_id, self.receiver_id,
                                  "ARRIVAL", {"job_id": job_id}))
        if self.late_arrival is not None:
            wake_time, _, _ = self.late_arrival
            self.send_event(Event(wake_time, self.lp_id, self.lp_id, "LATE"))

    def handle_event(self, event):
        _, timestamp, job_id = self.late_arrival
        self.send_event(Event(timestamp, self.lp_id, self.receiver_id,
                              "ARRIVAL", {"job_id": job_id}))


class ScriptedSampler:
    durations = {}
    calls = []

    def __init__(self, mu, seed):
        pass

    def __call__(self, job_id):
        self.calls.append(job_id)
        return self.durations[job_id]


class Dev2ScenarioTests(unittest.TestCase):
    def check_scenario(self, scenario_id):
        run, rate, k = SCENARIOS[scenario_id]
        args = (rate, 1.0, *(() if k is None else (k,)), 100.0, 42)
        observer = RecordingObserver()
        result = run(*args, trace=True, observer=observer)
        self.assertEqual(result, run(*args, trace=True))
        self.assertEqual((result.lambda_rate, result.mu, result.end_time, result.seed),
                         (rate, 1.0, 100.0, 42))
        self.assertLessEqual(result.final_dispatcher_time, result.end_time)
        self.assertEqual(result.offered_jobs, result.admitted_jobs + result.blocked_jobs)
        self.assertEqual(result.admitted_jobs,
                         result.completed_jobs + result.waiting_jobs_at_end
                         + result.busy_servers_at_end)
        self.assertEqual(result.started_jobs,
                         result.completed_jobs + result.busy_servers_at_end)
        for value in (result.offered_jobs, result.admitted_jobs, result.blocked_jobs,
                      result.started_jobs, result.completed_jobs,
                      result.waiting_jobs_at_end, result.busy_servers_at_end,
                      result.max_busy_servers, result.dispatcher_events_processed):
            self.assertGreaterEqual(value, 0)
        self.assertEqual(observer.lifecycle, [
            (r.timestamp, r.event_type, r.job_id, r.admitted) for r in result.trace
        ])
        self.assertTrue(all(isinstance(r, TraceRecord) for r in result.trace))
        self.assertTrue(all(0 < r.timestamp <= 100.0 for r in result.trace))
        self.assertEqual(result.trace[0].timestamp,
                         random.Random(42).expovariate(rate))
        arrivals = [r for r in result.trace if r.event_type == "ARRIVAL"]
        starts = [r for r in result.trace if r.event_type == "SERVICE_START"]
        self.assertEqual(len(arrivals), result.offered_jobs)
        self.assertEqual(len(starts), result.started_jobs)
        self.assertEqual(len({r.job_id for r in arrivals}), result.offered_jobs)
        self.assertEqual([r.job_id for r in arrivals],
                         [f"0-{i}" for i in range(1, result.offered_jobs + 1)])
        service_rng = random.Random(43)
        sampled_durations = {r.job_id: service_rng.expovariate(1.0) for r in starts}
        service_starts = {r.job_id: r.timestamp for r in starts}
        for completion in (r for r in result.trace if r.event_type == "SERVICE_COMPLETE"):
            self.assertEqual(completion.timestamp,
                             service_starts[completion.job_id]
                             + sampled_durations[completion.job_id])
        self.assertTrue(all(waiting >= 0 and busy >= 0 for _, waiting, busy
                            in observer.states))

        if run is run_mm1:
            self.assertIsInstance(result, MM1RunResult)
            self.assertEqual((result.servers, result.capacity, result.blocked_jobs),
                             (1, None, 0))
            self.assertTrue(all(busy <= 1 for _, _, busy in observer.states))
        elif run is run_mm1k:
            self.assertIsInstance(result, MM1KRunResult)
            self.assertEqual((result.servers, result.capacity, result.k), (1, k, k))
            self.assertTrue(all(busy <= 1 and waiting + busy <= k
                                for _, waiting, busy in observer.states))
            rejected = {r.job_id for r in arrivals if r.admitted is False}
            self.assertFalse(rejected.intersection(r.job_id for r in starts))
            self.assertEqual(result.blocking_probability,
                             result.blocked_jobs / result.offered_jobs)
            if scenario_id in ("S05", "S07"):
                self.assertGreater(result.blocked_jobs, 0)
        else:
            self.assertIsInstance(result, MMInfinityRunResult)
            self.assertEqual((result.servers, result.capacity, result.blocked_jobs,
                              result.waiting_jobs_at_end), (None, None, 0, 0))
            self.assertTrue(all(waiting == 0 for _, waiting, _ in observer.states))
            self.assertEqual(result.started_jobs, result.admitted_jobs)
            self.assertEqual([(r.timestamp, r.job_id) for r in arrivals],
                             [(r.timestamp, r.job_id) for r in starts])
            self.assertGreaterEqual(result.max_busy_servers, 2)

    def test_s01_mm1(self):
        self.check_scenario("S01")

    def test_s02_mm1(self):
        self.check_scenario("S02")

    def test_s03_mm1(self):
        self.check_scenario("S03")

    def test_s04_mm1k(self):
        self.check_scenario("S04")

    def test_s05_mm1k(self):
        self.check_scenario("S05")

    def test_s06_mm1k(self):
        self.check_scenario("S06")

    def test_s07_mm1k(self):
        self.check_scenario("S07")

    def test_s08_mminfinity(self):
        self.check_scenario("S08")

    def test_s09_mminfinity(self):
        self.check_scenario("S09")

    def test_s10_mminfinity(self):
        self.check_scenario("S10")

    def scripted_run(self, run, arrivals, durations, end_time, k=None, late=None):
        calls = []
        with patch.object(ScriptedSource, "arrivals", arrivals), patch.object(
            ScriptedSource, "late_arrival", late
        ), patch.object(ScriptedSampler, "durations", durations), patch.object(
            ScriptedSampler, "calls", calls
        ), patch("scenarios.singleserver.runner.PoissonArrivalLP", ScriptedSource), patch(
            "scenarios.singleserver.runner.ExponentialServiceSampler", ScriptedSampler
        ):
            args = (0.6, 1.0, *(() if k is None else (k,)), end_time, 42)
            result = run(*args, trace=True)
        return result, calls

    def test_mm1_fifo(self):
        result, calls = self.scripted_run(
            run_mm1, [(0.0, "A"), (0.5, "B"), (0.6, "C")],
            {"A": 2.0, "B": 1.0, "C": 1.0}, 4.0,
        )
        self.assertEqual(calls, ["A", "B", "C"])
        self.assertEqual([(r.timestamp, r.event_type, r.job_id) for r in result.trace], [
            (0.0, "ARRIVAL", "A"), (0.0, "SERVICE_START", "A"),
            (0.5, "ARRIVAL", "B"), (0.6, "ARRIVAL", "C"),
            (2.0, "SERVICE_COMPLETE", "A"), (2.0, "SERVICE_START", "B"),
            (3.0, "SERVICE_COMPLETE", "B"), (3.0, "SERVICE_START", "C"),
            (4.0, "SERVICE_COMPLETE", "C"),
        ])

    def test_mm1k_full_capacity_k1_and_k2(self):
        k1, calls = self.scripted_run(
            run_mm1k, [(0.0, "A"), (0.5, "B")], {"A": 2.0}, 1.0, k=1,
        )
        self.assertEqual((k1.admitted_jobs, k1.blocked_jobs), (1, 1))
        self.assertEqual(calls, ["A"])
        k2, calls = self.scripted_run(
            run_mm1k, [(0.0, "A"), (0.5, "B"), (0.6, "C")],
            {"A": 2.0, "B": 1.0}, 3.0, k=2,
        )
        self.assertEqual((k2.admitted_jobs, k2.blocked_jobs), (2, 1))
        self.assertEqual(calls, ["A", "B"])
        self.assertFalse(next(r.admitted for r in k2.trace if r.job_id == "C"))

    def test_mminfinity_immediate_overlap_and_completion_order(self):
        result, calls = self.scripted_run(
            run_mm_infinity, [(0.0, "A"), (0.5, "B"), (0.6, "C")],
            {"A": 3.0, "B": 0.4, "C": 1.0}, 3.0,
        )
        self.assertEqual(calls, ["A", "B", "C"])
        self.assertEqual([(r.timestamp, r.job_id) for r in result.trace
                          if r.event_type == "SERVICE_START"],
                         [(0.0, "A"), (0.5, "B"), (0.6, "C")])
        self.assertEqual([r.job_id for r in result.trace
                          if r.event_type == "SERVICE_COMPLETE"], ["B", "C", "A"])
        self.assertEqual((result.max_busy_servers, result.waiting_jobs_at_end,
                          result.blocked_jobs), (3, 0, 0))

    def test_end_time_and_same_timestamp_order(self):
        result, _ = self.scripted_run(
            run_mm1, [(9.0, "A"), (10.0, "B"), (11.0, "C")], {"A": 3.0}, 10.0,
        )
        self.assertEqual([r.timestamp for r in result.trace], [9.0, 9.0, 10.0])
        self.assertEqual((result.offered_jobs, result.completed_jobs,
                          result.waiting_jobs_at_end, result.busy_servers_at_end),
                         (2, 0, 1, 1))
        early, _ = self.scripted_run(
            run_mm1k, [(0.0, "A"), (2.0, "B")], {"A": 2.0}, 2.0, k=1,
        )
        self.assertEqual([(r.event_type, r.job_id) for r in early.trace[-2:]],
                         [("ARRIVAL", "B"), ("SERVICE_COMPLETE", "A")])
        self.assertFalse(next(r.admitted for r in early.trace if r.job_id == "B"))
        late, _ = self.scripted_run(
            run_mm1k, [(0.0, "A")], {"A": 2.0, "B": 1.0}, 2.0,
            k=1, late=(1.0, 2.0, "B"),
        )
        self.assertEqual([(r.event_type, r.job_id) for r in late.trace[-3:]],
                         [("SERVICE_COMPLETE", "A"), ("ARRIVAL", "B"),
                          ("SERVICE_START", "B")])

    def test_essential_parameters_and_public_imports(self):
        self.assertEqual({cls.__name__ for cls in (MM1Queue, MM1KQueue, MMInfQueue)},
                         {"MM1Queue", "MM1KQueue", "MMInfQueue"})
        self.assertIs(MM1Queue, ModelMM1Queue)
        self.assertIs(MM1KQueue, ModelMM1KQueue)
        self.assertIs(MMInfQueue, ModelMMInfQueue)
        self.assertIs(ExportedMM1Queue, ModelMM1Queue)
        self.assertIs(ExportedMM1KQueue, ModelMM1KQueue)
        self.assertIs(ExportedMMInfQueue, ModelMMInfQueue)
        self.assertIs(ExportedPoissonArrivalLP, PoissonArrivalLP)
        self.assertIs(ExportedExponentialServiceSampler, ExponentialServiceSampler)
        self.assertTrue(hasattr(QueueObserver, "on_state_change"))
        self.assertEqual(ExponentialServiceSampler(1.0, 43)("A"),
                         random.Random(43).expovariate(1.0))
        self.assertEqual(PoissonArrivalLP(0, 1, 1.0, 2.0, 42).ARRIVAL, "ARRIVAL")
        for bad in (0, -1, float("nan"), float("inf"), True, "1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    run_mm1(bad, 1.0, 20.0, 42)
                with self.assertRaises(ValueError):
                    run_mm_infinity(0.6, bad, 20.0, 42)
                with self.assertRaises(ValueError):
                    run_mm1(0.6, 1.0, bad, 42)
        with self.assertRaises(ValueError):
            run_mm1k(0.6, 1.0, 0, 20.0, 42)
        with self.assertRaises(ValueError):
            run_mm1(0.6, 1.0, 20.0, True)

    def test_unified_cli(self):
        common = ["--lambda-rate", "0.6", "--mu", "1", "--end-time", "2", "--seed", "42"]
        for model, extra in (("mm1", []), ("mm1k", ["--k", "5"]),
                             ("mminfinity", [])):
            with self.subTest(model=model):
                output = StringIO()
                with contextlib.redirect_stdout(output):
                    main(["--model", model, *common, *extra, "--trace"])
                self.assertIn("Run summary:", output.getvalue())
                self.assertIn("Event Trace:", output.getvalue())


if __name__ == "__main__":
    unittest.main()
