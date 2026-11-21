"""Unified model naming, equivalence, acceptance trace, and 26-scenario runner tests."""
from __future__ import annotations

import contextlib
import csv
import inspect
from io import StringIO
import math
from pathlib import Path
import tempfile
import unittest

import bkitevsim.models as models_pkg
from bkitevsim.core.event import Event
from bkitevsim.core.logical_process import BkSysLogicalProcess
from bkitevsim.dispatchers.sequential_eventdispatcher import SequentialEventDispatcher
from bkitevsim.metrics import (
    MetricsCollector,
    QueueScenario,
    SCENARIOS,
    SCENARIOS_BY_ID,
    confidence_intervals,
    student_t_critical_95,
    summarize_replications,
    theoretical_metrics,
)
from bkitevsim.models import (
    ExponentialServiceSampler,
    MM1KQueue,
    MM1Queue,
    MMInfQueue,
    MMcKQueue,
    MMcQueue,
    MMnnQueue,
    PoissonArrivalLP,
    QueueingLogicalProcess,
)
from scenarios.queueing_experiment import main, run_replication


class _ScriptedSource(BkSysLogicalProcess):
    def __init__(self, lp_id: int, receiver_id: int, arrivals: list[tuple[float, str]]):
        super().__init__(lp_id)
        self.receiver_id = receiver_id
        self.arrivals = arrivals

    def initialize(self) -> None:
        for timestamp, job_id in self.arrivals:
            self.send_event(
                Event(
                    timestamp=timestamp,
                    sender_id=self.lp_id,
                    receiver_id=self.receiver_id,
                    event_type=QueueingLogicalProcess.ARRIVAL,
                    payload={"job_id": job_id},
                )
            )

    def handle_event(self, event: Event) -> None:
        raise AssertionError(f"Unexpected event at scripted source: {event.event_type}")


class UnifiedModelsAndExperimentTests(unittest.TestCase):
    def test_single_canonical_class_names_and_parameter_signatures(self):
        canonical = {
            "MM1Queue",
            "MM1KQueue",
            "MMInfQueue",
            "MMcQueue",
            "MMcKQueue",
            "MMnnQueue",
        }
        self.assertTrue(canonical.issubset(set(models_pkg.__all__)))
        for legacy in ("MM1", "MM1K", "MMInfinity", "MMc", "MMcK", "MMnn"):
            self.assertNotIn(legacy, models_pkg.__all__)
            self.assertFalse(hasattr(models_pkg, legacy))

        expected_callbacks = (
            "on_arrival",
            "on_service_start",
            "on_completion",
            "on_state_change",
        )
        for cls in (MM1Queue, MM1KQueue, MMInfQueue, MMcQueue, MMcKQueue, MMnnQueue):
            params = inspect.signature(cls.__init__).parameters
            for cb in expected_callbacks:
                self.assertIn(cb, params, msg=f"{cls.__name__} missing {cb}")
                self.assertEqual(params[cb].kind, inspect.Parameter.KEYWORD_ONLY)

        sampler = lambda job_id: 1.0
        self.assertEqual(MM1KQueue(1, sampler, K=5).capacity, 5)
        self.assertEqual(MM1KQueue(1, sampler, 5).capacity, 5)
        self.assertEqual(MMcQueue(1, sampler, maxServer=3).servers, 3)
        self.assertEqual(MMcKQueue(1, sampler, maxServer=2, K=6).capacity, 6)
        self.assertEqual(MMnnQueue(1, sampler, maxServer=4).capacity, 4)

        with self.assertRaises(TypeError):
            MM1KQueue(1, sampler, k=5)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            MMcQueue(1, sampler, servers=3)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            MMcKQueue(1, sampler, maxServer=2, k=6)  # type: ignore[call-arg]

    def test_spec_section_11_2_deterministic_acceptance_trace(self):
        """Verify the hand-calculated M/M/1/K (K=2) trace from Spec Section 11.2."""
        collector = MetricsCollector(observation_start=0.0, observation_end=10.0, servers=1)
        durations = {"A": 5.0, "B": 4.0}
        queue = MM1KQueue(
            1,
            durations.__getitem__,
            K=2,
            on_arrival=collector.on_arrival,
            on_service_start=collector.on_service_start,
            on_completion=collector.on_completion,
            on_state_change=collector.on_state_change,
        )
        dispatcher = SequentialEventDispatcher(end_time=float("inf"))
        dispatcher.register_lp(_ScriptedSource(0, 1, [(0.0, "A"), (1.0, "B"), (2.0, "C")]))
        dispatcher.register_lp(queue)
        dispatcher.run()

        result = collector.result()
        self.assertEqual((result["offered"], result["admitted"], result["blocked"]), (3, 2, 1))
        for key, expected in {
            "Lq": 0.4,
            "L": 1.3,
            "Wq": 2.0,
            "W": 6.5,
            "X": 0.2,
            "U": 0.9,
            "Pblock": 1.0 / 3.0,
            "lambda_eff": 0.2,
        }.items():
            self.assertAlmostEqual(result[key], expected, msg=key)

    def test_model_equivalence_single_vs_multiserver_on_shared_streams(self):
        """Spec Table 11.1: MMcQueue(c=1)==MM1Queue, MMcKQueue(c=1)==MM1KQueue, MMcKQueue(K=c)==MMnnQueue."""
        pairs = [
            (
                lambda sampler, c: MM1Queue(1, sampler, **c),
                lambda sampler, c: MMcQueue(1, sampler, maxServer=1, **c),
                0.7,
                1,
            ),
            (
                lambda sampler, c: MM1KQueue(1, sampler, K=5, **c),
                lambda sampler, c: MMcKQueue(1, sampler, maxServer=1, K=5, **c),
                1.2,
                1,
            ),
            (
                lambda sampler, c: MMnnQueue(1, sampler, maxServer=3, **c),
                lambda sampler, c: MMcKQueue(1, sampler, maxServer=3, K=3, **c),
                2.5,
                3,
            ),
        ]
        for left_factory, right_factory, rate, servers in pairs:
            outputs = []
            for factory in (left_factory, right_factory):
                trace = []
                collector = MetricsCollector(10.0, 60.0, servers=servers)

                def _wrap_arrival(job_id, t, admitted, col=collector, tr=trace):
                    tr.append(("ARRIVAL", job_id, t, admitted))
                    col.on_arrival(job_id, t, admitted)

                def _wrap_start(job_id, t, col=collector, tr=trace):
                    tr.append(("START", job_id, t))
                    col.on_service_start(job_id, t)

                def _wrap_complete(job_id, t, col=collector, tr=trace):
                    tr.append(("COMPLETE", job_id, t))
                    col.on_completion(job_id, t)

                callbacks = {
                    "on_arrival": _wrap_arrival,
                    "on_service_start": _wrap_start,
                    "on_completion": _wrap_complete,
                    "on_state_change": collector.on_state_change,
                }
                source = PoissonArrivalLP(0, 1, rate, 60.0, seed=101, inclusive_end=False)
                sampler = ExponentialServiceSampler(1.0, seed=202)
                queue = factory(sampler, callbacks)
                dispatcher = SequentialEventDispatcher(end_time=float("inf"))
                dispatcher.register_lp(source)
                dispatcher.register_lp(queue)
                dispatcher.run()
                outputs.append((trace, collector.result()))
            self.assertEqual(outputs[0][0], outputs[1][0])
            self.assertEqual(outputs[0][1], outputs[1][1])

    def test_poisson_arrival_lp_exclusive_end_time(self):
        source = PoissonArrivalLP(0, 1, 1.0, 5.0, seed=7, inclusive_end=False)
        with self.assertRaises(ValueError):
            source.handle_event(Event(5.0, 0, 0, PoissonArrivalLP.GENERATE))
        with self.assertRaises(ValueError):
            PoissonArrivalLP(0, 1, 1.0, 5.0, seed=7, inclusive_end="no")  # type: ignore[arg-type]

    def test_scenario_matrix_and_theoretical_references(self):
        self.assertEqual(len(SCENARIOS), 26)
        self.assertEqual(
            (SCENARIOS_BY_ID["S03"].model, SCENARIOS_BY_ID["S03"].load),
            ("M/M/1", 0.9),
        )
        self.assertEqual(
            (SCENARIOS_BY_ID["S26"].servers, SCENARIOS_BY_ID["S26"].capacity),
            (4, 14),
        )
        self.assertAlmostEqual(theoretical_metrics(SCENARIOS_BY_ID["S02"])["Wq"], 1.5)
        self.assertAlmostEqual(theoretical_metrics(SCENARIOS_BY_ID["S11"])["Pblock"], 0.2)
        self.assertAlmostEqual(theoretical_metrics(SCENARIOS_BY_ID["S15"])["Wq"], 0.5625)
        self.assertIsNone(theoretical_metrics(SCENARIOS_BY_ID["S10"])["U"])

    def test_unified_runner_determinism_and_all_26_scenarios_drain(self):
        first = run_replication(SCENARIOS_BY_ID["S04"], seed=121, warmup=2.0, observation=20.0)
        second = run_replication(SCENARIOS_BY_ID["S04"], seed=121, warmup=2.0, observation=20.0)
        third = run_replication(SCENARIOS_BY_ID["S04"], seed=122, warmup=2.0, observation=20.0)
        self.assertEqual(first, second)
        self.assertNotEqual(first["events_processed"], 0)
        self.assertNotEqual(first, third)

        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario.scenario_id):
                row = run_replication(
                    scenario,
                    seed=1000 + int(scenario.scenario_id[1:]),
                    warmup=1.0,
                    observation=5.0,
                )
                self.assertEqual(row["offered"], row["admitted"] + row["blocked"])
                self.assertEqual(row["cohort_pending"], 0)
                self.assertIn("little_law_L_gap", row)
                self.assertIn("little_law_Lq_gap", row)
                if scenario.model == "M/M/inf":
                    self.assertIsNone(row["U"])
                    self.assertEqual(row["Lq"], 0.0)

    def test_experiment_cli_writes_run_and_summary_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "pilot.csv"
            buffer = StringIO()
            with contextlib.redirect_stdout(buffer):
                code = main(
                    [
                        "--scenario", "S02",
                        "--scenario", "S15",
                        "--replications", "2",
                        "--warmup", "5",
                        "--observation", "20",
                        "--seed", "261000",
                        "--output", str(out_path),
                        "--quiet",
                    ]
                )
            self.assertEqual(code, 0)
            summary_path = out_path.with_name("pilot_summary.csv")
            self.assertTrue(out_path.exists())
            self.assertTrue(summary_path.exists())
            with out_path.open(encoding="utf-8") as fh:
                run_rows = list(csv.DictReader(fh))
            with summary_path.open(encoding="utf-8") as fh:
                summary_rows = list(csv.DictReader(fh))
            self.assertEqual(len(run_rows), 4)
            self.assertEqual(len(summary_rows), 2)
            self.assertIn("Wq_theory_in_95_ci", summary_rows[0])
            self.assertIn("Wq_relative_error_percent", summary_rows[0])
            self.assertIn("little_law_L_gap_mean", summary_rows[0])

        s02 = SCENARIOS_BY_ID["S02"]
        theory = theoretical_metrics(s02)
        synth = {
            "scenario_id": "S02",
            "little_law_L_gap": 0.0,
            "little_law_Lq_gap": 0.0,
            **theory,
        }
        summarized = summarize_replications([synth, synth])[0]
        self.assertTrue(summarized["Wq_theory_in_95_ci"])
        self.assertEqual(summarized["Wq_relative_error_percent"], 0.0)

    def test_student_t_confidence_intervals_nonconstant_replications(self):
        expected_criticals = {
            2: 12.706204736174696,   # df=1
            10: 2.2621571627409915,  # df=9
            32: 2.0395134463964077,  # df=31
            100: 1.9842169515086827, # df=99
        }
        for n, expected_t in expected_criticals.items():
            with self.subTest(replications=n):
                values = [float(i + (i % 3)) for i in range(n)]
                mean = sum(values) / n
                s = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
                expected_half_width = expected_t * s / math.sqrt(n)
                self.assertAlmostEqual(student_t_critical_95(n - 1), expected_t, places=7)

                ci = confidence_intervals({"Wq": values})["Wq"]
                self.assertAlmostEqual(ci["mean"], mean, places=10)
                self.assertAlmostEqual((ci["high"] - ci["low"]) / 2.0, expected_half_width, places=7)
                if n > 30:
                    normal_half_width = 1.96 * s / math.sqrt(n)
                    self.assertGreater((ci["high"] - ci["low"]) / 2.0, normal_half_width)

    def test_summarize_replications_derives_and_groups_by_actual_parameters(self):
        # S02 label reused with mu=2.0 instead of default mu=1.0 -> Wq_theory = 3/14 ≈ 0.214286.
        custom_s02 = QueueScenario("S02", "M/M/1", 0.6, 2.0, 1, None, 0.3)
        custom_rows = [
            run_replication(custom_s02, seed=10 + i, warmup=2.0, observation=10.0)
            for i in range(2)
        ]
        # Second group also using S02 but default mu=1.0, plus a completely custom scenario ID.
        default_s02 = SCENARIOS_BY_ID["S02"]
        default_row = run_replication(default_s02, seed=20, warmup=2.0, observation=10.0)
        brand_new = QueueScenario("CUSTOM_MM2", "M/M/c", 1.5, 1.5, 2, None, 0.5)
        brand_new_row = run_replication(brand_new, seed=30, warmup=2.0, observation=10.0)

        summary = summarize_replications([*custom_rows, default_row, brand_new_row])
        self.assertEqual(len(summary), 3)

        by_key = {(row["scenario_id"], row["service_rate"]): row for row in summary}
        s02_custom_summary = by_key[("S02", 2.0)]
        self.assertEqual(s02_custom_summary["replications"], 2)
        self.assertEqual(s02_custom_summary["arrival_rate"], 0.6)
        self.assertEqual(s02_custom_summary["service_rate"], 2.0)
        self.assertAlmostEqual(s02_custom_summary["load"], 0.3)
        self.assertAlmostEqual(s02_custom_summary["Wq_theory"], 3.0 / 14.0)

        s02_default_summary = by_key[("S02", 1.0)]
        self.assertEqual(s02_default_summary["replications"], 1)
        self.assertAlmostEqual(s02_default_summary["Wq_theory"], 1.5)

        custom_id_summary = by_key[("CUSTOM_MM2", 1.5)]
        self.assertEqual(custom_id_summary["model"], "M/M/c")
        self.assertAlmostEqual(custom_id_summary["load"], 0.5)

        bad_load_row = dict(custom_rows[0], load=0.99)
        with self.assertRaises(ValueError):
            summarize_replications([bad_load_row])


if __name__ == "__main__":
    unittest.main()
