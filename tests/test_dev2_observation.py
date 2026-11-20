import random
import unittest
from unittest.mock import patch

from bkitevsim.metrics import MetricsCollector
from bkitevsim.models.common import PoissonArrivalLP
from scenarios.singleserver.runner import run_observation, _run_queue_model
from bkitevsim.models import MM1
from test_dev2_scenarios import ScriptedSource, ScriptedSampler


class ObservationTests(unittest.TestCase):
    def test_full_cohort_includes_jobs_starting_and_finishing_after_window(self):
        collector = MetricsCollector(0, 1, 1)
        durations = dict(zip('ABCDE', (1, 2, 3, 1, 1)))
        # Scripted source accepts the observation-only boundary keyword.
        class Source(ScriptedSource):
            def __init__(self, *args, inclusive_end=False):
                super().__init__(*args)
        with patch.object(Source, 'arrivals', [(0, j) for j in 'ABCDE']), \
             patch.object(ScriptedSampler, 'durations', durations), \
             patch('scenarios.singleserver.runner.PoissonArrivalLP', Source), \
             patch('scenarios.singleserver.runner.ExponentialServiceSampler', ScriptedSampler):
            result = _run_queue_model(1, 1, 1, 42, False, MM1, collector, drain=True)
        metrics = collector.result()
        self.assertEqual(metrics['Wq'], 3.4)
        self.assertEqual(metrics['cohort_completed'], 5)
        self.assertEqual(metrics['X'], 0)
        self.assertEqual(result.completed_jobs, 5)
        self.assertEqual(result.waiting_jobs_at_end + result.busy_servers_at_end, 0)

    def test_seed_pairs_are_reproducible_and_do_not_overlap_adjacent_replications(self):
        first = run_observation('mm1', 0.6, 1, 20, 42, observation_start=2)
        self.assertEqual(first, run_observation('mm1', 0.6, 1, 20, 42, observation_start=2))
        next_run = run_observation('mm1', 0.6, 1, 20, 43, observation_start=2)
        self.assertTrue({first.arrival_seed, first.service_seed}.isdisjoint(
            {next_run.arrival_seed, next_run.service_seed}))

    def test_all_models_drain_and_report_consistent_metrics(self):
        for model, options in [('mm1', {}), ('mm1k', {'k': 3}), ('mminfinity', {})]:
            with self.subTest(model=model):
                measured = run_observation(model, 2, 1, 20, 42, observation_start=5, **options)
                m = measured.metrics
                self.assertEqual(m['offered'], m['admitted'] + m['blocked'])
                self.assertEqual(m['cohort_completed'], m['admitted'])
                self.assertEqual(m['cohort_pending'], 0)
                self.assertEqual(measured.run.busy_servers_at_end, 0)

    def test_half_open_source_keeps_legacy_boundary_default(self):
        for inclusive_end, expected in [(True, 1), (False, 0)]:
            source = PoissonArrivalLP(0, 1, 1, 1, 42, inclusive_end=inclusive_end)
            events = []
            source.send_event = events.append
            with patch.object(source.rng, 'expovariate', return_value=1):
                source.initialize()
            self.assertEqual(len(events), expected)
