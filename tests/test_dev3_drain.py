import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from scenarios.multiserver_sim import main

from scenarios.multiserver_sim import run_simulation


class DrainTests(unittest.TestCase):
    def test_drain_measures_full_cohort_without_extending_window(self):
        opts = dict(arrival_rate=1, service_rate=1, servers=1, horizon=1, deterministic=True)
        legacy = run_simulation('mmc', **opts)
        full = run_simulation('mmc', **opts, drain=True)
        self.assertEqual(legacy['Wq'], 0.5)
        self.assertEqual(full['Wq'], 3.4)
        self.assertEqual(full['X'], 0)
        self.assertEqual(full['wait_samples'], 5)
        self.assertEqual(full['accepted_without_start_at_cutoff'], 4)
        self.assertEqual(full['cutoff'], {'waiting': 4, 'in_service': 1, 'remaining': 5})
        self.assertEqual(full['total']['completed'], 0)
        self.assertEqual(full['post_drain']['remaining'], 0)
        self.assertEqual(full['post_drain']['total']['completed'], 5)

    def test_all_models_finish_cohort_and_preserve_cutoff_conservation(self):
        for model, options in [('mmc', {}), ('mmck', {'capacity': 4}), ('mmnn', {})]:
            with self.subTest(model=model):
                result = run_simulation(model, arrival_rate=3, service_rate=1, servers=2,
                                        horizon=20, warmup=5, seed=42, drain=True, **options)
                self.assertEqual(result['metrics']['cohort_pending'], 0)
                self.assertEqual(result['wait_samples'], result['window']['accepted'])
                self.assertEqual(result['post_drain']['remaining'], 0)
                t = result['total']
                self.assertEqual(t['accepted'], t['completed'] + result['cutoff']['remaining'])
                self.assertEqual(result['metrics']['departures'], result['window']['completed'])
                self.assertEqual(result, run_simulation(model, arrival_rate=3, service_rate=1,
                                 servers=2, horizon=20, warmup=5, seed=42, drain=True, **options))

    def test_zero_arrivals_remain_undefined_for_customer_ratios(self):
        r = run_simulation('mmnn', arrival_rate=0, service_rate=1, servers=2,
                           horizon=10, drain=True)
        self.assertIsNone(r['Wq'])
        self.assertIsNone(r['Pblock'])
        self.assertEqual(r['X'], 0)

    def test_cli_defaults_to_full_cohort_and_labels_legacy_option(self):
        for extra, expected in [([], 3.4), (["--cutoff-only"], 0.5)]:
            output = StringIO()
            with redirect_stdout(output):
                main(["mmc", "--servers", "1", "--horizon", "1", "--deterministic", *extra])
            result = json.loads(output.getvalue())
            self.assertEqual(result["Wq"], expected)
