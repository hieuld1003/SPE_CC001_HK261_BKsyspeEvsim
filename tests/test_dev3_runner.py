"""Multi-server runner results, CLI, observation windows, and drain regressions."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import unittest

from bkitevsim.core import BkSysCoEventLoop, Event
from bkitevsim.dispatchers import SequentialEventDispatcher
from bkitevsim.models import MMcKQueue, MMcQueue, MMnnQueue
from scenarios.multiserver_sim import main, run_simulation



class MMcTests(unittest.TestCase):
    def test_two_workers_keep_fifo_with_equal_time_completions(self):
        trace = []
        result = run_simulation(
            "mmc", arrival_rate=1, service_rate=1, servers=2, horizon=5,
            deterministic=True, trace=trace.append,
        )
        self.assertEqual([line for line in trace if " start " in line], [
            "t=0 start A", "t=0 start B", "t=1 start C", "t=2 start D",
            "t=3 start E", "t=4 start F",
        ])
        self.assertEqual([line for line in trace if " complete " in line], [
            "t=1 complete A", "t=2 complete B", "t=3 complete D",
            "t=4 complete C", "t=4 complete E", "t=4.5 complete F",
        ])
        self.assertIn("t=0 state Q=3 b=2 N=5", trace)
        self.assertEqual(result["peak_busy"], 2)
        self.assertEqual(result["total"], {
            "offered": 6, "accepted": 6, "rejected": 0, "completed": 6,
        })
        self.assertEqual(result["Pblock"], 0)
        self.assertAlmostEqual(result["Wq"], 8.5 / 6)

    def test_one_worker_preserves_waiting_and_in_service_at_cutoff(self):
        result = run_simulation(
            "mmc", arrival_rate=1, service_rate=1, servers=1, horizon=1,
            deterministic=True,
        )
        self.assertEqual(result["peak_busy"], 1)
        self.assertEqual(result["cutoff"], {"waiting": 3, "in_service": 1, "remaining": 4})
        self.assertEqual(result["total"], {
            "offered": 5, "accepted": 5, "rejected": 0, "completed": 1,
        })
        self.assertEqual(result["accepted_without_start"], 3)
        self.assertEqual(result["wait_samples"], 2)
        self.assertEqual(result["X"], 0)


class MMcKTests(unittest.TestCase):
    def test_total_capacity_blocks_fifth_job_and_preserves_fifo(self):
        trace = []
        result = run_simulation(
            "mmck", arrival_rate=1, service_rate=1, servers=2, capacity=4,
            horizon=5, deterministic=True, trace=trace.append,
        )
        self.assertIn("t=0 state Q=2 b=2 N=4", trace)
        self.assertIn("t=0 arrival E blocked", trace)
        self.assertEqual([line for line in trace if " start " in line], [
            "t=0 start A", "t=0 start B", "t=1 start C", "t=2 start D", "t=3 start F",
        ])
        self.assertEqual([line for line in trace if " complete " in line], [
            "t=1 complete A", "t=2 complete B", "t=3 complete D",
            "t=3.5 complete F", "t=4 complete C",
        ])
        self.assertTrue(all(
            0 <= int(line.rsplit("N=", 1)[1]) <= 4 for line in trace if " state " in line
        ))
        self.assertEqual(result["total"], {
            "offered": 6, "accepted": 5, "rejected": 1, "completed": 5,
        })
        self.assertEqual(result["peak_waiting"], 2)
        self.assertEqual(result["Pblock"], 1 / 6)
        self.assertAlmostEqual(result["Wq"], 0.9)

    def test_invalid_capacity_and_worker_count(self):
        for servers, capacity in [(2, 1), (2, 3.5), (2, True), (0, 4), (True, 4)]:
            with self.subTest(servers=servers, capacity=capacity):
                with self.assertRaises(ValueError):
                    MMcKQueue(1, lambda job: 1, maxServer=servers, K=capacity)


class MMnnTests(unittest.TestCase):
    def test_loss_reuses_free_worker_and_matches_finite_boundary(self):
        trace = []
        options = dict(arrival_rate=1, service_rate=1, servers=2, horizon=5, deterministic=True)
        result = run_simulation("mmnn", **options, trace=trace.append)
        self.assertEqual([line for line in trace if " arrival " in line], [
            "t=0 arrival A accepted", "t=0 arrival B accepted",
            "t=0 arrival C blocked", "t=0 arrival D blocked", "t=0 arrival E blocked",
            "t=1.5 arrival F accepted",
        ])
        self.assertEqual([line for line in trace if " start " in line], [
            "t=0 start A", "t=0 start B", "t=1.5 start F",
        ])
        self.assertEqual([line for line in trace if " complete " in line], [
            "t=1 complete A", "t=2 complete B", "t=2 complete F",
        ])
        self.assertEqual(result["Wq"], 0)
        self.assertEqual(result["peak_waiting"], 0)
        self.assertEqual(result["Pblock"], 0.5)
        self.assertEqual(MMnnQueue(1, lambda job: 1, maxServer=2).capacity, 2)
        finite_trace = []
        self.assertEqual(
            run_simulation("mmck", **options, capacity=2, trace=finite_trace.append), result,
        )
        self.assertEqual(finite_trace, trace)


class StandaloneRunnerTests(unittest.TestCase):
    def test_seed_repeats_trace_and_arrival_stream_is_independent_of_service(self):
        settings = dict(arrival_rate=3, service_rate=1, servers=2, horizon=10, seed=42)
        first_trace, repeat_trace, loss_trace = [], [], []
        first = run_simulation("mmc", **settings, trace=first_trace.append)
        repeat = run_simulation("mmc", **settings, trace=repeat_trace.append)
        loss = run_simulation("mmnn", **settings, trace=loss_trace.append)
        self.assertEqual(first, repeat)
        self.assertEqual(first_trace, repeat_trace)
        first_offers = [line.rsplit(" ", 1)[0] for line in first_trace if " arrival " in line]
        loss_offers = [line.rsplit(" ", 1)[0] for line in loss_trace if " arrival " in line]
        self.assertEqual(first_offers, loss_offers)
        timestamps = [float(line.split(" ", 1)[0][2:]) for line in first_trace]
        self.assertEqual(timestamps, sorted(timestamps))
        self.assertGreater(loss["total"]["rejected"], 0)
        for result in (first, loss):
            counts = result["total"]
            self.assertEqual(counts["offered"], counts["accepted"] + counts["rejected"])
            self.assertEqual(counts["accepted"], counts["completed"] + result["cutoff"]["remaining"])

    def test_window_excludes_cutoff_completion_and_old_admissions_from_wq(self):
        result = run_simulation(
            "mmc", arrival_rate=1, service_rate=1, servers=2, warmup=0.75, horizon=2,
            deterministic=True,
        )
        self.assertEqual(result["window"], {
            "start": 0.75, "end": 2, "duration": 1.25,
            "offered": 1, "accepted": 1, "rejected": 0, "completed": 1,
        })
        self.assertEqual(result["total"]["completed"], 2)
        self.assertEqual(result["wait_samples"], 0)
        self.assertEqual(result["accepted_without_start"], 1)
        self.assertIsNone(result["Wq"])
        self.assertAlmostEqual(result["X"], 0.8)

    def test_zero_arrival_rate_has_no_observed_wait_or_blocking_fraction(self):
        result = run_simulation("mmnn", arrival_rate=0, service_rate=1, servers=2, horizon=10)
        self.assertEqual(result["total"]["offered"], 0)
        self.assertIsNone(result["Wq"])
        self.assertIsNone(result["Pblock"])
        self.assertEqual(result["X"], 0)
        self.assertEqual(result["cutoff"]["remaining"], 0)

    def test_cli_emits_replications_with_distinct_seeds_and_means(self):
        output = StringIO()
        with redirect_stdout(output):
            code = main(["mmnn", "--horizon", "20", "--seed", "21", "--replications", "2"])
        first, second, summary = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(code, 0)
        self.assertEqual([first["seed"], second["seed"]], [21, 22])
        self.assertEqual(summary["replications_with_metric"]["X"], 2)
        self.assertAlmostEqual(summary["replication_means"]["X"], (first["X"] + second["X"]) / 2)

    def test_cli_rejects_invalid_options(self):
        for args, message in [
            (["mmck"], "mmck requires total capacity K"),
            (["mmc", "--capacity", "3"], "capacity K is only configurable for mmck"),
            (["mmc", "--arrival-rate", "-1"], "arrival rate must be"),
            (["mmc", "--service-rate", "0"], "service rate must be"),
            (["mmc", "--warm-up", "1000"], "0 <= warm-up < horizon"),
            (["mmc", "--horizon", "inf"], "0 <= warm-up < horizon"),
            (["mmc", "--replications", "0"], "replications must be"),
        ]:
            with self.subTest(args=args):
                output = StringIO()
                with redirect_stderr(output), self.assertRaises(SystemExit) as error:
                    main(args)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(message, output.getvalue())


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


class SharedContractAuditTests(unittest.TestCase):
    def test_sync_station_reports_missing_coroutine_contract(self):
        station = MMcQueue(1, lambda job: 1, maxServer=1)
        with self.assertRaisesRegex(AttributeError, "coroutine_run"):
            BkSysCoEventLoop().register_lp(station)
        with self.assertRaisesRegex(ValueError, "Unsupported queueing event type: REQUEST"):
            station.handle_event(Event(0, 0, 1, "REQUEST", {"job_id": "A"}))

    def test_cutoff_keeps_job_state_but_current_dispatcher_pops_first_future_event(self):
        station = MMcQueue(1, lambda job: 1, maxServer=1)
        dispatcher = SequentialEventDispatcher(end_time=0)
        dispatcher.register_lp(station)
        dispatcher.schedule_event(Event(0, 0, 1, station.ARRIVAL, {"job_id": "A"}))
        stats = dispatcher.run()
        self.assertEqual(stats["events_processed"], 1)
        self.assertEqual(station.busy_servers, 1)
        self.assertTrue(dispatcher.event_queue.is_empty())

    def test_failed_sampler_leaves_admission_without_a_completion_event(self):
        station = MMcQueue(1, lambda job: 0, maxServer=1)
        dispatcher = SequentialEventDispatcher()
        dispatcher.register_lp(station)
        event = Event(0, 0, 1, station.ARRIVAL, {"job_id": "A"})
        with self.assertRaisesRegex(ValueError, "duration must be positive and finite"):
            station.handle_event(event)
        self.assertEqual((station.queue_length, station.busy_servers), (1, 0))
        self.assertTrue(dispatcher.event_queue.is_empty())
        with self.assertRaisesRegex(ValueError, "Duplicate arrival"):
            station.handle_event(event)


if __name__ == "__main__":
    unittest.main()
