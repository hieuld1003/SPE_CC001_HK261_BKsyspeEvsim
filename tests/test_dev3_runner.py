from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import unittest

from bkitevsim.core import BkSysCoEventLoop, Event
from bkitevsim.dispatchers import SequentialEventDispatcher
from bkitevsim.models import MMcQueue
from scenarios.multiserver_sim import main, run_simulation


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
