"""Dev 4: hand-calculated measurements and real Queue LP callback integration."""
import unittest

from bkitevsim.metrics import MetricsCollector
from bkitevsim.models.queueing import QueueingLogicalProcess
from bkitevsim.core.event import Event
from bkitevsim.core.logical_process import BkSysLogicalProcess
from bkitevsim.dispatchers.sequential_eventdispatcher import SequentialEventDispatcher


class ScriptedSource(BkSysLogicalProcess):
    def __init__(self, lp_id, receiver_id, arrivals):
        super().__init__(lp_id)
        self.receiver_id = receiver_id
        self.arrivals = arrivals

    def initialize(self):
        for t, name in self.arrivals:
            self.send_event(Event(t, self.lp_id, self.receiver_id,
                                  QueueingLogicalProcess.ARRIVAL, {"job_id": name}))

    def handle_event(self, event):
        raise AssertionError(f"Unexpected source event: {event.event_type}")


class MetricsCollectorTests(unittest.TestCase):
    def test_real_queue_lp_callbacks_and_drained_observation_cohort(self):
        # A enters service at t=0 and completes at t=2.
        # B waits from t=0 to 2, completes at 5. C is blocked at t=1.
        # Observe [0,4): Lq=2/4, L=(6/4), U=4/4, X=1/4.
        collector = MetricsCollector(0, 4, servers=1)
        queue = QueueingLogicalProcess(
            lp_id=1, servers=1, capacity=2,
            service_time_sampler={"A": 2.0, "B": 3.0}.__getitem__,
            on_arrival=collector.on_arrival,
            on_service_start=collector.on_service_start,
            on_completion=collector.on_completion,
            on_state_change=collector.on_state_change,
        )
        dispatcher = SequentialEventDispatcher(end_time=5.0)
        dispatcher.register_lp(ScriptedSource(0, 1, [(0, "A"), (0, "B"), (1, "C")]))
        dispatcher.register_lp(queue)
        dispatcher.run()
        result = collector.result()
        for key, expected in {
            "Lq": 0.5, "L": 1.5, "Wq": 1.0, "W": 3.5,
            "X": 0.25, "U": 1.0, "Pblock": 1 / 3,
            "lambda_eff": 0.5,
        }.items():
            self.assertAlmostEqual(result[key], expected, msg=key)
        self.assertEqual((result["offered"], result["admitted"], result["blocked"]),
                         (3, 2, 1))
        self.assertEqual(result["cohort_completed"], 2)

    def test_warmup_state_integrated_and_endpoint_closed(self):
        collector = MetricsCollector(10, 20, servers=1)
        collector.on_state_change(0, 0, 0)
        collector.on_state_change(8, 2, 1)
        collector.on_state_change(15, 0, 0)
        result = collector.result()  # No callback at t=20.
        self.assertAlmostEqual(result["Lq"], 1.0)  # 2 jobs * 5 / 10.
        self.assertAlmostEqual(result["L"], 1.5)
        self.assertAlmostEqual(result["U"], 0.5)
        self.assertEqual(result["X"], 0.0)
        self.assertIsNone(result["Pblock"])

    def test_drain_excluded_from_occupancy_and_throughput(self):
        collector = MetricsCollector(10, 20, servers=1)
        collector.on_state_change(0, 0, 0)
        collector.on_arrival("A", 12, True)
        collector.on_state_change(12, 1, 0)
        collector.on_service_start("A", 14)
        collector.on_state_change(14, 0, 1)
        collector.on_completion("A", 22)
        collector.on_state_change(22, 0, 0)
        result = collector.result()
        self.assertAlmostEqual(result["Lq"], 0.2)
        self.assertAlmostEqual(result["U"], 0.6)
        self.assertAlmostEqual(result["L"], 0.8)
        self.assertAlmostEqual(result["Wq"], 2)
        self.assertAlmostEqual(result["W"], 10)
        self.assertEqual(result["X"], 0)
        self.assertAlmostEqual(result["lambda_eff"], 0.1)

    def test_warmup_job_completion_counts_in_window_departures_not_delays(self):
        collector = MetricsCollector(10, 20, servers=1)
        collector.on_state_change(0, 0, 0)
        collector.on_arrival("warmup", 9, True)
        collector.on_service_start("warmup", 9)
        collector.on_state_change(9, 0, 1)
        collector.on_completion("warmup", 12)
        collector.on_state_change(12, 0, 0)
        result = collector.result()
        self.assertAlmostEqual(result["X"], 0.1)
        self.assertEqual(result["lambda_eff"], 0)
        self.assertIsNone(result["W"])

    def test_infinite_servers_utilization_is_na(self):
        collector = MetricsCollector(0, 4, servers=None)
        collector.on_state_change(0, 0, 1)
        collector.on_state_change(2, 0, 0)
        result = collector.result()
        self.assertIsNone(result["U"])
        self.assertEqual(result["Lq"], 0)
        self.assertAlmostEqual(result["mean_busy_servers"], 0.5)

    def test_missing_drain_is_reported(self):
        collector = MetricsCollector(0, 10, servers=1)
        collector.on_arrival("pending", 2, True)
        with self.assertRaisesRegex(RuntimeError, "drain phase"):
            collector.result()

    def test_reject_backward_timestamps(self):
        collector = MetricsCollector(10, 20, servers=1)
        collector.on_state_change(12, 0, 1)
        with self.assertRaises(ValueError):
            collector.on_state_change(11, 0, 0)


if __name__ == "__main__":
    unittest.main()
