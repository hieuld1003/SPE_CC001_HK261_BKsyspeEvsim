import unittest

from bkitevsim.core.event import Event
from bkitevsim.core.logical_process import BkSysLogicalProcess
from bkitevsim.dispatchers.sequential_eventdispatcher import SequentialEventDispatcher
from bkitevsim.models import QueueingLogicalProcess
from tests.test_report import report_case


class ScriptedArrivalSource(BkSysLogicalProcess):
    def __init__(self, lp_id, receiver_id, arrivals):
        super().__init__(lp_id)
        self.receiver_id = receiver_id
        self.arrivals = arrivals

    def initialize(self):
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

    def handle_event(self, event):
        raise AssertionError(f"Unexpected event at source: {event.event_type}")


class QueueingLifecycleTests(unittest.TestCase):
    def test_single_server_admits_blocks_and_serves_fcfs(self):
        arrivals = [(0.0, "A"), (0.0, "B"), (1.0, "C")]
        durations = {"A": 2.0, "B": 3.0}
        offered = []
        starts = []
        completions = []
        states = []
        queue = QueueingLogicalProcess(
            lp_id=1,
            service_time_sampler=durations.__getitem__,
            servers=1,
            capacity=2,
            on_arrival=lambda *values: offered.append(values),
            on_service_start=lambda *values: starts.append(values),
            on_completion=lambda *values: completions.append(values),
            on_state_change=lambda *values: states.append(values),
        )
        source = ScriptedArrivalSource(0, 1, arrivals)
        dispatcher = SequentialEventDispatcher(end_time=5.0)
        dispatcher.register_lp(source)
        dispatcher.register_lp(queue)

        stats = dispatcher.run()

        output = {
            "offered": offered,
            "service_starts": starts,
            "completions": completions,
            "state_changes": states,
            "final_state": (queue.queue_length, queue.busy_servers, queue.system_size),
            "events_processed": stats["events_processed"],
        }
        expected = {
            "offered": [("A", 0.0, True), ("B", 0.0, True), ("C", 1.0, False)],
            "service_starts": [("A", 0.0), ("B", 2.0)],
            "completions": [("A", 2.0), ("B", 5.0)],
            "state_changes": [
                (0.0, 0, 0),
                (0.0, 0, 1),
                (0.0, 1, 1),
                (2.0, 0, 1),
                (5.0, 0, 0),
            ],
            "final_state": (0, 0, 0),
            "events_processed": 5,
        }
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {
                    "arrivals": arrivals,
                    "service_durations": durations,
                    "servers": 1,
                    "capacity": 2,
                },
                expected,
                output,
            )
        )

    def test_finite_multiple_servers_start_jobs_without_waiting(self):
        arrivals = [(0.0, "A"), (0.0, "B"), (0.0, "C")]
        durations = {"A": 2.0, "B": 1.0}
        starts = []
        offered = []
        queue = QueueingLogicalProcess(
            lp_id=1,
            service_time_sampler=durations.__getitem__,
            servers=2,
            capacity=2,
            on_arrival=lambda *values: offered.append(values),
            on_service_start=lambda *values: starts.append(values),
        )
        dispatcher = SequentialEventDispatcher(end_time=2.0)
        dispatcher.register_lp(ScriptedArrivalSource(0, 1, arrivals))
        dispatcher.register_lp(queue)

        stats = dispatcher.run()
        output = {
            "offered": offered,
            "service_starts": starts,
            "events_processed": stats["events_processed"],
            "final_state": (queue.queue_length, queue.busy_servers),
        }
        expected = {
            "offered": [("A", 0.0, True), ("B", 0.0, True), ("C", 0.0, False)],
            "service_starts": [("A", 0.0), ("B", 0.0)],
            "events_processed": 5,
            "final_state": (0, 0),
        }
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {
                    "arrivals": arrivals,
                    "service_durations": durations,
                    "servers": 2,
                    "capacity": 2,
                },
                expected,
                output,
            )
        )

    def test_unlimited_servers_start_each_admitted_job_immediately(self):
        arrivals = [(0.0, "A"), (0.0, "B")]
        durations = {"A": 2.0, "B": 3.0}
        starts = []
        queue = QueueingLogicalProcess(
            lp_id=1,
            service_time_sampler=durations.__getitem__,
            servers=None,
            capacity=None,
            on_service_start=lambda *values: starts.append(values),
        )
        dispatcher = SequentialEventDispatcher(end_time=3.0)
        dispatcher.register_lp(ScriptedArrivalSource(0, 1, arrivals))
        dispatcher.register_lp(queue)

        stats = dispatcher.run()
        output = {
            "service_starts": starts,
            "events_processed": stats["events_processed"],
            "final_state": (queue.queue_length, queue.busy_servers),
        }
        expected = {
            "service_starts": [("A", 0.0), ("B", 0.0)],
            "events_processed": 4,
            "final_state": (0, 0),
        }
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {
                    "arrivals": arrivals,
                    "service_durations": durations,
                    "servers": None,
                    "capacity": None,
                },
                expected,
                output,
            )
        )

    def test_rejects_invalid_server_capacity_and_service_duration(self):
        invalid_configs = [
            {"servers": 0, "capacity": None},
            {"servers": True, "capacity": None},
            {"servers": 2, "capacity": 1},
        ]
        errors = []
        for config in invalid_configs:
            try:
                QueueingLogicalProcess(
                    lp_id=1,
                    service_time_sampler=lambda job_id: 1.0,
                    **config,
                )
            except ValueError as error:
                errors.append(str(error))

        duplicate_queue = QueueingLogicalProcess(
            lp_id=1,
            service_time_sampler=lambda job_id: 1.0,
        )
        duplicate_queue.handle_event(
            Event(0.0, 0, 1, QueueingLogicalProcess.ARRIVAL, {"job_id": "A"})
        )
        try:
            duplicate_queue.handle_event(
                Event(0.0, 0, 1, QueueingLogicalProcess.ARRIVAL, {"job_id": "A"})
            )
        except ValueError as error:
            duplicate_error = str(error)
        else:
            duplicate_error = "not raised"

        invalid_queue = QueueingLogicalProcess(
            lp_id=2,
            service_time_sampler=lambda job_id: float("inf"),
        )
        invalid_duration = "not raised"
        try:
            invalid_queue.handle_event(
                Event(0.0, 0, 2, QueueingLogicalProcess.ARRIVAL, {"job_id": "B"})
            )
        except ValueError as error:
            invalid_duration = str(error)

        wrong_completion_queue = QueueingLogicalProcess(
            lp_id=3,
            service_time_sampler=lambda job_id: 1.0,
        )
        wrong_completion_queue.handle_event(
            Event(0.0, 0, 3, QueueingLogicalProcess.ARRIVAL, {"job_id": "C"})
        )
        try:
            wrong_completion_queue.handle_event(
                Event(
                    0.5,
                    3,
                    3,
                    QueueingLogicalProcess.SERVICE_COMPLETE,
                    {"job_id": "C"},
                )
            )
        except ValueError as error:
            completion_timestamp_error = str(error)
        else:
            completion_timestamp_error = "not raised"

        output = {
            "config_errors": errors,
            "duplicate_arrival": duplicate_error,
            "invalid_service_duration": invalid_duration,
            "wrong_completion_timestamp": completion_timestamp_error,
        }
        expected = {
            "config_errors": [
                "servers must be a positive integer or None",
                "servers must be a positive integer or None",
                "capacity must be at least servers",
            ],
            "duplicate_arrival": "Duplicate arrival for job_id 'A'",
            "invalid_service_duration": "service duration must be positive and finite",
            "wrong_completion_timestamp": "Service completion for job 'C' must occur at 1.0",
        }
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {
                    "invalid_configs": invalid_configs,
                    "duplicate_job_id": "A",
                    "service_duration": "Infinity",
                    "completion_timestamp": 0.5,
                },
                expected,
                output,
            )
        )


if __name__ == "__main__":
    unittest.main()
