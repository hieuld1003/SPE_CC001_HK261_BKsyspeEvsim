import unittest

from bkitevsim.core.event import Event
from bkitevsim.core.logical_coProcess import BkSysCoEventLoop, BkSysCoLogicalProcess
from bkitevsim.core.logical_process import BkSysLogicalProcess
from bkitevsim.dispatchers.sequential_eventdispatcher import (
    DistributedEventDispatcher,
    SequentialEventDispatcher,
)
from bkitevsim.queues.ladder_queue import LadderQueue
from tests.test_report import report_case


class RecordingLP(BkSysLogicalProcess):
    def __init__(self, lp_id, events=None, processed=None):
        super().__init__(lp_id)
        self.events = events or []
        self.processed = processed if processed is not None else []

    def initialize(self):
        for timestamp, receiver_id, payload in self.events:
            self.send_event(
                Event(
                    timestamp=timestamp,
                    sender_id=self.lp_id,
                    receiver_id=receiver_id,
                    event_type="TEST",
                    payload=payload,
                )
            )

    def handle_event(self, event):
        self.processed.append((event.timestamp, event.payload))


class RecordingCoLP(BkSysCoLogicalProcess):
    def __init__(self, lp_id, events):
        super().__init__(lp_id)
        self.events = events
        self.processed = []

    async def coroutine_run(self):
        for timestamp, payload in self.events:
            self.send_event(
                Event(timestamp, self.lp_id, self.lp_id, "TEST", payload=payload)
            )

    def handle_event(self, event):
        self.processed.append((event.timestamp, event.payload))


class SequentialEventDispatcherTests(unittest.TestCase):
    def test_dispatches_in_timestamp_order_through_rollover(self):
        expected = [1.0, 1024.0, 1025.0, 11000.0]
        lp = RecordingLP(
            0,
            events=[(timestamp, 0, timestamp) for timestamp in reversed(expected)],
        )
        dispatcher = SequentialEventDispatcher(end_time=11000.0)
        dispatcher.register_lp(lp)

        stats = dispatcher.run()

        output = {
            "timestamps": [timestamp for timestamp, _ in lp.processed],
            "events_processed": stats["events_processed"],
            "queue_type": type(dispatcher.event_queue).__name__,
        }
        expected_output = {
            "timestamps": expected,
            "events_processed": len(expected),
            "queue_type": "LadderQueue",
        }
        self.assertIsInstance(dispatcher.event_queue, LadderQueue)
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {
                    "scheduled_timestamps": list(reversed(expected)),
                    "end_time": 11000.0,
                },
                expected_output,
                output,
            )
        )

    def test_includes_event_at_end_time_and_excludes_later_events(self):
        lp = RecordingLP(
            0,
            events=[(3.0, 0, "after"), (2.0, 0, "at-end"), (1.0, 0, "before")],
        )
        dispatcher = SequentialEventDispatcher(end_time=2.0)
        dispatcher.register_lp(lp)

        dispatcher.run()

        expected = [(1.0, "before"), (2.0, "at-end")]
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {
                    "end_time": 2.0,
                    "scheduled_events": [
                        (1.0, "before"),
                        (2.0, "at-end"),
                        (3.0, "after"),
                    ],
                },
                expected,
                lp.processed,
            )
        )

    def test_equal_timestamp_events_preserve_insertion_order(self):
        lp = RecordingLP(
            0,
            events=[(2.0, 0, index) for index in range(5)],
        )
        dispatcher = SequentialEventDispatcher(end_time=2.0)
        dispatcher.register_lp(lp)

        dispatcher.run()

        output = [payload for _, payload in lp.processed]
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {"count": 5, "timestamp": 2.0},
                list(range(5)),
                output,
            )
        )

    def test_distributed_dispatcher_preserves_global_tie_order(self):
        processed = []
        source = RecordingLP(
            0,
            events=[(2.0, 2, "first"), (2.0, 1, "second")],
            processed=processed,
        )
        receiver_one = RecordingLP(1, processed=processed)
        receiver_two = RecordingLP(2, processed=processed)
        dispatcher = DistributedEventDispatcher(end_time=2.0)
        dispatcher.register_lp(source)
        dispatcher.register_lp(receiver_one)
        dispatcher.register_lp(receiver_two)

        dispatcher.run()

        queue_types = {
            type(queue).__name__ for queue in dispatcher._lp_queues.values()
        }
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {
                    "timestamp": 2.0,
                    "events": [(2.0, 2, "first"), (2.0, 1, "second")],
                },
                {
                    "processed": [(2.0, "first"), (2.0, "second")],
                    "queue_types": {"LadderQueue"},
                },
                {"processed": processed, "queue_types": queue_types},
            )
        )

    def test_coroutine_loop_uses_ladder_queue_and_honors_end_time(self):
        lp = RecordingCoLP(
            0,
            events=[
                (2.0, "first-at-end"),
                (3.0, "after-end"),
                (1.0, "before-end"),
                (2.0, "second-at-end"),
            ],
        )
        event_loop = BkSysCoEventLoop(end_time=2.0)
        event_loop.register_lp(lp)
        lp.set_event_loop(event_loop)

        stats = event_loop.run()

        output = {
            "processed": lp.processed,
            "queue_type": type(event_loop._event_queue).__name__,
            "events_processed": stats["events_processed"],
            "current_time": event_loop.current_time,
            "next_pending_timestamp": event_loop._event_queue.peek_timestamp(),
        }
        expected = {
            "processed": [
                (1.0, "before-end"),
                (2.0, "first-at-end"),
                (2.0, "second-at-end"),
            ],
            "queue_type": "LadderQueue",
            "events_processed": 3,
            "current_time": 2.0,
            "next_pending_timestamp": 3.0,
        }
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {
                    "scheduled": [
                        (2.0, "first-at-end"),
                        (3.0, "after-end"),
                        (1.0, "before-end"),
                        (2.0, "second-at-end"),
                    ],
                    "end_time": 2.0,
                },
                expected,
                output,
            )
        )


if __name__ == "__main__":
    unittest.main()
