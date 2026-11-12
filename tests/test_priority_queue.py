import random
import unittest

from bkitevsim.core.event import Event
from bkitevsim.queues.priority_queue import PriorityQueue
from tests.test_report import report_case


class PriorityQueueTests(unittest.TestCase):
    def test_orders_events_across_bucket_rollover_timestamps(self):
        queue = PriorityQueue[Event](bucket_width=1.0)
        timestamps = [1.0, 1024.0, 1025.0, 11000.0]

        for timestamp in timestamps:
            queue.push(Event(timestamp, 0, 0, "TEST"))

        output = {
            "timestamps": [queue.pop().timestamp for _ in timestamps],
            "empty": queue.is_empty(),
        }
        expected = {
            "timestamps": timestamps,
            "empty": True,
        }
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {"timestamps": timestamps, "bucket_width": 1.0},
                expected,
                output,
            )
        )

    def test_orders_arbitrary_event_timestamps(self):
        rng = random.Random(4)
        timestamps = [rng.uniform(0, 12000) for _ in range(500)]
        queue = PriorityQueue[Event]()

        for timestamp in timestamps:
            queue.push(Event(timestamp, 0, 0, "TEST"))

        actual = [queue.pop().timestamp for _ in timestamps]
        expected = sorted(timestamps)
        output = {
            "sorted": actual == expected,
            "count": len(actual),
            "first": round(actual[0], 3),
            "last": round(actual[-1], 3),
        }
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {
                    "seed": 4,
                    "count": 500,
                    "timestamp_range": "[0, 12000)",
                },
                {
                    "sorted": True,
                    "count": 500,
                    "first": round(expected[0], 3),
                    "last": round(expected[-1], 3),
                },
                output,
            )
        )

    def test_events_with_equal_timestamps_preserve_insertion_order(self):
        queue = PriorityQueue[Event]()
        events = [
            Event(10.0, 0, 0, "TEST", payload={"index": index})
            for index in range(10)
        ]

        for event in events:
            queue.push(event)

        output = [queue.pop().payload["index"] for _ in events]
        expected = list(range(len(events)))
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {"count": 10, "timestamp": 10.0},
                expected,
                output,
            )
        )

    def test_rejects_nan_event_timestamps(self):
        queue = PriorityQueue[Event]()

        try:
            queue.push(Event(float("nan"), 0, 0, "TEST"))
        except ValueError as error:
            output = str(error)
        else:
            output = "no exception"

        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {"timestamp": "NaN"},
                "Event timestamp cannot be NaN",
                output,
            )
        )

    def test_peek_size_clear_and_non_event_priority(self):
        queue = PriorityQueue[object]()
        queue.push("later", priority=2.0)
        queue.push("earlier", priority=1.0)

        output = {
            "peek": queue.peek(),
            "priority": queue.peek_priority(),
            "size": queue.size(),
            "pop": queue.pop(),
        }
        queue.clear()
        output["empty_after_clear"] = queue.is_empty()
        expected = {
            "peek": "earlier",
            "priority": 1.0,
            "size": 2,
            "pop": "earlier",
            "empty_after_clear": True,
        }
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {"items": [("later", 2.0), ("earlier", 1.0)]},
                expected,
                output,
            )
        )


if __name__ == "__main__":
    unittest.main()
