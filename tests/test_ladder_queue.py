import random
import unittest

from bkitevsim.core.event import Event
from bkitevsim.queues.ladder_queue import LadderQueue
from bkitevsim.queues.priority_queue import PriorityQueue
from tests.test_report import report_case


class LadderQueueTests(unittest.TestCase):
    def test_orders_events_across_bucket_rollover_timestamps(self):
        timestamps = [1.0, 1024.0, 1025.0, 11000.0]
        queue = LadderQueue[Event](bucket_width=1.0, num_buckets=1024)
        for timestamp in timestamps:
            queue.push(Event(timestamp, 0, 0, "TEST"))

        output = [queue.pop().timestamp for _ in timestamps]
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {"timestamps": timestamps, "bucket_width": 1.0, "num_buckets": 1024},
                timestamps,
                output,
            )
        )

    def test_orders_seeded_random_timestamps(self):
        rng = random.Random(4)
        timestamps = [rng.uniform(0, 12000) for _ in range(500)]
        expected = sorted(timestamps)
        queue = LadderQueue[Event](bucket_width=1.0)
        for timestamp in timestamps:
            queue.push(Event(timestamp, 0, 0, "TEST"))
        priority_reference = PriorityQueue[Event]()
        for timestamp in timestamps:
            priority_reference.push(Event(timestamp, 0, 0, "TEST"))

        actual = [queue.pop().timestamp for _ in timestamps]
        priority_actual = [priority_reference.pop().timestamp for _ in timestamps]
        output = {
            "sorted": actual == expected,
            "matches_priority_reference": actual == priority_actual,
            "count": len(actual),
            "first": round(actual[0], 3),
            "last": round(actual[-1], 3),
        }
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {"seed": 4, "count": 500, "timestamp_range": "[0, 12000)"},
                {
                    "sorted": True,
                    "matches_priority_reference": True,
                    "count": 500,
                    "first": round(expected[0], 3),
                    "last": round(expected[-1], 3),
                },
                output,
            )
        )

    def test_equal_timestamps_preserve_insertion_order(self):
        queue = LadderQueue[Event]()
        priority_reference = PriorityQueue[Event]()
        for index in range(10):
            event = Event(10.0, 0, 0, "TEST", payload={"index": index})
            queue.push(event)
            priority_reference.push(event)

        output = [queue.pop().payload["index"] for _ in range(10)]
        priority_output = [
            priority_reference.pop().payload["index"] for _ in range(10)
        ]
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {"count": 10, "timestamp": 10.0},
                {"ladder": list(range(10)), "priority_reference": list(range(10))},
                {"ladder": output, "priority_reference": priority_output},
            )
        )

    def test_pop_events_after_removes_only_later_events(self):
        queue = LadderQueue[Event]()
        for timestamp in [1.0, 2.0, 3.0, 1025.0]:
            queue.push(Event(timestamp, 0, 0, "TEST"))

        removed = [event.timestamp for event in queue.pop_events_after(2.0)]
        remaining = [queue.pop().timestamp for _ in range(queue.size())]
        output = {"removed": sorted(removed), "remaining": remaining}
        expected = {"removed": [3.0, 1025.0], "remaining": [1.0, 2.0]}
        self.assertTrue(
            report_case(
                self.id().split(".")[-1],
                {"timestamps": [1.0, 2.0, 3.0, 1025.0], "threshold": 2.0},
                expected,
                output,
            )
        )

    def test_rejects_non_finite_timestamps(self):
        queue = LadderQueue[Event]()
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
                "Event timestamp must be finite",
                output,
            )
        )


if __name__ == "__main__":
    unittest.main()
