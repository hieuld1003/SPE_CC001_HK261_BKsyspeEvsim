import unittest

from bkitevsim.models import MMcKQueue
from scenarios.multiserver_sim import run_simulation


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


if __name__ == "__main__":
    unittest.main()
