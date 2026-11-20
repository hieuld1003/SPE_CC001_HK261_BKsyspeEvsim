import unittest

from scenarios.multiserver_sim import run_simulation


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


if __name__ == "__main__":
    unittest.main()
