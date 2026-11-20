import unittest

from bkitevsim.models import MMnnQueue
from scenarios.multiserver_sim import run_simulation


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


if __name__ == "__main__":
    unittest.main()
