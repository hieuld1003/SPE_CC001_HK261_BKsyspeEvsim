"""Smoke tests for the standalone AsyncTaskScheduler scenario."""
from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout

from bkitevsim.coordination import RequestState
from scenarios.async_task_demo import main, run_demo


class AsyncTaskDemoTests(unittest.TestCase):
    def test_standalone_scenario_reports_completion_timeout_and_late_ack(self):
        records, trace, stats = run_demo()
        by_id = {record.request_id: record for record in records}
        self.assertEqual([record.request_id for record in records[:2]], ["B", "A"])
        self.assertEqual(by_id["A"].state, RequestState.COMPLETED)
        self.assertEqual(by_id["B"].state, RequestState.COMPLETED)
        self.assertEqual(by_id["C"].state, RequestState.TIMED_OUT)
        self.assertEqual(by_id["D"].state, RequestState.TIMED_OUT)
        self.assertEqual(by_id["C"].ended_time, 2.0)
        self.assertEqual(by_id["D"].ended_time, 2.0)
        self.assertEqual(by_id["D"].result, None)
        self.assertTrue(any("APP_ACK request_id=D outcome=ignored" in x for x in trace))
        self.assertEqual(stats["events_processed"], 11)

    def test_command_line_summary_and_trace(self):
        output = io.StringIO()
        with redirect_stdout(output):
            main(["--trace"])
        rendered = output.getvalue()
        self.assertIn("Completion order:", rendered)
        self.assertIn("request_id=B state=COMPLETED", rendered)
        self.assertIn("request_id=C state=TIMED_OUT", rendered)
        self.assertIn("Event trace:", rendered)
        self.assertIn("events_processed=11", rendered)


if __name__ == "__main__":
    unittest.main()
