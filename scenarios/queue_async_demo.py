"""Exercise request Futures against each existing queue model on coroutine DES.

Three simultaneous requests, unit service durations, and delta=0.001 are a
small integration fixture. This deterministic demo does not estimate M/M rates.
"""
from __future__ import annotations

import argparse
import json

from bkitevsim.coordination import AsyncTaskScheduler, QueueServiceLP
from bkitevsim.core import BkSysCoEventLoop, BkSysCoLogicalProcess
from bkitevsim.metrics import MetricsCollector
from bkitevsim.models import MM1Queue, MM1KQueue, MMInfQueue, MMcQueue, MMcKQueue, MMnnQueue

MODELS = ("mm1", "mm1k", "mminfinity", "mmc", "mmck", "mmnn")


class RequesterLP(BkSysCoLogicalProcess):
    def __init__(self, lp_id: int, receiver_id: int):
        super().__init__(lp_id)
        self.receiver_id = receiver_id
        self.scheduler = None
        self.records = None

    def handle_event(self, event):
        if self.scheduler is not None and self.scheduler.handle_event(event):
            return
        super().handle_event(event)

    async def coroutine_run(self):
        self.scheduler = AsyncTaskScheduler(
            self._event_loop, self.lp_id, self.receiver_id,
            timeout=4, request_event_type="REQUEST",
        )
        for request_id in ("A", "B", "C"):
            self.scheduler.send_request(request_id, request_id)
        self.records = await self.scheduler.collect(self, ("A", "B", "C"))


def run_demo(model: str = "mmc") -> dict:
    if model not in MODELS:
        raise ValueError(f"unknown queue model: {model}")
    servers = None if model == "mminfinity" else 1 if model.startswith("mm1") else 2
    collector = MetricsCollector(0, 5, servers)
    callbacks = {name: getattr(collector, name) for name in (
        "on_arrival", "on_service_start", "on_completion", "on_state_change",
    )}
    common = dict(lp_id=20, service_time_sampler=lambda job_id: 1.0, **callbacks)
    if model == "mm1":
        queue = MM1Queue(**common)
    elif model == "mm1k":
        queue = MM1KQueue(K=2, **common)
    elif model == "mminfinity":
        queue = MMInfQueue(**common)
    elif model == "mmc":
        queue = MMcQueue(maxServer=2, **common)
    elif model == "mmck":
        queue = MMcKQueue(maxServer=2, K=2, **common)
    else:
        queue = MMnnQueue(maxServer=2, **common)
    loop = BkSysCoEventLoop(end_time=5)
    sender = RequesterLP(10, 20)
    service = QueueServiceLP(20, queue)
    loop.register_lp(sender)
    loop.register_lp(service)
    loop.run(max_iterations=200)
    if sender.records is None:
        raise RuntimeError("request collection did not finish")
    return {
        "model": model,
        "requests": [{"request_id": r.request_id, "state": r.state.value,
                      "ended_time": r.ended_time} for r in sender.records],
        "metrics": collector.result(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="mmc")
    args = parser.parse_args(argv)
    print(json.dumps(run_demo(args.model), allow_nan=False))


if __name__ == "__main__":
    main()
