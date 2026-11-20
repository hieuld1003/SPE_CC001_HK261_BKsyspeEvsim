"""Run the three Dev3 queues on the existing synchronous DES engine."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import random
from statistics import fmean
from typing import Callable, Iterable, Iterator

from bkitevsim.core import BkSysLogicalProcess, Event, Simulation, SimulationOptions
from bkitevsim.models import MMcKQueue, MMcQueue, MMnnQueue, QueueingLogicalProcess


MODELS = {"mmc": MMcQueue, "mmck": MMcKQueue, "mmnn": MMnnQueue}
DEMO = (
    (0.0, "A", 1.0),
    (0.0, "B", 2.0),
    (0.0, "C", 3.0),
    (0.0, "D", 1.0),
    (0.0, "E", 1.0),
    (1.5, "F", 0.5),
)


def poisson_arrivals(
    rate: float, horizon: float, rng: random.Random,
) -> Iterator[tuple[float, str]]:
    """Yield service-arrival times and unique IDs in [0, horizon)."""
    if rate == 0:
        return
    timestamp = 0.0
    index = 1
    while True:
        next_time = timestamp + rng.expovariate(rate)
        if next_time >= horizon:
            return
        if next_time <= timestamp:
            raise ValueError("arrival interval does not advance simulation time")
        yield next_time, str(index)
        timestamp = next_time
        index += 1


class ArrivalSource(BkSysLogicalProcess):
    """Feed station arrivals from an iterator, keeping one source tick pending."""

    TICK = "DEV3_OFFER"

    def __init__(self, lp_id: int, station_id: int, arrivals: Iterable[tuple[float, str]]):
        super().__init__(lp_id)
        self.station_id = station_id
        self.arrivals = iter(arrivals)

    def initialize(self) -> None:
        self._schedule_next()

    def _schedule_next(self) -> None:
        item = next(self.arrivals, None)
        if item is not None:
            timestamp, job_id = item
            self.send_event(Event(
                timestamp, self.lp_id, self.lp_id, self.TICK, {"job_id": job_id},
            ))

    def handle_event(self, event: Event) -> None:
        if event.event_type != self.TICK:
            raise ValueError(f"unsupported Dev3 source event type: {event.event_type}")
        self.send_event(Event(
            event.timestamp, self.lp_id, self.station_id, QueueingLogicalProcess.ARRIVAL,
            event.payload,
        ))
        self._schedule_next()


@dataclass
class Counts:
    offered: int = 0
    accepted: int = 0
    rejected: int = 0
    completed: int = 0

    def record_arrival(self, admitted: bool) -> None:
        self.offered += 1
        if admitted:
            self.accepted += 1
        else:
            self.rejected += 1


class Observation:
    """Collect station callbacks for one standalone run."""

    def __init__(self, warmup: float, horizon: float, trace: Callable[[str], None] | None):
        self.warmup = warmup
        self.horizon = horizon
        self.trace = trace
        self.total = Counts()
        self.window = Counts()
        self.awaiting_start: dict[str, float] = {}
        self.wait_samples = 0
        self.wait_sum = 0.0
        self.peak_waiting = 0
        self.peak_busy = 0

    def on_arrival(self, job_id: str, timestamp: float, admitted: bool) -> None:
        self.total.record_arrival(admitted)
        if self.warmup <= timestamp < self.horizon:
            self.window.record_arrival(admitted)
            if admitted:
                self.awaiting_start[job_id] = timestamp
        if self.trace is not None:
            outcome = "accepted" if admitted else "blocked"
            self.trace(f"t={timestamp:.12g} arrival {job_id} {outcome}")

    def on_service_start(self, job_id: str, timestamp: float) -> None:
        admitted_at = self.awaiting_start.pop(job_id, None)
        if admitted_at is not None:
            self.wait_sum += timestamp - admitted_at
            self.wait_samples += 1
        if self.trace is not None:
            self.trace(f"t={timestamp:.12g} start {job_id}")

    def on_completion(self, job_id: str, timestamp: float) -> None:
        self.total.completed += 1
        if self.warmup <= timestamp < self.horizon:
            self.window.completed += 1
        if self.trace is not None:
            self.trace(f"t={timestamp:.12g} complete {job_id}")

    def on_state_change(self, timestamp: float, waiting: int, busy: int) -> None:
        self.peak_waiting = max(self.peak_waiting, waiting)
        self.peak_busy = max(self.peak_busy, busy)
        if self.trace is not None:
            self.trace(f"t={timestamp:.12g} state Q={waiting} b={busy} N={waiting + busy}")

    def result(self, station: QueueingLogicalProcess) -> dict:
        duration = self.horizon - self.warmup
        return {
            "window": {"start": self.warmup, "end": self.horizon, "duration": duration,
                       **asdict(self.window)},
            "total": asdict(self.total),
            "Wq": self.wait_sum / self.wait_samples if self.wait_samples else None,
            "X": self.window.completed / duration,
            "Pblock": self.window.rejected / self.window.offered if self.window.offered else None,
            "wait_samples": self.wait_samples,
            "accepted_without_start": len(self.awaiting_start),
            "cutoff": {"waiting": station.queue_length, "in_service": station.busy_servers,
                       "remaining": station.system_size},
            "peak_waiting": self.peak_waiting,
            "peak_busy": self.peak_busy,
        }


def run_simulation(
    model: str, *, arrival_rate: float, service_rate: float, servers: int,
    horizon: float, capacity: int | None = None, warmup: float = 0.0, seed: int = 0,
    deterministic: bool = False, trace: Callable[[str], None] | None = None,
) -> dict:
    """Run one fresh station and report one half-open observation window."""
    if model not in MODELS:
        raise ValueError(f"unknown model: {model}")
    if not math.isfinite(arrival_rate) or arrival_rate < 0:
        raise ValueError("arrival rate must be finite and non-negative")
    if not math.isfinite(service_rate) or service_rate <= 0:
        raise ValueError("service rate must be finite and positive")
    if not math.isfinite(warmup) or not math.isfinite(horizon) or not 0 <= warmup < horizon:
        raise ValueError("require finite times with 0 <= warm-up < horizon")
    if model == "mmck" and capacity is None:
        raise ValueError("mmck requires total capacity K")
    if model != "mmck" and capacity is not None:
        raise ValueError("capacity K is only configurable for mmck")

    if deterministic:
        arrivals = ((t, job) for t, job, _ in DEMO if t < horizon)
        sample_service = {job: duration for _, job, duration in DEMO}.__getitem__
    else:
        master = random.Random(seed)
        arrival_rng = random.Random(master.getrandbits(64))
        service_rng = random.Random(master.getrandbits(64))
        arrivals = poisson_arrivals(arrival_rate, horizon, arrival_rng)

        def sample_service(job_id: str) -> float:
            return service_rng.expovariate(service_rate)

    observation = Observation(warmup, horizon, trace)
    simulation = Simulation(
        options=SimulationOptions(end_time=horizon, dispatcher="sequential"),
        models={**MODELS, "dev3_source": ArrivalSource},
    )
    capacity_param = {"K": capacity} if model == "mmck" else {}
    station = simulation.create_lp(
        1, model, service_time_sampler=sample_service, maxServer=servers,
        on_arrival=observation.on_arrival, on_service_start=observation.on_service_start,
        on_completion=observation.on_completion, on_state_change=observation.on_state_change,
        **capacity_param,
    )
    simulation.create_lp(0, "dev3_source", station_id=station.lp_id, arrivals=arrivals)
    simulation.run()
    return observation.result(station)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--arrival-rate", type=float, default=1.0, help="Poisson rate lambda")
    parser.add_argument("--service-rate", type=float, default=1.0, help="exponential rate mu")
    parser.add_argument("--servers", type=int, default=2)
    parser.add_argument("--capacity", type=int, help="total capacity K (mmck only)")
    parser.add_argument("--horizon", type=float, default=1000.0)
    parser.add_argument("--warm-up", dest="warmup", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trace", action="store_true", help="print station callbacks")
    parser.add_argument("--deterministic", action="store_true", help="use the fixed A-F verification trace")
    parser.add_argument("--replications", type=int, default=1, help="fresh runs with successive seeds")
    args = parser.parse_args(argv)
    if args.replications < 1:
        parser.error("replications must be a positive integer")
    if args.deterministic and args.replications != 1:
        parser.error("deterministic mode runs the fixed fixture once")
    samples = {metric: [] for metric in ("Wq", "X", "Pblock")}
    for index in range(args.replications):
        seed = args.seed + index
        try:
            result = run_simulation(
                args.model, arrival_rate=args.arrival_rate, service_rate=args.service_rate,
                servers=args.servers, capacity=args.capacity, horizon=args.horizon, warmup=args.warmup,
                seed=seed, deterministic=args.deterministic, trace=print if args.trace else None,
            )
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps({"model": args.model, "replication": index + 1,
                          "seed": None if args.deterministic else seed,
                          "deterministic": args.deterministic, **result}, allow_nan=False))
        for metric, values in samples.items():
            if result[metric] is not None:
                values.append(result[metric])
    if args.replications > 1:
        print(json.dumps({
            "replication_means": {
                metric: fmean(values) if values else None for metric, values in samples.items()
            },
            "replications_with_metric": {metric: len(values) for metric, values in samples.items()},
        }, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
