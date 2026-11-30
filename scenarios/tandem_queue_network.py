"""Two-stage open tandem M/M/1 -> M/M/1 queueing network scenario.

Implements a multi-queue series network (Section 2.2 of the CO3007 assignment
specification) using the shared QueueingLogicalProcess, SequentialEventDispatcher,
PoissonArrivalLP, ExponentialServiceSampler, and MetricsCollector components.

Under stationary conditions (arrival_rate < mu1 and arrival_rate < mu2),
Burke's and Jackson's theorems imply that Stage 1 departures form a Poisson
process of rate lambda and both stages behave as independent M/M/1 queues with
end-to-end mean response time W_e2e = W_1 + W_2.

Usage:
    python -B -m scenarios.tandem_queue_network
    python -B -m scenarios.tandem_queue_network --arrival-rate 0.6 --mu1 1.0 --mu2 1.2 --replications 10
"""
from __future__ import annotations

import argparse
import json
import math
import random
from typing import Any, Callable, Dict, List, Optional

from bkitevsim.core.event import Event
from bkitevsim.dispatchers.sequential_eventdispatcher import SequentialEventDispatcher
from bkitevsim.metrics import MetricsCollector, confidence_intervals
from bkitevsim.models import (
    ExponentialServiceSampler,
    MM1Queue,
    PoissonArrivalLP,
    QueueingLogicalProcess,
)


def tandem_theoretical_metrics(
    arrival_rate: float,
    mu1: float,
    mu2: float,
) -> Dict[str, float]:
    """Closed-form Jackson/Burke steady-state metrics for M/M/1 -> M/M/1."""
    for name, value in (("arrival_rate", arrival_rate), ("mu1", mu1), ("mu2", mu2)):
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if arrival_rate >= mu1 or arrival_rate >= mu2:
        raise ValueError("Tandem M/M/1 -> M/M/1 requires arrival_rate < min(mu1, mu2)")

    rho1 = arrival_rate / mu1
    rho2 = arrival_rate / mu2
    w1 = 1.0 / (mu1 - arrival_rate)
    w2 = 1.0 / (mu2 - arrival_rate)
    wq1 = rho1 * w1
    wq2 = rho2 * w2
    l1 = arrival_rate * w1
    l2 = arrival_rate * w2
    lq1 = arrival_rate * wq1
    lq2 = arrival_rate * wq2
    return {
        "rho1": rho1,
        "rho2": rho2,
        "Lq1": lq1,
        "L1": l1,
        "Wq1": wq1,
        "W1": w1,
        "X1": arrival_rate,
        "U1": rho1,
        "Lq2": lq2,
        "L2": l2,
        "Wq2": wq2,
        "W2": w2,
        "X2": arrival_rate,
        "U2": rho2,
        "W_e2e": w1 + w2,
        "L_total": l1 + l2,
    }


def run_tandem_replication(
    arrival_rate: float,
    mu1: float,
    mu2: float,
    seed: int,
    warmup: float = 1_000.0,
    observation: float = 10_000.0,
    *,
    stage1_sampler: Optional[Callable[[str], float]] = None,
    stage2_sampler: Optional[Callable[[str], float]] = None,
    scripted_arrivals: Optional[List[tuple[float, str]]] = None,
) -> Dict[str, Any]:
    """Run one seeded two-stage tandem M/M/1 -> M/M/1 replication with full drain."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer (not bool)")
    if (
        isinstance(warmup, bool)
        or isinstance(observation, bool)
        or not math.isfinite(warmup)
        or not math.isfinite(observation)
        or warmup < 0
        or observation <= 0
    ):
        raise ValueError("warmup must be non-negative and observation positive and finite")
    if scripted_arrivals is None:
        tandem_theoretical_metrics(arrival_rate, mu1, mu2)

    t0 = float(warmup)
    t1 = float(warmup + observation)

    master = random.Random(seed)
    arrival_seed = master.getrandbits(64)
    service1_seed = master.getrandbits(64)
    service2_seed = master.getrandbits(64)

    collector1 = MetricsCollector(observation_start=t0, observation_end=t1, servers=1)
    collector2 = MetricsCollector(observation_start=t0, observation_end=t1, servers=1)

    dispatcher = SequentialEventDispatcher(end_time=float("inf"))

    cohort_stage1_arrivals: Dict[str, float] = {}
    e2e_sojourn_times: List[float] = []
    forwarded_count = 0

    def on_stage1_arrival(job_id: str, timestamp: float, admitted: bool) -> None:
        collector1.on_arrival(job_id, timestamp, admitted)
        if admitted and t0 <= timestamp < t1:
            cohort_stage1_arrivals[job_id] = timestamp

    def on_stage1_completion(job_id: str, timestamp: float) -> None:
        nonlocal forwarded_count
        collector1.on_completion(job_id, timestamp)
        forwarded_count += 1
        dispatcher.schedule_event(
            Event(
                timestamp=timestamp,
                sender_id=1,
                receiver_id=2,
                event_type=QueueingLogicalProcess.ARRIVAL,
                payload={"job_id": job_id},
            )
        )

    def on_stage2_completion(job_id: str, timestamp: float) -> None:
        collector2.on_completion(job_id, timestamp)
        entry_time = cohort_stage1_arrivals.pop(job_id, None)
        if entry_time is not None:
            e2e_sojourn_times.append(timestamp - entry_time)

    sampler1 = stage1_sampler or ExponentialServiceSampler(mu=mu1, seed=service1_seed)
    sampler2 = stage2_sampler or ExponentialServiceSampler(mu=mu2, seed=service2_seed)

    stage1 = MM1Queue(
        lp_id=1,
        service_time_sampler=sampler1,
        on_arrival=on_stage1_arrival,
        on_service_start=collector1.on_service_start,
        on_completion=on_stage1_completion,
        on_state_change=collector1.on_state_change,
    )
    stage2 = MM1Queue(
        lp_id=2,
        service_time_sampler=sampler2,
        on_arrival=collector2.on_arrival,
        on_service_start=collector2.on_service_start,
        on_completion=on_stage2_completion,
        on_state_change=collector2.on_state_change,
    )

    dispatcher.register_lp(stage1)
    dispatcher.register_lp(stage2)

    if scripted_arrivals is not None:
        for timestamp, job_id in scripted_arrivals:
            dispatcher.schedule_event(
                Event(
                    timestamp=timestamp,
                    sender_id=0,
                    receiver_id=1,
                    event_type=QueueingLogicalProcess.ARRIVAL,
                    payload={"job_id": job_id},
                )
            )
    else:
        source = PoissonArrivalLP(
            lp_id=0,
            receiver_id=1,
            lambda_rate=arrival_rate,
            end_time=t1,
            seed=arrival_seed,
            inclusive_end=False,
        )
        dispatcher.register_lp(source)

    stats = dispatcher.run()

    if stage1.system_size != 0 or stage2.system_size != 0:
        raise RuntimeError("Tandem network ended before both stages drained completely")
    if cohort_stage1_arrivals:
        raise RuntimeError("Not all Stage-1 observation arrivals completed Stage 2")

    m1 = collector1.result(require_complete=True)
    m2 = collector2.result(require_complete=True)
    w_e2e = (
        sum(e2e_sojourn_times) / len(e2e_sojourn_times)
        if e2e_sojourn_times
        else None
    )

    return {
        "arrival_rate": arrival_rate,
        "mu1": mu1,
        "mu2": mu2,
        "seed": seed,
        "warmup": t0,
        "observation_duration": float(observation),
        "events_processed": stats["events_processed"],
        "forwarded_jobs": forwarded_count,
        "e2e_cohort_completed": len(e2e_sojourn_times),
        "Lq1": m1["Lq"],
        "L1": m1["L"],
        "Wq1": m1["Wq"],
        "W1": m1["W"],
        "X1": m1["X"],
        "U1": m1["U"],
        "Lq2": m2["Lq"],
        "L2": m2["L"],
        "Wq2": m2["Wq"],
        "W2": m2["W"],
        "X2": m2["X"],
        "U2": m2["U"],
        "W_e2e": w_e2e,
        "L_total": m1["L"] + m2["L"],
    }


def run_tandem_experiment(
    arrival_rate: float = 0.6,
    mu1: float = 1.0,
    mu2: float = 1.2,
    replications: int = 10,
    warmup: float = 1_000.0,
    observation: float = 10_000.0,
    base_seed: int = 262_000,
) -> Dict[str, Any]:
    """Run multiple independent tandem replications and compare against Jackson/Burke theory."""
    if isinstance(replications, bool) or not isinstance(replications, int) or replications < 1:
        raise ValueError("replications must be a positive integer")
    theory = tandem_theoretical_metrics(arrival_rate, mu1, mu2)
    runs = [
        run_tandem_replication(
            arrival_rate=arrival_rate,
            mu1=mu1,
            mu2=mu2,
            seed=base_seed + rep,
            warmup=warmup,
            observation=observation,
        )
        for rep in range(replications)
    ]

    tracked = (
        "Lq1", "L1", "Wq1", "W1", "X1", "U1",
        "Lq2", "L2", "Wq2", "W2", "X2", "U2",
        "W_e2e", "L_total",
    )
    intervals = confidence_intervals({metric: [row[metric] for row in runs] for metric in tracked})
    summary: Dict[str, Any] = {}
    for metric in tracked:
        raw_ci = intervals[metric]
        mean = raw_ci["mean"]
        low = raw_ci["low"]
        high = raw_ci["high"]
        half_width = (high - low) / 2.0 if low is not None and high is not None else None
        th = theory[metric]
        rel_err_pct = (
            abs(mean - th) / abs(th) * 100.0
            if mean is not None and th != 0
            else None
        )
        covered = (
            low <= th <= high
            if low is not None and high is not None
            else None
        )
        summary[metric] = {
            "mean": mean,
            "ci_low": low,
            "ci_high": high,
            "half_width": half_width,
            "theory": th,
            "rel_error_pct": rel_err_pct,
            "theory_in_ci": covered,
        }

    return {
        "config": {
            "arrival_rate": arrival_rate,
            "mu1": mu1,
            "mu2": mu2,
            "replications": replications,
            "warmup": warmup,
            "observation": observation,
            "base_seed": base_seed,
        },
        "theory": theory,
        "summary": summary,
        "runs": runs,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrival-rate", type=float, default=0.6)
    parser.add_argument("--mu1", type=float, default=1.0)
    parser.add_argument("--mu2", type=float, default=1.2)
    parser.add_argument("--replications", type=int, default=10)
    parser.add_argument("--warmup", type=float, default=1_000.0)
    parser.add_argument("--observation", type=float, default=10_000.0)
    parser.add_argument("--seed", type=int, default=262_000)
    args = parser.parse_args(argv)

    result = run_tandem_experiment(
        arrival_rate=args.arrival_rate,
        mu1=args.mu1,
        mu2=args.mu2,
        replications=args.replications,
        warmup=args.warmup,
        observation=args.observation,
        base_seed=args.seed,
    )
    print(
        json.dumps(
            {
                "config": result["config"],
                "summary": result["summary"],
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
