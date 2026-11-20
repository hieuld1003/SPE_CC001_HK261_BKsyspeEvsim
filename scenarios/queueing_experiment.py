"""Unified 26-scenario queueing experiment runner with warm-up, drain, and CSV output.

Wires the canonical model classes (MM1Queue, MM1KQueue, MMInfQueue, MMcQueue,
MMcKQueue, MMnnQueue), reusable arrival/service components (PoissonArrivalLP,
ExponentialServiceSampler), SequentialEventDispatcher, and MetricsCollector
into a single reproducible Phase 2 experiment entry point.

Usage:
    python -m scenarios.queueing_experiment --scenario S02 --replications 2 \\
        --warmup 100 --observation 1000 --seed 261000 --output results/pilot.csv
    python -m scenarios.queueing_experiment --replications 10 --warmup 1000 \\
        --observation 10000 --seed 261000 --output results/phase2_runs.csv
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
from pathlib import Path
import random
from typing import Any, Callable, Dict, Iterable, List, Optional

from bkitevsim.dispatchers.sequential_eventdispatcher import SequentialEventDispatcher
from bkitevsim.metrics import (
    MetricsCollector,
    QueueScenario,
    SCENARIOS,
    SCENARIOS_BY_ID,
    little_law_gaps,
    summarize_replications,
)
from bkitevsim.models import (
    ExponentialServiceSampler,
    MM1KQueue,
    MM1Queue,
    MMInfQueue,
    MMcKQueue,
    MMcQueue,
    MMnnQueue,
    PoissonArrivalLP,
    QueueingLogicalProcess,
)


def build_queue_lp(
    scenario: QueueScenario,
    lp_id: int,
    service_time_sampler: Callable[[str], float],
    collector: MetricsCollector,
) -> QueueingLogicalProcess:
    """Instantiate the concrete model LP matching ``scenario``."""
    callbacks = {
        "on_arrival": collector.on_arrival,
        "on_service_start": collector.on_service_start,
        "on_completion": collector.on_completion,
        "on_state_change": collector.on_state_change,
    }
    if scenario.model == "M/M/1":
        return MM1Queue(lp_id, service_time_sampler, **callbacks)
    if scenario.model == "M/M/1/K":
        assert scenario.capacity is not None
        return MM1KQueue(lp_id, service_time_sampler, K=scenario.capacity, **callbacks)
    if scenario.model == "M/M/inf":
        return MMInfQueue(lp_id, service_time_sampler, **callbacks)
    if scenario.model == "M/M/c":
        assert scenario.servers is not None
        return MMcQueue(lp_id, service_time_sampler, maxServer=scenario.servers, **callbacks)
    if scenario.model == "M/M/c/K":
        assert scenario.servers is not None and scenario.capacity is not None
        return MMcKQueue(
            lp_id,
            service_time_sampler,
            maxServer=scenario.servers,
            K=scenario.capacity,
            **callbacks,
        )
    if scenario.model == "M/M/n/n":
        assert scenario.servers is not None
        return MMnnQueue(lp_id, service_time_sampler, maxServer=scenario.servers, **callbacks)
    raise ValueError(f"Unsupported queue model: {scenario.model}")


def run_replication(
    scenario: QueueScenario,
    seed: int,
    warmup: float = 1_000.0,
    observation: float = 10_000.0,
) -> Dict[str, Any]:
    """Run one seeded replication with warm-up, [t0, t1) observation, and full drain."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer (not bool)")
    if (
        isinstance(warmup, bool)
        or isinstance(observation, bool)
        or not math.isfinite(warmup)
        or not math.isfinite(observation)
        or warmup < 0
        or observation <= 0
        or not math.isfinite(warmup + observation)
    ):
        raise ValueError("warmup must be non-negative and observation positive and finite")

    observation_start = float(warmup)
    observation_end = float(warmup + observation)

    # Derive two independent RNG streams (arrivals vs service) deterministically.
    master = random.Random(seed)
    arrival_seed = master.getrandbits(64)
    service_seed = master.getrandbits(64)

    collector = MetricsCollector(
        observation_start=observation_start,
        observation_end=observation_end,
        servers=scenario.servers,
    )
    source = PoissonArrivalLP(
        lp_id=0,
        receiver_id=1,
        lambda_rate=scenario.arrival_rate,
        end_time=observation_end,
        seed=arrival_seed,
        inclusive_end=False,
    )
    sampler = ExponentialServiceSampler(mu=scenario.service_rate, seed=service_seed)
    queue = build_queue_lp(scenario, lp_id=1, service_time_sampler=sampler, collector=collector)

    # Unbounded dispatcher horizon lets admitted jobs drain after arrivals stop at t1.
    dispatcher = SequentialEventDispatcher(end_time=float("inf"))
    dispatcher.register_lp(source)
    dispatcher.register_lp(queue)
    stats = dispatcher.run()

    if queue.queue_length != 0 or queue.busy_servers != 0:
        raise RuntimeError("Simulation ended before the queue drained completely")

    metrics = collector.result(require_complete=True)
    if metrics["offered"] != metrics["admitted"] + metrics["blocked"]:
        raise RuntimeError("Arrival accounting invariant failed")
    if metrics["cohort_pending"] != 0:
        raise RuntimeError("Observation cohort did not finish draining")

    gaps = little_law_gaps(metrics)
    return {
        "scenario_id": scenario.scenario_id,
        "model": scenario.model,
        "arrival_rate": scenario.arrival_rate,
        "service_rate": scenario.service_rate,
        "servers": scenario.servers,
        "capacity": scenario.capacity,
        "load": scenario.load,
        "seed": seed,
        "warmup": observation_start,
        "observation_duration": float(observation),
        "events_processed": stats["events_processed"],
        **metrics,
        **gaps,
    }


def run_experiments(
    scenarios: Iterable[QueueScenario],
    replications: int,
    warmup: float,
    observation: float,
    base_seed: int,
    *,
    quiet: bool = False,
) -> List[Dict[str, Any]]:
    """Run ``replications`` seeded replications for each scenario."""
    if isinstance(replications, bool) or not isinstance(replications, int) or replications < 1:
        raise ValueError("replications must be a positive integer")
    rows: List[Dict[str, Any]] = []
    for scenario in scenarios:
        scenario_number = int(scenario.scenario_id[1:])
        for replication in range(replications):
            seed = base_seed + scenario_number * 100_000 + replication
            if not quiet:
                print(
                    f"{scenario.scenario_id} replication {replication + 1}/{replications} "
                    f"(seed={seed})",
                    flush=True,
                )
            rows.append(
                run_replication(
                    scenario,
                    seed=seed,
                    warmup=warmup,
                    observation=observation,
                )
            )
    return rows


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("No experiment results to write")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the 26-scenario queueing matrix with warm-up, drain, and CSV output."
    )
    parser.add_argument(
        "--scenario",
        action="append",
        choices=sorted(SCENARIOS_BY_ID),
        help="Scenario ID to run; repeat to select multiple (default: all 26)",
    )
    parser.add_argument("--replications", type=int, default=10)
    parser.add_argument("--warmup", type=float, default=1_000.0)
    parser.add_argument("--observation", type=float, default=10_000.0)
    parser.add_argument("--seed", type=int, default=261_000)
    parser.add_argument("--output", type=Path, default=Path("results/phase2_runs.csv"))
    parser.add_argument("--quiet", action="store_true", help="suppress per-replication progress")
    args = parser.parse_args(argv)

    if args.warmup < 0 or args.observation <= 0 or not math.isfinite(args.warmup + args.observation):
        parser.error("--warmup must be non-negative and --observation must be positive and finite")
    if args.replications < 1:
        parser.error("--replications must be at least 1")

    logging.basicConfig(level=logging.WARNING)
    selected_ids = list(
        dict.fromkeys(args.scenario or [scenario.scenario_id for scenario in SCENARIOS])
    )
    selected = [SCENARIOS_BY_ID[scenario_id] for scenario_id in selected_ids]
    rows = run_experiments(
        selected,
        replications=args.replications,
        warmup=args.warmup,
        observation=args.observation,
        base_seed=args.seed,
        quiet=args.quiet,
    )
    summary = summarize_replications(rows)
    _write_csv(args.output, rows)
    summary_path = args.output.with_name(f"{args.output.stem}_summary.csv")
    _write_csv(summary_path, summary)

    print(f"\nRun-level results: {args.output}")
    print(f"Scenario summary and theory references: {summary_path}")
    for row in summary:
        wait = row["Wq_mean"]
        blocked = row["Pblock_mean"]
        print(
            f"{row['scenario_id']} {row['model']}: "
            f"Wq={wait if wait is not None else 'N/A'}, "
            f"Pblock={blocked if blocked is not None else 'N/A'}, "
            f"X={row['X_mean']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
