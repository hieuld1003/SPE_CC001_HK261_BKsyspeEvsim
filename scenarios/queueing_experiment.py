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
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from bkitevsim.dispatchers.sequential_eventdispatcher import SequentialEventDispatcher
from bkitevsim.metrics import (
    MetricsCollector,
    QueueScenario,
    SCENARIOS,
    SCENARIOS_BY_ID,
    confidence_intervals,
    little_law_gaps,
    summarize_replications,
    theoretical_metrics,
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


def _max_relative_half_width(
    scenario: QueueScenario,
    scenario_rows: Sequence[Dict[str, Any]],
    precision_metrics: Sequence[str],
    near_zero_floor: float = 0.01,
) -> Tuple[Optional[float], Optional[str]]:
    """Return the largest relative 95% CI half-width across non-near-zero metrics."""
    theory = theoretical_metrics(scenario)
    worst_rel: Optional[float] = None
    worst_metric: Optional[str] = None
    for metric in precision_metrics:
        th_val = theory.get(metric)
        if th_val is None or abs(th_val) < near_zero_floor:
            continue
        stats = confidence_intervals({metric: [row.get(metric) for row in scenario_rows]})[metric]
        mean = stats["mean"]
        low = stats["low"]
        high = stats["high"]
        hw = (high - low) / 2.0 if low is not None and high is not None else None
        if mean is None or hw is None or abs(mean) < near_zero_floor:
            continue
        rel = hw / abs(mean)
        if worst_rel is None or rel > worst_rel:
            worst_rel = rel
            worst_metric = metric
    return worst_rel, worst_metric


def run_precision_experiments(
    scenarios: Iterable[QueueScenario],
    initial_replications: int = 10,
    warmup: float = 1_000.0,
    observation: float = 10_000.0,
    base_seed: int = 261_000,
    *,
    target_rel_half_width: float = 0.10,
    max_replications: int = 30,
    batch_size: int = 5,
    precision_metrics: Sequence[str] = ("Wq", "Pblock", "X", "L", "Lq"),
    quiet: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run initial replications and add independent runs where relative 95% CI exceeds target."""
    if (
        isinstance(initial_replications, bool)
        or not isinstance(initial_replications, int)
        or initial_replications < 2
    ):
        raise ValueError("initial_replications must be an integer >= 2")
    if (
        isinstance(max_replications, bool)
        or not isinstance(max_replications, int)
        or max_replications < initial_replications
    ):
        raise ValueError("max_replications must be >= initial_replications")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not math.isfinite(target_rel_half_width) or target_rel_half_width <= 0:
        raise ValueError("target_rel_half_width must be positive and finite")

    all_rows: List[Dict[str, Any]] = []
    audit: List[Dict[str, Any]] = []
    for scenario in scenarios:
        scenario_number = int(scenario.scenario_id[1:])
        scenario_rows: List[Dict[str, Any]] = []

        def _append_runs(start_idx: int, end_idx: int) -> None:
            for replication in range(start_idx, end_idx):
                seed = base_seed + scenario_number * 100_000 + replication
                if not quiet:
                    print(
                        f"{scenario.scenario_id} replication {replication + 1}/{end_idx} "
                        f"(seed={seed})",
                        flush=True,
                    )
                scenario_rows.append(
                    run_replication(
                        scenario,
                        seed=seed,
                        warmup=warmup,
                        observation=observation,
                    )
                )

        _append_runs(0, initial_replications)
        init_rel, init_metric = _max_relative_half_width(
            scenario, scenario_rows, precision_metrics
        )
        cur_rel, cur_metric = init_rel, init_metric
        while (
            cur_rel is not None
            and cur_rel > target_rel_half_width
            and len(scenario_rows) < max_replications
        ):
            next_end = min(len(scenario_rows) + batch_size, max_replications)
            _append_runs(len(scenario_rows), next_end)
            cur_rel, cur_metric = _max_relative_half_width(
                scenario, scenario_rows, precision_metrics
            )

        all_rows.extend(scenario_rows)
        audit.append(
            {
                "scenario_id": scenario.scenario_id,
                "model": scenario.model,
                "initial_replications": initial_replications,
                "final_replications": len(scenario_rows),
                "expanded": len(scenario_rows) > initial_replications,
                "initial_max_rel_hw": init_rel,
                "initial_limiting_metric": init_metric,
                "final_max_rel_hw": cur_rel,
                "final_limiting_metric": cur_metric,
            }
        )
    return all_rows, audit


def run_welch_trace(
    scenario: QueueScenario,
    seeds: Sequence[int],
    horizon: float = 4_000.0,
    bin_width: float = 50.0,
    moving_window: int = 5,
) -> Dict[str, Any]:
    """Compute binned system-size trajectories and Welch moving average for initial-bias review."""
    if not seeds:
        raise ValueError("seeds must not be empty")
    if not math.isfinite(horizon) or horizon <= 0 or not math.isfinite(bin_width) or bin_width <= 0:
        raise ValueError("horizon and bin_width must be positive and finite")
    num_bins = int(round(horizon / bin_width))
    if num_bins < 2:
        raise ValueError("horizon must span at least two bins")

    bin_totals = [0.0] * num_bins
    for seed in seeds:
        master = random.Random(seed)
        arrival_seed = master.getrandbits(64)
        service_seed = master.getrandbits(64)

        areas = [0.0] * num_bins
        last_t = 0.0
        cur_n = 0

        def _integrate(to_t: float) -> None:
            nonlocal last_t
            t_end = min(to_t, horizon)
            if t_end <= last_t:
                return
            t_pos = last_t
            while t_pos < t_end:
                idx = min(int(t_pos // bin_width), num_bins - 1)
                bin_end = min((idx + 1) * bin_width, t_end)
                areas[idx] += cur_n * (bin_end - t_pos)
                t_pos = bin_end
            last_t = t_end

        def _on_state(timestamp: float, waiting: int, busy: int) -> None:
            nonlocal cur_n
            _integrate(timestamp)
            cur_n = waiting + busy

        sampler = ExponentialServiceSampler(mu=scenario.service_rate, seed=service_seed)
        # Lightweight proxy collector to reuse build_queue_lp with custom state-change callback.
        class _BinHook:
            on_arrival = None
            on_service_start = None
            on_completion = None
            on_state_change = staticmethod(_on_state)

        queue = build_queue_lp(scenario, lp_id=1, service_time_sampler=sampler, collector=_BinHook())  # type: ignore[arg-type]
        source = PoissonArrivalLP(
            lp_id=0,
            receiver_id=1,
            lambda_rate=scenario.arrival_rate,
            end_time=horizon,
            seed=arrival_seed,
            inclusive_end=False,
        )
        dispatcher = SequentialEventDispatcher(end_time=horizon)
        dispatcher.register_lp(source)
        dispatcher.register_lp(queue)
        dispatcher.run()
        _integrate(horizon)

        for i in range(num_bins):
            bin_totals[i] += areas[i] / bin_width

    num_seeds = len(seeds)
    raw_means = [val / num_seeds for val in bin_totals]
    smoothed: List[float] = []
    for i in range(num_bins):
        w = min(moving_window, i, num_bins - 1 - i)
        window_slice = raw_means[i - w : i + w + 1]
        smoothed.append(sum(window_slice) / len(window_slice))

    bin_centers = [(i + 0.5) * bin_width for i in range(num_bins)]
    return {
        "scenario_id": scenario.scenario_id,
        "model": scenario.model,
        "bin_width": bin_width,
        "horizon": horizon,
        "replications": num_seeds,
        "bin_centers": bin_centers,
        "raw_mean_N": raw_means,
        "welch_smoothed_N": smoothed,
        "theory_L": theoretical_metrics(scenario)["L"],
    }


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
    parser.add_argument(
        "--adaptive-target",
        type=float,
        default=None,
        help="Optional relative 95%% CI half-width target (e.g. 0.10) to add replications",
    )
    parser.add_argument(
        "--max-replications",
        type=int,
        default=30,
        help="Maximum replications per scenario when --adaptive-target is set",
    )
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
    if args.adaptive_target is not None:
        rows, _audit = run_precision_experiments(
            selected,
            initial_replications=args.replications,
            warmup=args.warmup,
            observation=args.observation,
            base_seed=args.seed,
            target_rel_half_width=args.adaptive_target,
            max_replications=args.max_replications,
            quiet=args.quiet,
        )
    else:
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
