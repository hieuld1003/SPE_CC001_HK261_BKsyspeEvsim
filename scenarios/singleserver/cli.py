"""Command-line presentation for the single-server simulation runners."""

import argparse
import json
from dataclasses import asdict
from typing import Sequence

from scenarios.singleserver.results import MM1KRunResult, QueueRunResult, format_trace
from scenarios.singleserver.runner import run_mm1, run_mm1k, run_mm_infinity, run_observation


def format_result(result: QueueRunResult, model: str, include_trace: bool) -> str:
    """Format a queue model result without changing its simulation data."""
    if model == "mm1k":
        assert isinstance(result, MM1KRunResult)
        config = (
            f"  lambda_rate={result.lambda_rate} mu={result.mu} k={result.k} "
            f"end_time={result.end_time} seed={result.seed}"
        )
    else:
        config = (
            f"  lambda_rate={result.lambda_rate} mu={result.mu} "
            f"end_time={result.end_time} seed={result.seed}"
        )
    lines = ["Configuration:", config, f"  servers={result.servers} capacity={result.capacity}"]
    if include_trace:
        lines.append("Event Trace:")
        lines.extend(format_trace(record) for record in result.trace)
    lines.append("Run summary:")
    names = (
        "offered_jobs", "admitted_jobs", "blocked_jobs", "started_jobs",
        "completed_jobs", "waiting_jobs_at_end", "busy_servers_at_end",
        "max_busy_servers", "dispatcher_events_processed", "final_dispatcher_time",
    )
    if model == "mm1k":
        names += ("blocking_probability",)
    lines.extend(f"  {name}={getattr(result, name)}" for name in names)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Parse a model selection and print one finite-horizon run."""
    parser = argparse.ArgumentParser(description="Run a finite-horizon single-server DES simulation")
    parser.add_argument("--model", choices=("mm1", "mm1k", "mminfinity"), required=True)
    parser.add_argument("--lambda-rate", type=float, required=True)
    parser.add_argument("--mu", type=float, required=True)
    parser.add_argument("--k", type=int)
    parser.add_argument("--end-time", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--warm-up", type=float, default=None,
                        help="measure [warm-up,end-time) and drain the arrival cohort")
    args = parser.parse_args(argv)
    selected = args.model
    if selected == "mm1k" and args.k is None:
        parser.error("--k is required for model mm1k")
    if selected != "mm1k" and args.k is not None:
        parser.error("--k is only valid for model mm1k")
    if args.warm_up is not None:
        try:
            measured = run_observation(
                selected, args.lambda_rate, args.mu, args.end_time, args.seed,
                observation_start=args.warm_up, k=args.k, trace=args.trace,
            )
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(asdict(measured), allow_nan=False))
        return
    if selected == "mm1k":
        result = run_mm1k(args.lambda_rate, args.mu, args.k, args.end_time, args.seed,
                          args.trace)
    elif selected == "mm1":
        result = run_mm1(args.lambda_rate, args.mu, args.end_time, args.seed, args.trace)
    else:
        result = run_mm_infinity(args.lambda_rate, args.mu, args.end_time, args.seed,
                                 args.trace)
    print(format_result(result, selected, args.trace))


if __name__ == "__main__":
    main()
