"""Shared DES lifecycle and public runners for M/M/1, M/M/1/K, and M/M/infinity."""

from __future__ import annotations

import math
import random
from bkitevsim.metrics import MetricsCollector
from numbers import Real
from typing import Callable

from bkitevsim.dispatchers.sequential_eventdispatcher import SequentialEventDispatcher
from bkitevsim.models.queueing import QueueingLogicalProcess
from bkitevsim.models.single_queue import MM1, MM1K, MMInfinity
from bkitevsim.models.common.arrival import PoissonArrivalLP
from bkitevsim.models.common.sampling import ExponentialServiceSampler
from scenarios.singleserver.observer import QueueObserver
from scenarios.singleserver.results import (
    MM1KRunResult, MM1RunResult, MMInfinityRunResult, QueueRunResult, TraceRecord, QueueObservationResult,
)


def _positive_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be positive and finite")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{name} must be positive and finite") from None
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return number


def _run_queue_model(
    lambda_rate: float,
    mu: float,
    end_time: float,
    seed: int,
    trace: bool,
    model_factory: Callable[..., QueueingLogicalProcess],
    observer: QueueObserver | None,
    *,
    drain: bool = False,
    arrival_seed: int | None = None,
    service_seed: int | None = None,
) -> QueueRunResult:
    """Run one finite-horizon queue through the shared dispatcher lifecycle."""
    lambda_rate = _positive_finite("lambda_rate", lambda_rate)
    mu = _positive_finite("mu", mu)
    end_time = _positive_finite("end_time", end_time)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer (not bool)")

    offered = admitted = blocked = started = completed = max_busy = 0
    records: list[TraceRecord] = []

    def on_arrival(job_id: str, timestamp: float, accepted: bool) -> None:
        nonlocal offered, admitted, blocked
        offered += 1
        if accepted:
            admitted += 1
        else:
            blocked += 1
        if trace:
            records.append(TraceRecord(timestamp, "ARRIVAL", job_id, accepted))
        if observer is not None:
            observer.on_arrival(job_id, timestamp, accepted)

    def on_service_start(job_id: str, timestamp: float) -> None:
        nonlocal started
        started += 1
        if trace:
            records.append(TraceRecord(timestamp, "SERVICE_START", job_id))
        if observer is not None:
            observer.on_service_start(job_id, timestamp)

    def on_completion(job_id: str, timestamp: float) -> None:
        nonlocal completed
        completed += 1
        if trace:
            records.append(TraceRecord(timestamp, "SERVICE_COMPLETE", job_id))
        if observer is not None:
            observer.on_completion(job_id, timestamp)

    def on_state_change(timestamp: float, waiting: int, busy: int) -> None:
        nonlocal max_busy
        if (
            waiting < 0 or busy < 0
            or (queue.servers is None and waiting != 0)
            or (queue.servers is not None and busy > queue.servers)
            or (queue.capacity is not None and waiting + busy > queue.capacity)
        ):
            raise RuntimeError("Queue server or capacity invariant failed")
        max_busy = max(max_busy, busy)
        if observer is not None:
            observer.on_state_change(timestamp, waiting, busy)

    # Independent arrival and service RNG streams preserve the seeded sample path.
    source_options = {"inclusive_end": False} if drain else {}
    source = PoissonArrivalLP(
        0, 1, lambda_rate, end_time, seed if arrival_seed is None else arrival_seed,
        **source_options,
    )
    sampler = ExponentialServiceSampler(mu, seed + 1 if service_seed is None else service_seed)
    queue = model_factory(
        1,
        service_time_sampler=sampler,
        on_arrival=on_arrival,
        on_service_start=on_service_start,
        on_completion=on_completion,
        on_state_change=on_state_change,
    )
    dispatcher = SequentialEventDispatcher(end_time=math.inf if drain else end_time)
    dispatcher.register_lp(source)
    dispatcher.register_lp(queue)
    stats = dispatcher.run()

    waiting = queue.queue_length
    busy = queue.busy_servers
    if (
        offered != admitted + blocked
        or admitted != completed + waiting + busy
        or started != completed + busy
        or busy < 0 or waiting < 0
        or (queue.servers is None and waiting != 0)
        or (queue.servers is not None and (busy > queue.servers or max_busy > queue.servers))
        or (queue.capacity is not None and waiting + busy > queue.capacity)
    ):
        raise RuntimeError("Queue job conservation or capacity invariant failed")

    return QueueRunResult(
        lambda_rate=lambda_rate,
        mu=mu,
        end_time=end_time,
        seed=seed,
        servers=queue.servers,
        capacity=queue.capacity,
        offered_jobs=offered,
        admitted_jobs=admitted,
        blocked_jobs=blocked,
        started_jobs=started,
        completed_jobs=completed,
        waiting_jobs_at_end=waiting,
        busy_servers_at_end=busy,
        max_busy_servers=max_busy,
        dispatcher_events_processed=stats["events_processed"],
        final_dispatcher_time=dispatcher.current_time,
        trace=tuple(records),
    )


def run_mm1(
    lambda_rate: float,
    mu: float,
    end_time: float,
    seed: int,
    trace: bool = False,
    *,
    observer: QueueObserver | None = None,
) -> MM1RunResult:
    """Run one M/M/1 sample path through ``end_time`` (inclusive)."""
    result = _run_queue_model(lambda_rate, mu, end_time, seed, trace, MM1, observer)
    if result.servers != 1 or result.capacity is not None or result.blocked_jobs != 0:
        raise RuntimeError("M/M/1 must not block arrivals")
    return MM1RunResult(**vars(result))


def run_mm1k(
    lambda_rate: float,
    mu: float,
    k: int,
    end_time: float,
    seed: int,
    trace: bool = False,
    *,
    observer: QueueObserver | None = None,
) -> MM1KRunResult:
    """Run one finite-capacity M/M/1/K sample path through ``end_time``."""
    result = _run_queue_model(
        lambda_rate, mu, end_time, seed, trace,
        lambda lp_id, service_time_sampler, **callbacks: MM1K(
            lp_id, service_time_sampler, k, **callbacks
        ),
        observer,
    )
    if result.servers != 1 or result.capacity != k:
        raise RuntimeError("M/M/1/K server or capacity invariant failed")
    return MM1KRunResult(
        **vars(result),
        k=k,
        blocking_probability=(result.blocked_jobs / result.offered_jobs
                              if result.offered_jobs else None),
    )


def run_mm_infinity(
    lambda_rate: float,
    mu: float,
    end_time: float,
    seed: int,
    trace: bool = False,
    *,
    observer: QueueObserver | None = None,
) -> MMInfinityRunResult:
    """Run one unlimited-server M/M/infinity sample path through ``end_time``."""
    result = _run_queue_model(lambda_rate, mu, end_time, seed, trace, MMInfinity, observer)
    if (
        result.servers is not None or result.capacity is not None
        or result.blocked_jobs != 0 or result.offered_jobs != result.admitted_jobs
        or result.waiting_jobs_at_end != 0 or result.max_busy_servers < 0
    ):
        raise RuntimeError("M/M/infinity unlimited-server invariant failed")
    return MMInfinityRunResult(**vars(result))


def run_observation(
    model: str, lambda_rate: float, mu: float, end_time: float, seed: int,
    *, observation_start: float = 0.0, k: int | None = None, trace: bool = False,
) -> QueueObservationResult:
    """Measure [observation_start, end_time), then drain all admitted jobs.

    Wq uses every accepted arrival in the window, including those starting
    after end_time. X and occupancy remain restricted to the fixed window.
    Legacy run_mm* functions retain their finite-horizon sampling contract.
    """
    factories = {"mm1": MM1, "mm1k": MM1K, "mminfinity": MMInfinity}
    if model not in factories:
        raise ValueError(f"Unknown single-server model: {model}")
    if model == "mm1k" and k is None:
        raise ValueError("mm1k requires k")
    if model != "mm1k" and k is not None:
        raise ValueError("k is only valid for mm1k")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer (not bool)")
    master = random.Random(seed)
    arrival_seed, service_seed = master.getrandbits(64), master.getrandbits(64)
    collector = MetricsCollector(observation_start, end_time, None if model == "mminfinity" else 1)
    factory = factories[model]
    if model == "mm1k":
        def factory(lp_id, service_time_sampler, **callbacks):
            return MM1K(lp_id, service_time_sampler, k, **callbacks)
    run = _run_queue_model(
        lambda_rate, mu, end_time, seed, trace, factory, collector,
        drain=True, arrival_seed=arrival_seed, service_seed=service_seed,
    )
    return QueueObservationResult(run, collector.result(), arrival_seed, service_seed)
