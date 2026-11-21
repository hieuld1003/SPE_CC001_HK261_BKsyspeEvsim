"""Finite-horizon single-server simulations.

Use ``run_mm1(...)``, ``run_mm1k(...)``, or ``run_mm_infinity(...)``
to obtain a finite-horizon run result.
Pass ``trace=True`` for lifecycle records or ``observer=...`` for callbacks.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bkitevsim.models.single_queue import MM1KQueue, MM1Queue, MMInfQueue
    from .observer import QueueObserver
    from .results import MM1KRunResult, MM1RunResult, MMInfinityRunResult, TraceRecord
    from .runner import run_mm1, run_mm1k, run_mm_infinity

__all__ = [
    "MM1Queue", "MM1KQueue", "MMInfQueue", "run_mm1", "run_mm1k", "run_mm_infinity",
    "MM1RunResult", "MM1KRunResult", "MMInfinityRunResult", "TraceRecord", "QueueObserver",
]


def __getattr__(name: str):
    if name in ("MM1Queue", "MM1KQueue", "MMInfQueue"):
        from bkitevsim.models.single_queue import MM1KQueue, MM1Queue, MMInfQueue

        return {"MM1Queue": MM1Queue, "MM1KQueue": MM1KQueue, "MMInfQueue": MMInfQueue}[name]
    if name in ("run_mm1", "run_mm1k", "run_mm_infinity"):
        from .runner import run_mm1, run_mm1k, run_mm_infinity

        return {"run_mm1": run_mm1, "run_mm1k": run_mm1k, "run_mm_infinity": run_mm_infinity}[name]
    if name in ("MM1RunResult", "MM1KRunResult", "MMInfinityRunResult", "TraceRecord"):
        from .results import MM1KRunResult, MM1RunResult, MMInfinityRunResult, TraceRecord

        return {
            "MM1RunResult": MM1RunResult,
            "MM1KRunResult": MM1KRunResult,
            "MMInfinityRunResult": MMInfinityRunResult,
            "TraceRecord": TraceRecord,
        }[name]
    if name == "QueueObserver":
        from .observer import QueueObserver

        return QueueObserver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
