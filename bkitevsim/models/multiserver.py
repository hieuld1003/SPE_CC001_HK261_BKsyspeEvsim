"""Multi-server configurations of the shared FCFS queue lifecycle."""
from __future__ import annotations

from typing import Callable, Optional

from .queueing import QueueingLogicalProcess


def _require_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


class MMcQueue(QueueingLogicalProcess):
    """Finite workers and an unbounded FCFS waiting room.

    The sampler and optional keyword callbacks follow QueueingLogicalProcess.
    """

    def __init__(
        self,
        lp_id: int,
        service_time_sampler: Callable[[str], float],
        maxServer: int,
        *,
        on_arrival: Optional[Callable[[str, float, bool], None]] = None,
        on_service_start: Optional[Callable[[str, float], None]] = None,
        on_completion: Optional[Callable[[str, float], None]] = None,
        on_state_change: Optional[Callable[[float, int, int], None]] = None,
    ) -> None:
        _require_positive_int(maxServer, "maxServer")
        super().__init__(
            lp_id=lp_id,
            service_time_sampler=service_time_sampler,
            servers=maxServer,
            capacity=None,
            on_arrival=on_arrival,
            on_service_start=on_service_start,
            on_completion=on_completion,
            on_state_change=on_state_change,
        )


class MMcKQueue(QueueingLogicalProcess):
    """Finite workers and total capacity K, including jobs in service.

    The sampler and optional keyword callbacks follow QueueingLogicalProcess.
    """

    def __init__(
        self,
        lp_id: int,
        service_time_sampler: Callable[[str], float],
        maxServer: int,
        K: int,
        *,
        on_arrival: Optional[Callable[[str, float, bool], None]] = None,
        on_service_start: Optional[Callable[[str, float], None]] = None,
        on_completion: Optional[Callable[[str, float], None]] = None,
        on_state_change: Optional[Callable[[float, int, int], None]] = None,
    ) -> None:
        _require_positive_int(maxServer, "maxServer")
        _require_positive_int(K, "K")
        super().__init__(
            lp_id=lp_id,
            service_time_sampler=service_time_sampler,
            servers=maxServer,
            capacity=K,
            on_arrival=on_arrival,
            on_service_start=on_service_start,
            on_completion=on_completion,
            on_state_change=on_state_change,
        )


class MMnnQueue(MMcKQueue):
    """Erlang loss configuration with zero waiting places."""

    def __init__(
        self,
        lp_id: int,
        service_time_sampler: Callable[[str], float],
        maxServer: int,
        *,
        on_arrival: Optional[Callable[[str, float, bool], None]] = None,
        on_service_start: Optional[Callable[[str, float], None]] = None,
        on_completion: Optional[Callable[[str, float], None]] = None,
        on_state_change: Optional[Callable[[float, int, int], None]] = None,
    ) -> None:
        super().__init__(
            lp_id=lp_id,
            service_time_sampler=service_time_sampler,
            maxServer=maxServer,
            K=maxServer,
            on_arrival=on_arrival,
            on_service_start=on_service_start,
            on_completion=on_completion,
            on_state_change=on_state_change,
        )
