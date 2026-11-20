"""Single-server configurations of the framework's FIFO queue LP."""

from typing import Callable, Optional

from bkitevsim.models.queueing import QueueingLogicalProcess


class MM1Queue(QueueingLogicalProcess):
    """Single-server FIFO queue with unlimited system capacity."""

    def __init__(
        self,
        lp_id: int,
        service_time_sampler: Callable[[str], float],
        *,
        on_arrival: Optional[Callable[[str, float, bool], None]] = None,
        on_service_start: Optional[Callable[[str, float], None]] = None,
        on_completion: Optional[Callable[[str, float], None]] = None,
        on_state_change: Optional[Callable[[float, int, int], None]] = None,
    ) -> None:
        super().__init__(
            lp_id=lp_id,
            service_time_sampler=service_time_sampler,
            servers=1,
            capacity=None,
            on_arrival=on_arrival,
            on_service_start=on_service_start,
            on_completion=on_completion,
            on_state_change=on_state_change,
        )


class MM1KQueue(QueueingLogicalProcess):
    """Single-server FIFO queue allowing K total jobs, including service."""

    def __init__(
        self,
        lp_id: int,
        service_time_sampler: Callable[[str], float],
        K: int,
        *,
        on_arrival: Optional[Callable[[str, float, bool], None]] = None,
        on_service_start: Optional[Callable[[str, float], None]] = None,
        on_completion: Optional[Callable[[str, float], None]] = None,
        on_state_change: Optional[Callable[[float, int, int], None]] = None,
    ) -> None:
        if isinstance(K, bool) or not isinstance(K, int) or K <= 0:
            raise ValueError("K must be a positive integer")
        super().__init__(
            lp_id=lp_id,
            service_time_sampler=service_time_sampler,
            servers=1,
            capacity=K,
            on_arrival=on_arrival,
            on_service_start=on_service_start,
            on_completion=on_completion,
            on_state_change=on_state_change,
        )


class MMInfQueue(QueueingLogicalProcess):
    """Unlimited-server FIFO queue with unlimited system capacity."""

    def __init__(
        self,
        lp_id: int,
        service_time_sampler: Callable[[str], float],
        *,
        on_arrival: Optional[Callable[[str, float, bool], None]] = None,
        on_service_start: Optional[Callable[[str, float], None]] = None,
        on_completion: Optional[Callable[[str, float], None]] = None,
        on_state_change: Optional[Callable[[float, int, int], None]] = None,
    ) -> None:
        super().__init__(
            lp_id=lp_id,
            service_time_sampler=service_time_sampler,
            servers=None,
            capacity=None,
            on_arrival=on_arrival,
            on_service_start=on_service_start,
            on_completion=on_completion,
            on_state_change=on_state_change,
        )
