"""Optional lifecycle notifications for external analysis code."""

from typing import Protocol


class QueueObserver(Protocol):
    """Implement all four callbacks to observe one simulation run."""

    def on_arrival(self, job_id: str, timestamp: float, admitted: bool) -> None: ...

    def on_service_start(self, job_id: str, timestamp: float) -> None: ...

    def on_completion(self, job_id: str, timestamp: float) -> None: ...

    def on_state_change(self, timestamp: float, queue_length: int, busy_servers: int) -> None: ...
