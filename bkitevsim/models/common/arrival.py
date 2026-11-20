"""Poisson arrival source for discrete-event queueing scenarios."""

import math
import random
from numbers import Real

from bkitevsim.core.event import Event
from bkitevsim.core.logical_process import BkSysLogicalProcess


class PoissonArrivalLP(BkSysLogicalProcess):
    """Emit arrivals separated by independent exponential interarrival times."""

    GENERATE = "GENERATE"
    ARRIVAL = "ARRIVAL"

    def __init__(
        self,
        lp_id: int,
        receiver_id: int,
        lambda_rate: float,
        end_time: float,
        seed: int,
        *,
        inclusive_end: bool = True,
    ) -> None:
        super().__init__(lp_id)
        for name, value in (("lambda_rate", lambda_rate), ("end_time", end_time)):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be positive and finite")
            try:
                finite_value = float(value)
            except (OverflowError, ValueError):
                raise ValueError(f"{name} must be positive and finite") from None
            if not math.isfinite(finite_value) or finite_value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not isinstance(inclusive_end, bool):
            raise ValueError("inclusive_end must be a bool")

        self.receiver_id = receiver_id
        self.lambda_rate = float(lambda_rate)
        self.end_time = float(end_time)
        self.inclusive_end = inclusive_end
        self.rng = random.Random(seed)
        self._last_arrival_time = 0.0
        self._job_count = 0

    def initialize(self) -> None:
        """Schedule the first generation event after time zero."""
        self._schedule_next(0.0)

    def _within_horizon(self, timestamp: float) -> bool:
        return timestamp <= self.end_time if self.inclusive_end else timestamp < self.end_time

    def handle_event(self, event: Event) -> None:
        """Emit one arrival and schedule the next generation event."""
        if event.event_type != self.GENERATE or event.receiver_id != self.lp_id:
            raise ValueError("Expected a GENERATE event addressed to this LP")
        timestamp = event.timestamp
        if (
            not math.isfinite(timestamp)
            or timestamp <= self._last_arrival_time
            or not self._within_horizon(timestamp)
        ):
            raise ValueError("GENERATE timestamp must increase and stay within end_time")

        self._last_arrival_time = timestamp
        self._job_count += 1
        self.send_event(
            Event(
                timestamp=timestamp,
                sender_id=self.lp_id,
                receiver_id=self.receiver_id,
                event_type=self.ARRIVAL,
                payload={"job_id": f"{self.lp_id}-{self._job_count}"},
            )
        )
        self._schedule_next(timestamp)

    def _schedule_next(self, timestamp: float) -> None:
        interval = self.rng.expovariate(self.lambda_rate)
        next_time = timestamp + interval
        if not math.isfinite(interval) or not math.isfinite(next_time) or next_time <= timestamp:
            raise ValueError("Interarrival time must produce a finite, increasing timestamp")
        if self._within_horizon(next_time):
            self.send_event(
                Event(
                    timestamp=next_time,
                    sender_id=self.lp_id,
                    receiver_id=self.lp_id,
                    event_type=self.GENERATE,
                )
            )
