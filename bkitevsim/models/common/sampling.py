"""Exponential service-time sampling for queueing scenarios."""

import math
import random
from numbers import Real


class ExponentialServiceSampler:
    """Return independent service durations with rate ``mu``."""

    def __init__(self, mu: float, seed: int) -> None:
        if isinstance(mu, bool) or not isinstance(mu, Real):
            raise ValueError("mu must be positive and finite")
        try:
            rate = float(mu)
        except (OverflowError, ValueError):
            raise ValueError("mu must be positive and finite") from None
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("mu must be positive and finite")

        self.mu = rate
        self.rng = random.Random(seed)

    def __call__(self, job_id: str) -> float:
        """Sample one duration when the queue starts serving a job."""
        duration = self.rng.expovariate(self.mu)
        if (
            isinstance(duration, bool)
            or not isinstance(duration, Real)
            or not math.isfinite(duration)
            or duration <= 0
        ):
            raise ValueError("service duration must be positive and finite")
        return duration
