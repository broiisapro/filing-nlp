"""Keeps requests far enough apart."""

import time
from collections.abc import Callable

# SEC allows 10 requests a second. This project uses at most 5, counted over any second and
# including both ends of it, so the gap is a little more than a fifth of a second.
MIN_GAP_SECONDS = 0.22


class RateLimiter:
    """One is shared by all hosts, because SEC counts requests per caller, not per host."""

    def __init__(
        self,
        min_gap: float = MIN_GAP_SECONDS,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._min_gap = min_gap
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        """Return when the next request may start."""
        if self._last is not None:
            remaining = self._last + self._min_gap - self._clock()
            if remaining > 0:
                self._sleep(remaining)
        self._last = self._clock()
