"""A small sliding-window rate limiter, keyed by client address. In memory, per process.

It protects the free-tier language-model quota (and a laptop shared through a tunnel) from a
single noisy client. It is not a security boundary on its own.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable

MAX_KEYS = 10_000


class SlidingWindowLimiter:
    def __init__(
        self, limit: int, window_s: float = 60.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._limit = limit
        self._window = window_s
        self._clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, int]:
        """(allowed, seconds until a slot frees up). A limit of 0 means unlimited."""
        if self._limit <= 0:
            return True, 0
        now = self._clock()
        with self._lock:
            if len(self._hits) > MAX_KEYS:  # bound memory under a flood of distinct addresses
                self._hits.clear()
            q = self._hits[key]
            while q and now - q[0] >= self._window:
                q.popleft()
            if len(q) >= self._limit:
                return False, max(1, int(self._window - (now - q[0])) + 1)
            q.append(now)
            return True, 0
