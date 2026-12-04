"""A tokens-per-minute pacer for free-tier language-model APIs.

Free tiers cap tokens per minute, counting the prompt *and* the requested output. Finding out
through 429s costs a failed round trip and a wait chosen by the provider. This reserves an estimate
before a request is sent, first come first served, so a burst is spread over the window. It only
counts estimated tokens; it never sees any content.

Process-local: with N server processes, set the limit to the provider's cap divided by N.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

WINDOW_S = 60.0


class PacerWaitTooLongError(Exception):
    def __init__(self, wait_s: float) -> None:
        super().__init__("the token budget for this minute is spent")
        self.wait_s = wait_s


@dataclass
class Reservation:
    started_at: float
    tokens: int


class TokenPacer:
    def __init__(
        self,
        tokens_per_minute: int,
        *,
        max_wait_s: float = 25.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if tokens_per_minute <= 0:
            raise ValueError("tokens_per_minute must be positive")
        self._limit = tokens_per_minute
        self._max_wait_s = max_wait_s
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._reservations: list[Reservation] = []

    def _expire(self, now: float) -> None:
        self._reservations = [r for r in self._reservations if now - r.started_at < WINDOW_S]

    def used(self) -> int:
        with self._lock:
            self._expire(self._clock())
            return sum(r.tokens for r in self._reservations)

    def acquire(self, tokens: int) -> Reservation:
        """Reserve `tokens` of this minute's budget, waiting until they fit. A request larger than
        the whole budget is clamped so it can still run when the window is empty. Raises
        `PacerWaitTooLongError` instead of waiting longer than `max_wait_s` in total."""
        tokens = max(1, min(tokens, self._limit))
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                self._expire(now)
                used = sum(r.tokens for r in self._reservations)
                if used + tokens <= self._limit:
                    res = Reservation(now, tokens)
                    self._reservations.append(res)
                    return res
                freed, wait = 0, 0.05
                for r in sorted(self._reservations, key=lambda r: r.started_at):
                    freed += r.tokens
                    wait = max(0.05, r.started_at + WINDOW_S - now)
                    if used - freed + tokens <= self._limit:
                        break
            if waited + wait > self._max_wait_s:
                raise PacerWaitTooLongError(waited + wait)
            waited += wait
            self._sleep(wait)

    def settle(self, reservation: Reservation, actual_tokens: int | None) -> None:
        """Replace an estimate with the usage the provider reported."""
        if actual_tokens and actual_tokens > 0:
            with self._lock:
                reservation.tokens = min(actual_tokens, self._limit)
