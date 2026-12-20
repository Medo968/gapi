"""H7: shared rate gate for concurrent LLM dispatch.

LLMGate(max_rps, max_tpm, clock, sleep) is a thread-safe admission gate:

  acquire(est_tokens)  blocks until a call may start: a sliding 1-second RPS
                       window, a sliding 60-second TPM window, and a shared
                       "no calls until" penalty time.
  adjust(delta_tokens) corrects the estimate once reply.usage is known.
  penalize(seconds)    sets a shared pause every thread honours, so one
                       throttled thread slows all of them.

0 means unlimited for either limit. Only the injected clock and sleep are
used; nothing here touches the network or the database. A single call whose
estimate alone exceeds max_tpm still proceeds once the window is empty
(otherwise it would deadlock).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable


class LLMGate:
    def __init__(
        self,
        max_rps: float = 0,
        max_tpm: float = 0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if max_rps < 0 or max_tpm < 0:
            raise ValueError("max_rps and max_tpm must be >= 0 (0 = unlimited)")
        self._max_rps = float(max_rps)
        self._max_tpm = float(max_tpm)
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._calls: deque = deque()      # call start times, 1s window
        self._tokens: deque = deque()     # (time, tokens), 60s window
        self._no_calls_until = 0.0

    def penalize(self, seconds: float) -> None:
        """Shared pause: no thread may start a call until clock() + seconds."""
        if seconds <= 0:
            return
        with self._lock:
            self._no_calls_until = max(self._no_calls_until, self._clock() + seconds)

    def adjust(self, delta_tokens: float) -> None:
        """Correct the running token estimate (actual usage minus estimate)."""
        if delta_tokens == 0:
            return
        with self._lock:
            self._tokens.append((self._clock(), delta_tokens))

    def acquire(self, est_tokens: float) -> None:
        est = max(0.0, float(est_tokens))
        while True:
            with self._lock:
                now = self._clock()
                while self._calls and now - self._calls[0] >= 1.0:
                    self._calls.popleft()
                while self._tokens and now - self._tokens[0][0] >= 60.0:
                    self._tokens.popleft()
                wait = 0.0
                if now < self._no_calls_until:
                    wait = self._no_calls_until - now
                if self._max_rps > 0 and len(self._calls) + 1 > self._max_rps:
                    wait = max(wait, self._calls[0] + 1.0 - now)
                if self._max_tpm > 0:
                    used = sum(t for _, t in self._tokens)
                    if used + est > self._max_tpm and self._tokens:
                        wait = max(wait, self._tokens[0][0] + 60.0 - now)
                if wait <= 0:
                    self._calls.append(now)
                    self._tokens.append((now, est))
                    return
            self._sleep(wait)