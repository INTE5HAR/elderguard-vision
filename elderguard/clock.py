"""Time sources. Everything that waits takes a clock, so tests never sleep."""

from __future__ import annotations

import math
import time
from typing import Protocol


class Clock(Protocol):
    def now(self) -> float: ...


class SystemClock:
    """Wall-clock seconds, so that timers survive a restart, but never running backwards.

    Setting the computer's clock back must not postpone an alert.
    """

    def __init__(self) -> None:
        self._offset = -math.inf

    def now(self) -> float:
        steady = time.monotonic()
        self._offset = max(self._offset, time.time() - steady)
        return steady + self._offset


class FakeClock:
    def __init__(self, start: float = 1_000_000.0) -> None:
        self.t = start

    def now(self) -> float:
        return self.t

    def advance(self, seconds: float) -> float:
        self.t += seconds
        return self.t
