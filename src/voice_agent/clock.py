"""Clocks and per-stage latency tracking.

Latency numbers are only honest if you say where they came from. Two clocks:

* ``MonotonicClock`` - real time. Used with real providers; numbers are measured.
* ``SimulatedClock`` - virtual time. Fake providers "sleep" by advancing it, so
  tests run instantly and results are deterministic. Numbers from it are the
  *configured fake delays*, NOT measurements of any real system, and every
  report carries ``simulated=True`` and a label saying so.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Protocol

SIMULATED_LABEL = "SIMULATED: virtual clock + fake providers; not a real-world measurement"
MEASURED_LABEL = "measured: monotonic wall clock with real providers"


class Clock(Protocol):
    simulated: bool

    def now(self) -> float: ...

    async def sleep(self, seconds: float) -> None: ...


class MonotonicClock:
    simulated = False

    def now(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


class SimulatedClock:
    simulated = True

    def __init__(self) -> None:
        self._t = 0.0

    def now(self) -> float:
        return self._t

    async def sleep(self, seconds: float) -> None:
        self._t += max(seconds, 0.0)
        await asyncio.sleep(0)  # still a cancellation / scheduling point


@dataclass
class LatencyTracker:
    """Records, per turn: STT, LLM first token and TTS first byte (milliseconds)."""

    clock: Clock
    _marks: dict[str, float] = field(default_factory=dict)
    _ms: dict[str, float] = field(default_factory=dict)

    def start(self, stage: str) -> None:
        self._marks[stage] = self.clock.now()

    def stop(self, stage: str) -> None:
        """Record elapsed time since start(); only the first stop per start counts."""
        began = self._marks.pop(stage, None)
        if began is not None:
            self._ms[stage] = round((self.clock.now() - began) * 1000, 1)

    def reset(self) -> None:
        self._marks.clear()
        self._ms.clear()

    def report(self) -> dict[str, object]:
        known = {k: self._ms.get(k) for k in ("stt", "llm_first_token", "tts_first_byte")}
        done = [v for v in known.values() if v is not None]
        return {
            "simulated": self.clock.simulated,
            "label": SIMULATED_LABEL if self.clock.simulated else MEASURED_LABEL,
            "stages_ms": known,
            "sum_ms": round(sum(done), 1) if done else None,
        }
