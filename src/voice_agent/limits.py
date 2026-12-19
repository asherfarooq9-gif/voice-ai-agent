"""Per-connection abuse limits for the WebSocket endpoint."""

from __future__ import annotations

from collections.abc import Callable


class RateLimiter:
    """Fixed one-second window on bytes and message count.

    Real-time 16 kHz PCM is 32 kB/s, so the default cap of 96 kB/s leaves 3x
    headroom for bursty clients while stopping floods that would otherwise pin
    the CPU running VAD (pure Python) on junk.
    """

    def __init__(self, max_bytes: int, max_msgs: int, now: Callable[[], float]) -> None:
        self._max_bytes = max_bytes
        self._max_msgs = max_msgs
        self._now = now
        self._window = now()
        self._bytes = 0
        self._msgs = 0

    def allow(self, nbytes: int) -> bool:
        t = self._now()
        if t - self._window >= 1.0:
            self._window, self._bytes, self._msgs = t, 0, 0
        self._bytes += nbytes
        self._msgs += 1
        return self._bytes <= self._max_bytes and self._msgs <= self._max_msgs
