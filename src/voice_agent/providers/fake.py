"""Deterministic offline providers used by tests and the default demo.

Their delays are *configured placeholders* applied to a clock. With the
SimulatedClock they cost no real time and any latency report derived from them
is labelled SIMULATED.
"""

from __future__ import annotations

import json
import math
import zlib
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any

from voice_agent import audio
from voice_agent.clock import Clock
from voice_agent.memory import Message, ToolCall
from voice_agent.providers.base import LLMChunk
from voice_agent.providers.fixtures import FIXTURES
from voice_agent.tools import is_affirmation

MAX_ANALYSIS_SAMPLES = 2 * audio.SAMPLE_RATE
MIN_TONE_PURITY = 0.5


def _goertzel_power(samples: Sequence[int], freq: float) -> float:
    """Squared DFT magnitude at one frequency (O(n), no numpy needed)."""
    coeff = 2 * math.cos(2 * math.pi * freq / audio.SAMPLE_RATE)
    s1 = s2 = 0.0
    for x in samples:
        s1, s2 = x + coeff * s1 - s2, s1
    return s1 * s1 + s2 * s2 - coeff * s1 * s2


class FakeSTT:
    def __init__(self, clock: Clock, delay_s: float = 0.15) -> None:
        self._clock = clock
        self._delay = delay_s

    async def transcribe(self, pcm: bytes) -> str:
        await self._clock.sleep(self._delay)
        samples = audio.bytes_to_samples(pcm)
        start = next((i for i, s in enumerate(samples) if abs(s) > 1000), None)
        if start is None:
            return ""
        window = samples[start : start + MAX_ANALYSIS_SAMPLES]
        energy = sum(x * x for x in window)
        if energy == 0:
            return ""
        n = len(window)
        best_text, best_purity = "", 0.0
        for freq, text in FIXTURES.values():
            purity = _goertzel_power(window, freq) / (n * energy / 2)
            if purity > best_purity:
                best_text, best_purity = text, purity
        return best_text if best_purity >= MIN_TONE_PURITY else ""


Step = Callable[[list[Message]], list[LLMChunk]]


def _last_caller_text(messages: list[Message]) -> str:
    content = messages[-1].content
    start, end = content.find("<caller_speech>"), content.find("</caller_speech>")
    if start == -1 or end == -1:
        return content
    return content[start + len("<caller_speech>") : end].strip()


def _next_weekday(today: date, min_days: int = 7) -> date:
    d = today + timedelta(days=min_days)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def booking_demo_step(today: Callable[[], date]) -> Step:
    """Rule-based stand-in for an LLM: enough logic to drive the booking flow."""

    def step(messages: list[Message]) -> list[LLMChunk]:
        last = messages[-1]
        if last.role == "tool":
            data = json.loads(last.content)
            status = data.get("status")
            if status == "awaiting_confirmation":
                return [f"I can book {data['summary']}. Shall I confirm that?"]
            if status == "booked":
                return [f"You're all booked for {data['when']}. Goodbye."]
            return [f"Sorry, I could not do that: {data.get('message') or data.get('reason')}."]
        text = _last_caller_text(messages).lower()
        if "book" in text:
            when = _next_weekday(today()).isoformat() + "T10:00"
            call = ToolCall(
                "call_1",
                "propose_booking",
                {
                    "start_local": when,
                    "duration_min": 30,
                    "title": "Cleaning",
                    "customer_name": "Sam",
                },
            )
            return [call]
        pending = _find_pending_id(messages)
        if pending and is_affirmation(text):
            return [ToolCall("call_2", "confirm_booking", {"pending_id": pending})]
        if pending:
            return ["Okay, I have not booked anything. Anything else?"]
        if "hello" in text:
            return ["Hello! I can help you book an appointment."]
        return ["Sorry, I can only help with booking appointments."]

    return step


def _find_pending_id(messages: list[Message]) -> str | None:
    for m in reversed(messages):
        if m.role == "tool":
            try:
                data = json.loads(m.content)
            except ValueError:
                continue
            if data.get("status") == "awaiting_confirmation":
                return str(data["pending_id"])
            if data.get("status") in {"booked", "refused"}:
                return None
    return None


class ScriptedLLM:
    """Deterministic LLM. ``steps`` are consumed one per call; default is rule-based."""

    def __init__(
        self,
        clock: Clock,
        steps: Sequence[Step] | None = None,
        first_token_delay_s: float = 0.3,
        today: Callable[[], date] | None = None,
    ) -> None:
        self._clock = clock
        self._delay = first_token_delay_s
        self._steps = list(steps) if steps is not None else None
        self._default = booking_demo_step(today or (lambda: datetime.now(UTC).date()))
        self.calls = 0

    async def stream(
        self, system: str, messages: list[Message], tools: list[dict[str, Any]]
    ) -> AsyncIterator[LLMChunk]:
        self.calls += 1
        await self._clock.sleep(self._delay)
        if self._steps is None:
            chunks = self._default(messages)
        elif self._steps:
            chunks = self._steps.pop(0)(messages)
        else:
            raise RuntimeError("scripted LLM has no more steps")
        for chunk in chunks:
            if isinstance(chunk, str):
                for word in chunk.split(" "):
                    yield word + " "
                    await self._clock.sleep(0)
            else:
                yield chunk


class FakeTTS:
    """Each word becomes a short tone whose pitch is a stable hash of the word."""

    WORD_S = 0.06
    GAP_S = 0.02
    CHUNK_WORDS = 3

    def __init__(self, clock: Clock, first_byte_delay_s: float = 0.1) -> None:
        self._clock = clock
        self._delay = first_byte_delay_s

    @staticmethod
    def word_freq(word: str) -> float:
        return 200.0 + zlib.crc32(word.lower().encode()) % 600

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        await self._clock.sleep(self._delay)
        words = text.split()
        for i in range(0, len(words), self.CHUNK_WORDS):
            chunk = b"".join(
                audio.tone(self.word_freq(w), self.WORD_S, 0.3) + audio.silence(self.GAP_S)
                for w in words[i : i + self.CHUNK_WORDS]
            )
            yield chunk
            await self._clock.sleep(0)
