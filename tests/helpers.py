"""Shared test harness: recording output, session factory, audio pushers."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from voice_agent import audio
from voice_agent.calendar_db import Calendar
from voice_agent.clock import SimulatedClock
from voice_agent.config import Settings
from voice_agent.memory import Message
from voice_agent.providers import Providers
from voice_agent.providers.base import LLMChunk
from voice_agent.providers.fake import FakeSTT, FakeTTS, ScriptedLLM
from voice_agent.providers.fixtures import fixture_audio
from voice_agent.session import VoiceSession

NOW = datetime(2026, 1, 5, 12, 0, tzinfo=UTC)  # a Monday
TODAY = date(2026, 1, 5)


@dataclass
class Recorder:
    events: list[dict[str, Any]] = field(default_factory=list)
    chunks: list[bytes] = field(default_factory=list)
    log: list[str] = field(default_factory=list)  # interleaved order of events/audio
    audio_gate: asyncio.Event | None = None

    async def event(self, payload: dict[str, object]) -> None:
        self.events.append(dict(payload))
        self.log.append(str(payload["type"]))

    async def audio(self, pcm: bytes) -> None:
        if self.audio_gate is not None:
            await self.audio_gate.wait()
        self.chunks.append(pcm)
        self.log.append("audio")

    def states(self) -> list[str]:
        return [e["state"] for e in self.events if e["type"] == "state"]

    def types(self) -> list[str]:
        return [e["type"] for e in self.events]


class GatedTTS:
    """Yields one chunk, then blocks until released (or cancelled)."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.started = asyncio.Event()
        self.cancelled = False
        self.finished = False

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        try:
            yield audio.tone(300, 0.1, 0.3)
            self.started.set()
            await self.release.wait()
            yield audio.tone(400, 0.1, 0.3)
            self.finished = True
        except asyncio.CancelledError:
            self.cancelled = True
            raise


class GatedLLM:
    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.started = asyncio.Event()
        self.cancelled = False

    async def stream(
        self, system: str, messages: list[Message], tools: list[dict[str, Any]]
    ) -> AsyncIterator[LLMChunk]:
        try:
            self.started.set()
            await self.release.wait()
            yield "hello"
        except asyncio.CancelledError:
            self.cancelled = True
            raise


def make_session(
    out: Recorder,
    *,
    llm: Any = None,
    tts: Any = None,
    stt: Any = None,
    settings: Settings | None = None,
    wall: Any = None,
) -> tuple[VoiceSession, Calendar, SimulatedClock]:
    clock = SimulatedClock()
    cal = Calendar(":memory:", "America/New_York", now=lambda: NOW)
    providers = Providers(
        stt or FakeSTT(clock),
        llm or ScriptedLLM(clock, today=lambda: TODAY),
        tts or FakeTTS(clock),
    )
    s = settings or Settings(_env_file=None)  # type: ignore[call-arg]
    kwargs = {"wall": wall} if wall else {}
    return VoiceSession(s, providers, cal, clock, out, **kwargs), cal, clock


async def push(sess: VoiceSession, pcm: bytes, chunk: int = 640) -> None:
    for i in range(0, len(pcm), chunk):
        await sess.feed(pcm[i : i + chunk])
        await asyncio.sleep(0)


def utterance(fixture: str) -> bytes:
    """Fixture speech followed by enough silence to endpoint."""
    return fixture_audio(fixture) + audio.silence(0.8)


async def wait_for(cond: Any, tries: int = 500) -> None:
    for _ in range(tries):
        if cond():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition not reached")
