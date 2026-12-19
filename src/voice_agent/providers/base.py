"""Provider interfaces. Real adapters and deterministic fakes share these shapes."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol

from voice_agent.memory import Message, ToolCall

LLMChunk = str | ToolCall


class STT(Protocol):
    async def transcribe(self, pcm: bytes) -> str:
        """16 kHz mono s16le PCM of one utterance -> text ('' if nothing intelligible)."""
        ...


class LLM(Protocol):
    def stream(
        self, system: str, messages: list[Message], tools: list[dict[str, Any]]
    ) -> AsyncIterator[LLMChunk]:
        """Yield text deltas and/or tool calls. Must be cancellation-safe."""
        ...


class TTS(Protocol):
    def stream(self, text: str) -> AsyncIterator[bytes]:
        """Yield 16 kHz mono s16le PCM chunks. Must be cancellation-safe."""
        ...


class ProviderError(Exception):
    """A provider failed; the message is safe to log (no payloads, no keys)."""
