"""Real provider adapters.

UNTESTED IN CI: these need API keys, model downloads or network access that the
build sandbox does not have. They are written against the documented SDKs and
isolated behind the same interfaces as the fakes. The pure helpers
(resampler, message converters) ARE unit tested.
Vendor SDKs are imported lazily so the offline demo needs none of them.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from voice_agent import audio
from voice_agent.memory import Message, ToolCall
from voice_agent.providers.base import LLMChunk, ProviderError

MAX_TOKENS = 300  # spoken replies are short; also bounds cost per turn


def resample_24k_to_16k(pcm: bytes) -> bytes:
    """Linear 3:2 downsample for providers that only emit 24 kHz PCM.

    Input length must be a multiple of 6 bytes (3 samples); callers carry the rest.
    Linear interpolation without a low-pass filter is adequate for telephony speech
    but not high fidelity.
    """
    src = audio.bytes_to_samples(pcm)
    out: list[float] = []
    for i in range(0, len(src) - len(src) % 3, 3):
        a, b, c = src[i], src[i + 1], src[i + 2]
        out.extend((a, (b + c) / 2))  # 3 samples at 24k -> 2 samples at 16k
    return audio.samples_to_bytes(out)


# ------------------------------------------------------------- message shaping
def to_openai_messages(system: str, messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for m in messages:
        if m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
        elif m.tool_calls:
            out.append(
                {
                    "role": "assistant",
                    "content": m.content or None,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                        }
                        for c in m.tool_calls
                    ],
                }
            )
        else:
            out.append({"role": m.role, "content": m.content})
    return out


def to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)  # parallel results share one user turn
            else:
                out.append({"role": "user", "content": [block]})
        elif m.tool_calls:
            blocks: list[dict[str, Any]] = (
                [{"type": "text", "text": m.content}] if m.content else []
            )
            blocks += [
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                for c in m.tool_calls
            ]
            out.append({"role": "assistant", "content": blocks})
        else:
            out.append({"role": m.role, "content": m.content})
    return out


# ------------------------------------------------------------------------- LLM
class AnthropicLLM:
    """Anthropic Messages API, streaming, native tool use. Needs ANTHROPIC_API_KEY."""

    def __init__(self, api_key: str, model: str) -> None:
        import anthropic

        self._client = anthropic.AsyncAnthropic(api_key=api_key)
        self._model = model

    async def stream(
        self, system: str, messages: list[Message], tools: list[dict[str, Any]]
    ) -> AsyncIterator[LLMChunk]:
        specs = [
            {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
            for t in tools
        ]
        try:
            async with self._client.messages.stream(
                model=self._model,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=to_anthropic_messages(messages),  # type: ignore[arg-type]
                tools=specs,  # type: ignore[arg-type]
            ) as stream:
                async for text in stream.text_stream:
                    yield text
                final = await stream.get_final_message()
        except Exception as exc:  # SDK errors may embed request details
            raise ProviderError(f"anthropic request failed: {type(exc).__name__}") from None
        for block in final.content:
            if block.type == "tool_use" and isinstance(block.input, dict):
                yield ToolCall(block.id, block.name, block.input)


class OpenAILLM:
    """OpenAI Chat Completions, streaming, function calling. Needs OPENAI_API_KEY."""

    def __init__(self, api_key: str, model: str) -> None:
        import openai

        self._client = openai.AsyncOpenAI(api_key=api_key)
        self._model = model

    async def stream(
        self, system: str, messages: list[Message], tools: list[dict[str, Any]]
    ) -> AsyncIterator[LLMChunk]:
        specs: Any = [{"type": "function", "function": t} for t in tools]
        wire_messages: Any = to_openai_messages(system, messages)
        partial: dict[int, dict[str, str]] = {}
        try:
            resp = await self._client.chat.completions.create(
                model=self._model,
                messages=wire_messages,
                tools=specs,
                max_completion_tokens=MAX_TOKENS,
                stream=True,
            )
            async for chunk in resp:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content
                for tc in delta.tool_calls or []:
                    slot = partial.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                    slot["id"] += tc.id or ""
                    if tc.function:
                        slot["name"] += tc.function.name or ""
                        slot["args"] += tc.function.arguments or ""
        except Exception as exc:
            raise ProviderError(f"openai request failed: {type(exc).__name__}") from None
        for _, slot in sorted(partial.items()):
            try:
                args = json.loads(slot["args"] or "{}")
            except ValueError:
                args = {}
            yield ToolCall(slot["id"], slot["name"], args if isinstance(args, dict) else {})


# ------------------------------------------------------------------------- STT
class FasterWhisperSTT:
    """Local CPU transcription with faster-whisper (CTranslate2; no torch)."""

    def __init__(self, model_size: str) -> None:
        from faster_whisper import WhisperModel  # needs `pip install faster-whisper`

        self._model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def _run(self, pcm: bytes) -> str:
        import numpy as np

        data = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = self._model.transcribe(data, language="en", vad_filter=False)
        return " ".join(s.text.strip() for s in segments).strip()

    async def transcribe(self, pcm: bytes) -> str:
        return await asyncio.to_thread(self._run, pcm)  # keep the event loop free


class OpenAISTT:
    """OpenAI audio transcription endpoint. Needs OPENAI_API_KEY."""

    def __init__(self, api_key: str, model: str) -> None:
        import openai

        self._client = openai.AsyncOpenAI(api_key=api_key)
        self._model = model

    async def transcribe(self, pcm: bytes) -> str:
        try:
            result = await self._client.audio.transcriptions.create(
                model=self._model, file=("utterance.wav", audio.pcm_to_wav(pcm), "audio/wav")
            )
        except Exception as exc:
            raise ProviderError(f"openai stt failed: {type(exc).__name__}") from None
        return str(result.text).strip()


# ------------------------------------------------------------------------- TTS
class OpenAITTS:
    """OpenAI speech endpoint streaming raw 24 kHz PCM, resampled to 16 kHz."""

    def __init__(self, api_key: str, model: str, voice: str) -> None:
        import openai

        self._client = openai.AsyncOpenAI(api_key=api_key)
        self._model = model
        self._voice = voice

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        carry = b""
        try:
            async with self._client.audio.speech.with_streaming_response.create(
                model=self._model, voice=self._voice, input=text, response_format="pcm"
            ) as resp:
                async for raw in resp.iter_bytes(chunk_size=4800):
                    data = carry + raw
                    usable = len(data) - len(data) % 6
                    carry = data[usable:]
                    if usable:
                        yield resample_24k_to_16k(data[:usable])
        except Exception as exc:
            raise ProviderError(f"openai tts failed: {type(exc).__name__}") from None
