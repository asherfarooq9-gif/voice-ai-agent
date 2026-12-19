"""Provider factory: choose fakes or real adapters from settings."""

from __future__ import annotations

from dataclasses import dataclass

from voice_agent.clock import Clock
from voice_agent.config import Settings
from voice_agent.providers.base import LLM, STT, TTS
from voice_agent.providers.fake import FakeSTT, FakeTTS, ScriptedLLM


@dataclass(frozen=True)
class Providers:
    stt: STT
    llm: LLM
    tts: TTS


def build_providers(settings: Settings, clock: Clock) -> Providers:
    """Real adapters are imported lazily so offline runs need no vendor SDKs."""
    from voice_agent.providers import real

    stt: STT
    llm: LLM
    tts: TTS
    if settings.stt_provider == "faster_whisper":
        stt = real.FasterWhisperSTT(settings.stt_model)
    elif settings.stt_provider == "openai":
        stt = real.OpenAISTT(settings.openai_api_key.get_secret_value(), settings.openai_stt_model)
    else:
        stt = FakeSTT(clock)

    if settings.llm_provider == "anthropic":
        llm = real.AnthropicLLM(settings.anthropic_api_key.get_secret_value(), settings.llm_model)
    elif settings.llm_provider == "openai":
        llm = real.OpenAILLM(settings.openai_api_key.get_secret_value(), settings.llm_model)
    else:
        llm = ScriptedLLM(clock)

    if settings.tts_provider == "openai":
        tts = real.OpenAITTS(
            settings.openai_api_key.get_secret_value(),
            settings.openai_tts_model,
            settings.openai_tts_voice,
        )
    else:
        tts = FakeTTS(clock)
    return Providers(stt, llm, tts)
