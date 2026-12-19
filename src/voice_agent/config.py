"""Settings via environment (prefix VOICE_). Bad config fails loudly at startup."""

from __future__ import annotations

from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from voice_agent.memory import estimate_tokens
from voice_agent.prompts import SYSTEM_PROMPT

MIN_TURN_HEADROOM_TOKENS = 600  # room for one user turn plus tool rounds


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VOICE_", env_file=".env", extra="ignore", frozen=True
    )

    stt_provider: Literal["fake", "faster_whisper", "openai"] = "fake"
    llm_provider: Literal["fake", "anthropic", "openai"] = "fake"
    tts_provider: Literal["fake", "openai"] = "fake"
    llm_model: str = ""
    stt_model: str = "base.en"  # faster-whisper model size
    openai_stt_model: str = "whisper-1"
    openai_tts_model: str = "gpt-4o-mini-tts"
    openai_tts_voice: str = "alloy"

    anthropic_api_key: SecretStr = Field(
        default=SecretStr(""), validation_alias="ANTHROPIC_API_KEY"
    )
    openai_api_key: SecretStr = Field(default=SecretStr(""), validation_alias="OPENAI_API_KEY")
    twilio_auth_token: SecretStr = Field(
        default=SecretStr(""), validation_alias="TWILIO_AUTH_TOKEN"
    )

    # --- WebSocket hardening
    ws_auth_token: SecretStr = SecretStr("")
    # Browsers always send Origin; any web page could otherwise drive a localhost socket
    # (cross-site WebSocket hijacking). Non-browser clients send no Origin and are allowed.
    ws_allowed_origins: list[str] = Field(default_factory=list)
    max_sessions: int = Field(default=8, ge=1, le=1000)
    max_frame_bytes: int = Field(default=16_384, ge=640)  # 512 ms of audio per message
    max_text_bytes: int = Field(default=4_096, ge=64)
    max_bytes_per_second: int = Field(default=96_000, ge=32_000)  # 3x real time (32 kB/s)
    max_msgs_per_second: int = Field(default=200, ge=1)
    idle_timeout_s: float = Field(default=30.0, gt=0)
    max_session_s: float = Field(default=600.0, gt=0)
    max_listen_wall_s: float = Field(default=30.0, gt=0)  # slow-drip guard
    max_protocol_errors: int = Field(default=5, ge=1)

    # --- conversation
    memory_token_budget: int = Field(default=2_000, ge=200)
    max_transcript_chars: int = Field(default=500, ge=20)
    max_bookings_per_session: int = Field(default=2, ge=1, le=20)
    stage_timeout_s: float = Field(default=20.0, gt=0)  # STT and LLM stages
    max_tool_rounds: int = Field(default=4, ge=1, le=10)

    # --- calendar
    db_path: str = "calendar.db"
    business_tz: str = "America/New_York"
    open_hour: int = Field(default=9, ge=0, le=23)
    close_hour: int = Field(default=17, ge=1, le=24)

    # --- Twilio webhook (optional): exact public URL Twilio calls, used for signatures
    public_base_url: str = ""

    # --- logging / privacy
    log_level: str = "INFO"
    log_transcripts: bool = False

    @field_validator("business_tz")
    @classmethod
    def _tz_exists(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
            raise ValueError(f"unknown timezone {v!r}") from exc
        return v

    @model_validator(mode="after")
    def _check(self) -> Settings:
        providers = (self.stt_provider, self.llm_provider, self.tts_provider)
        if any(p != "fake" for p in providers) and not self.ws_auth_token.get_secret_value():
            raise ValueError("VOICE_WS_AUTH_TOKEN is required when any real provider is enabled")
        floor = estimate_tokens(SYSTEM_PROMPT) + MIN_TURN_HEADROOM_TOKENS
        if self.memory_token_budget < floor:
            raise ValueError(f"memory_token_budget must be at least {floor} (prompt + headroom)")
        if self.open_hour >= self.close_hour:
            raise ValueError("open_hour must be before close_hour")
        if self.llm_provider != "fake" and not self.llm_model:
            raise ValueError("VOICE_LLM_MODEL is required for a real LLM provider")
        keys = {
            "anthropic": self.anthropic_api_key,
            "openai": self.openai_api_key,
        }
        for name, provider in (
            ("llm", self.llm_provider),
            ("stt", self.stt_provider),
            ("tts", self.tts_provider),
        ):
            if provider in keys and not keys[provider].get_secret_value():
                raise ValueError(f"{provider.upper()}_API_KEY is required for {name}={provider}")
        return self
