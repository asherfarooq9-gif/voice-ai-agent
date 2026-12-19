"""FastAPI service: /ws/voice (streaming audio) and an optional Twilio webhook.

WebSocket protocol
  client -> server  first message, JSON text:
                    {"type":"start","sample_rate":16000,"encoding":"pcm_s16le","token":"..."}
                    then binary frames of 16 kHz mono s16le PCM (even length, <= max_frame_bytes)
                    and optional {"type":"ping"} / {"type":"stop"} text messages.
  server -> client  JSON text events (state, transcript, agent_text, interrupt, latency,
                    error) and binary frames of 16 kHz mono s16le TTS audio.
                    On "interrupt" the client MUST drop any queued playback audio.

Everything from the socket is hostile until validated: sizes, rates, formats and
timing are all bounded (see Settings) and violations close the socket with a
specific code instead of being tolerated.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import parse_qs

from fastapi import FastAPI, Request, Response, WebSocket
from starlette.websockets import WebSocketDisconnect

from voice_agent import audio
from voice_agent.calendar_db import Calendar
from voice_agent.clock import MonotonicClock, SimulatedClock
from voice_agent.config import Settings
from voice_agent.limits import RateLimiter
from voice_agent.privacy import configure_logging, log_kv
from voice_agent.providers import Providers, build_providers
from voice_agent.session import VoiceSession
from voice_agent.twilio import verify_signature

log = logging.getLogger(__name__)

CLOSE_NORMAL = 1000
CLOSE_GOING_AWAY = 1001
CLOSE_UNSUPPORTED = 1003
CLOSE_POLICY = 1008
CLOSE_TOO_BIG = 1009
CLOSE_TRY_LATER = 1013
START_TIMEOUT_S = 5.0
POLL_S = 1.0
STOP_DRAIN_S = 10.0
MAX_WEBHOOK_BODY = 16_384
MIN_FRAME_BYTES = 160  # 5 ms; real clients send 20 ms. Tiny frames are a slow-drip signal.

TWIML_NOT_STREAMING = (
    '<?xml version="1.0" encoding="UTF-8"?><Response><Say>This demo endpoint verifies '
    "the Twilio signature but does not stream call audio.</Say><Hangup/></Response>"
)


class _WSOutput:
    """Serialises sends: the turn task and the receive loop both write."""

    def __init__(self, ws: WebSocket) -> None:
        self._ws = ws
        self._lock = asyncio.Lock()

    async def event(self, payload: dict[str, object]) -> None:
        async with self._lock:
            await self._ws.send_text(json.dumps(payload))

    async def audio(self, pcm: bytes) -> None:
        async with self._lock:
            await self._ws.send_bytes(pcm)


class _Violation(Exception):
    def __init__(self, code: int, reason: str) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()  # invalid config raises here, at startup
    configure_logging(cfg.log_level)
    uses_real = any(p != "fake" for p in (cfg.stt_provider, cfg.llm_provider, cfg.tts_provider))
    shared: Providers | None = build_providers(cfg, MonotonicClock()) if uses_real else None
    calendar = Calendar(cfg.db_path, cfg.business_tz, cfg.open_hour, cfg.close_hour)
    active = {"n": 0, "pre": 0}  # authenticated sessions / connections still handshaking

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        calendar.close()

    app = FastAPI(title="voice-agent", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"status": "ok", "active_sessions": active["n"], "providers_real": uses_real}

    @app.websocket("/ws/voice")
    async def voice(ws: WebSocket) -> None:
        origin = ws.headers.get("origin")
        if origin is not None and origin not in cfg.ws_allowed_origins:
            log_kv(log, logging.WARNING, "ws_origin_rejected")
            await ws.close(code=CLOSE_POLICY)
            return
        if active["n"] >= cfg.max_sessions or active["pre"] >= cfg.max_sessions:
            await ws.close(code=CLOSE_TRY_LATER)
            return
        # Unauthenticated sockets are counted separately so they cannot starve real sessions.
        # Per-IP connection limits belong in the reverse proxy.
        active["pre"] += 1
        counted_pre, counted_active = True, False
        session: VoiceSession | None = None
        out = _WSOutput(ws)
        try:
            await ws.accept()
            await _handshake(ws, cfg)
            active["pre"] -= 1
            counted_pre = False
            if active["n"] >= cfg.max_sessions:
                raise _Violation(CLOSE_TRY_LATER, "server full")
            active["n"] += 1
            counted_active = True
            clock = MonotonicClock() if shared else SimulatedClock()
            providers = shared or build_providers(cfg, clock)
            session = VoiceSession(cfg, providers, calendar, clock, out)
            await _receive_loop(ws, out, cfg, session)
            await ws.close(code=CLOSE_NORMAL)
        except _Violation as v:
            log_kv(log, logging.WARNING, "ws_violation", code=v.code, reason=v.reason)
            if session is not None:
                await session.aclose()  # stop any in-flight sender before closing the socket
            await _reject(ws, out, v)
        except WebSocketDisconnect:
            log_kv(log, logging.INFO, "ws_closed")
        except RuntimeError as exc:  # e.g. send after close; anything else is worth a warning
            log_kv(log, logging.WARNING, "ws_runtime_error", error=type(exc).__name__)
        finally:
            if counted_pre:
                active["pre"] -= 1
            if counted_active:
                active["n"] -= 1
            if session is not None:
                await session.aclose()

    @app.post("/twilio/voice")
    async def twilio_voice(request: Request) -> Response:
        token = cfg.twilio_auth_token.get_secret_value()
        if not token or not cfg.public_base_url:
            return Response(status_code=503, content="twilio webhook not configured")
        body = await _read_capped(request, MAX_WEBHOOK_BODY)
        if body is None:
            return Response(status_code=413)
        try:
            params = parse_qs(body.decode("utf-8"), keep_blank_values=True, max_num_fields=100)
        except (UnicodeDecodeError, ValueError):
            return Response(status_code=400)
        url = cfg.public_base_url.rstrip("/") + request.url.path
        if request.url.query:
            url += "?" + request.url.query
        if not verify_signature(token, url, params, request.headers.get("X-Twilio-Signature")):
            log_kv(log, logging.WARNING, "twilio_signature_rejected")
            return Response(status_code=403)
        return Response(content=TWIML_NOT_STREAMING, media_type="application/xml")

    return app


async def _read_capped(request: Request, limit: int) -> bytes | None:
    declared = request.headers.get("content-length")
    if declared is not None and (
        not (declared.isascii() and declared.isdigit()) or int(declared) > limit
    ):
        return None
    buf = bytearray()
    async for chunk in request.stream():
        buf += chunk
        if len(buf) > limit:
            return None
    return bytes(buf)


async def _reject(ws: WebSocket, out: _WSOutput, v: _Violation) -> None:
    try:
        await out.event({"type": "error", "message": v.reason})
        await ws.close(code=v.code)
    except (WebSocketDisconnect, RuntimeError):
        pass


async def _handshake(ws: WebSocket, cfg: Settings) -> None:
    try:
        msg = await asyncio.wait_for(ws.receive(), timeout=START_TIMEOUT_S)
    except TimeoutError:
        raise _Violation(CLOSE_POLICY, "start message timeout") from None
    if msg["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(msg.get("code", CLOSE_NORMAL))
    text = msg.get("text")
    if text is None or len(text.encode()) > cfg.max_text_bytes:
        raise _Violation(CLOSE_POLICY, "first message must be a small JSON start message")
    data = _parse_json(text)
    if data.get("type") != "start":
        raise _Violation(CLOSE_POLICY, "first message must be type=start")
    if data.get("sample_rate") != audio.SAMPLE_RATE or data.get("encoding") != "pcm_s16le":
        raise _Violation(CLOSE_UNSUPPORTED, "only 16000 Hz pcm_s16le mono is supported")
    expected = cfg.ws_auth_token.get_secret_value()
    if expected:
        given = data.get("token")
        if not isinstance(given, str) or not hmac.compare_digest(given.encode(), expected.encode()):
            raise _Violation(CLOSE_POLICY, "unauthorized")


def _parse_json(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except ValueError:
        raise _Violation(CLOSE_POLICY, "invalid JSON") from None
    if not isinstance(data, dict):
        raise _Violation(CLOSE_POLICY, "JSON message must be an object")
    return data


async def _receive_loop(
    ws: WebSocket, out: _WSOutput, cfg: Settings, session: VoiceSession
) -> None:
    started = last_msg = time.monotonic()
    limiter = RateLimiter(cfg.max_bytes_per_second, cfg.max_msgs_per_second, time.monotonic)
    errors = 0
    await out.event({"type": "ready"})
    while True:
        now = time.monotonic()
        if now - started > cfg.max_session_s:
            raise _Violation(CLOSE_GOING_AWAY, "session time limit reached")
        if now - last_msg > cfg.idle_timeout_s:
            raise _Violation(CLOSE_GOING_AWAY, "idle timeout")
        try:
            msg = await asyncio.wait_for(ws.receive(), timeout=min(POLL_S, cfg.idle_timeout_s))
        except TimeoutError:
            await session.check_listen_deadline()
            continue
        if msg["type"] == "websocket.disconnect":
            return
        last_msg = time.monotonic()
        data: bytes | None = msg.get("bytes")
        text: str | None = msg.get("text")
        size = len(data) if data is not None else len((text or "").encode())
        if not limiter.allow(size):
            raise _Violation(CLOSE_POLICY, "rate limit exceeded")
        try:
            if data is not None:
                await _on_audio(data, cfg, session)
            else:
                if await _on_text(text or "", cfg):
                    await _drain(session)
                    return
        except _Violation as v:
            if v.code in (CLOSE_TOO_BIG, CLOSE_UNSUPPORTED):
                raise
            errors += 1
            if errors > cfg.max_protocol_errors:
                raise _Violation(CLOSE_POLICY, "too many protocol errors") from None
            await out.event({"type": "error", "message": v.reason})
        await session.check_listen_deadline()


async def _drain(session: VoiceSession) -> None:
    """Client said stop: finish the open utterance and let the reply play (bounded)."""
    await session.finish()
    try:
        await asyncio.wait_for(session.wait_idle(), timeout=STOP_DRAIN_S)
    except TimeoutError:
        log_kv(log, logging.WARNING, "stop_drain_timeout")


async def _on_audio(data: bytes, cfg: Settings, session: VoiceSession) -> None:
    if len(data) > cfg.max_frame_bytes:
        raise _Violation(CLOSE_TOO_BIG, "audio frame too large")
    if len(data) % audio.SAMPLE_WIDTH:
        raise _Violation(CLOSE_POLICY, "audio frames must hold whole 16-bit samples")
    if len(data) < MIN_FRAME_BYTES:
        raise _Violation(CLOSE_POLICY, "audio frame too small")
    await session.feed(data)


async def _on_text(text: str, cfg: Settings) -> bool:
    """Handle a control message. Returns True when the client asked to stop."""
    if len(text.encode()) > cfg.max_text_bytes:
        raise _Violation(CLOSE_TOO_BIG, "text message too large")
    kind = _parse_json(text).get("type")
    if kind == "stop":
        return True
    if kind == "ping":
        return False
    raise _Violation(CLOSE_POLICY, "unknown message type")
