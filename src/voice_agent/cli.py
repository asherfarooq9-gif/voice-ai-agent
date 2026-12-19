"""Command line: run WAV files through the pipeline, generate fixtures, serve.

The CLI feeds audio *sequentially*: after an utterance ends it waits for the
agent to finish replying before sending more. That mimics a polite caller and
keeps results deterministic. Real-time barge-in behaviour is exercised through
the WebSocket path and the tests, not here.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from voice_agent import audio
from voice_agent.calendar_db import Calendar
from voice_agent.clock import Clock, MonotonicClock, SimulatedClock
from voice_agent.config import Settings
from voice_agent.privacy import configure_logging
from voice_agent.providers import build_providers
from voice_agent.providers.fixtures import FIXTURES, fixture_audio
from voice_agent.session import VoiceSession
from voice_agent.state import State


class _Collector:
    """Output sink that prints the dialogue and gathers reply audio."""

    def __init__(self, quiet: bool) -> None:
        self.pcm = bytearray()
        self.quiet = quiet
        self.latency: dict[str, object] | None = None

    async def event(self, payload: dict[str, object]) -> None:
        kind = payload["type"]
        if kind == "latency":
            self.latency = payload
        if self.quiet:
            return
        if kind == "transcript":
            print(f"caller: {payload['text']}")
        elif kind == "agent_text":
            print(f"agent : {payload['text']}")
        elif kind == "error":
            print(f"error : {payload['message']}", file=sys.stderr)

    async def audio(self, pcm: bytes) -> None:
        self.pcm += pcm


async def run_pcm(
    pcm: bytes, settings: Settings, clock: Clock, quiet: bool = False
) -> tuple[bytes, dict[str, object] | None]:
    """Run one PCM stream through a fresh session; returns (reply audio, last latency)."""
    calendar = Calendar(
        settings.db_path, settings.business_tz, settings.open_hour, settings.close_hour
    )
    sink = _Collector(quiet)
    session = VoiceSession(settings, build_providers(settings, clock), calendar, clock, sink)
    try:
        for i in range(0, len(pcm), 3200):
            await session.feed(pcm[i : i + 3200])
            if session.state in (State.THINKING, State.SPEAKING):
                await session.wait_idle()
        await session.finish()
        await session.wait_idle()
    finally:
        await session.aclose()
        calendar.close()
    return bytes(sink.pcm), sink.latency


def _clock_for(settings: Settings) -> Clock:
    real = any(
        p != "fake" for p in (settings.stt_provider, settings.llm_provider, settings.tts_provider)
    )
    return MonotonicClock() if real else SimulatedClock()


def _settings(db: str) -> Settings:
    return Settings(db_path=db)


def _write_wav(path: Path, pcm: bytes) -> None:
    path.write_bytes(audio.pcm_to_wav(pcm))


def _print_latency(latency: dict[str, object] | None) -> None:
    if latency is not None:
        print("latency (last turn):", json.dumps(latency["stages_ms"]))
        print("  ->", latency["label"])


def cmd_run(args: argparse.Namespace) -> int:
    path = Path(args.input)
    if not path.is_file() or path.stat().st_size > audio.MAX_WAV_BYTES:
        print("input must be an existing WAV file under 10 MiB", file=sys.stderr)
        return 2
    try:
        pcm = audio.wav_to_pcm(path.read_bytes())
    except audio.AudioError as exc:
        print(f"bad audio: {exc}", file=sys.stderr)
        return 2
    settings = _settings(args.db)
    reply, latency = asyncio.run(run_pcm(pcm, settings, _clock_for(settings)))
    if args.out and reply:
        _write_wav(Path(args.out), reply)
        print(f"wrote {audio.duration_s(reply):.2f}s of reply audio to {args.out}")
    _print_latency(latency)
    return 0


def cmd_fixture(args: argparse.Namespace) -> int:
    if args.id not in FIXTURES:
        print(f"unknown fixture; choose from {sorted(FIXTURES)}", file=sys.stderr)
        return 2
    _write_wav(Path(args.out), audio.silence(0.3) + fixture_audio(args.id) + audio.silence(1.0))
    print(f"wrote synthetic fixture {args.id!r} (a pure tone, not speech) to {args.out}")
    return 0


def cmd_demo(_args: argparse.Namespace) -> int:
    """Booking conversation: caller asks, agent reads back, caller says yes."""
    settings = _settings(":memory:")
    pcm = b"".join(
        audio.silence(0.3) + fixture_audio(f) + audio.silence(1.0) for f in ("hello", "book", "yes")
    )
    _, latency = asyncio.run(run_pcm(pcm, settings, _clock_for(settings)))
    _print_latency(latency)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from voice_agent.app import create_app

    settings = Settings()
    configure_logging(settings.log_level)
    if (
        args.host not in ("127.0.0.1", "localhost", "::1")
        and not settings.ws_auth_token.get_secret_value()
    ):
        print("refusing to bind a non-loopback host without VOICE_WS_AUTH_TOKEN", file=sys.stderr)
        return 2
    uvicorn.run(
        create_app(settings),
        host=args.host,
        port=args.port,
        ws_max_size=max(settings.max_frame_bytes, settings.max_text_bytes),
        log_config=None,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="voice-agent", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run a 16 kHz mono 16-bit WAV through the agent")
    run.add_argument("input")
    run.add_argument("--out", help="write the agent's reply audio to this WAV")
    run.add_argument("--db", default=":memory:", help="SQLite calendar path (default: in memory)")
    run.set_defaults(func=cmd_run)
    fx = sub.add_parser("fixture", help="write a synthetic test WAV for the fake STT")
    fx.add_argument("id", help=f"one of {sorted(FIXTURES)}")
    fx.add_argument("out")
    fx.set_defaults(func=cmd_fixture)
    sub.add_parser("demo", help="offline booking conversation with fake providers").set_defaults(
        func=cmd_demo
    )
    sv = sub.add_parser("serve", help="start the FastAPI WebSocket service")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    configure_logging("WARNING")
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
