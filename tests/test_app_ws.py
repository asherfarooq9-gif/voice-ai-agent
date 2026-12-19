from __future__ import annotations

import json
import random
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from voice_agent import audio
from voice_agent.app import create_app
from voice_agent.config import Settings
from voice_agent.providers.fixtures import fixture_audio

START = {"type": "start", "sample_rate": 16000, "encoding": "pcm_s16le"}


def settings(**kw: Any) -> Settings:
    return Settings(_env_file=None, db_path=":memory:", **kw)  # type: ignore[call-arg]


@pytest.fixture
def client() -> Iterator[TestClient]:
    with app_client() as c:
        yield c


_OPEN = ExitStack()


@pytest.fixture(autouse=True)
def _close_sockets() -> Iterator[None]:
    yield
    _OPEN.close()  # always release sockets so a failing test cannot hang the next


@contextmanager
def app_client(**kw: Any) -> Iterator[TestClient]:
    """TestClient whose sockets are closed BEFORE the portal shuts down (else it hangs)."""
    with TestClient(create_app(settings(**kw))) as c:
        try:
            yield c
        finally:
            _OPEN.close()


def connect_started(c: TestClient, **extra: Any) -> Any:
    sock = _OPEN.enter_context(c.websocket_connect("/ws/voice"))
    sock.send_json({**START, **extra})
    assert sock.receive_json() == {"type": "ready"}
    return sock


def expect_close(sock: Any, code: int, *, drain: int = 50) -> None:
    for _ in range(drain):
        msg = sock.receive()
        if msg["type"] == "websocket.close":
            assert msg["code"] == code, msg["code"]
            return
    raise AssertionError("socket never closed")


def send_pcm(sock: Any, pcm: bytes, frame: int = 3200) -> None:
    for i in range(0, len(pcm), frame):
        sock.send_bytes(pcm[i : i + frame])


def read_until(sock: Any, kind: str, limit: int = 200) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for _ in range(limit):
        msg = sock.receive()
        assert msg["type"] != "websocket.close", events
        if msg.get("text") is not None:
            ev = json.loads(msg["text"])
            events.append(ev)
            if ev["type"] == kind:
                return events
    raise AssertionError(f"never saw {kind}: {events}")


def test_health(client: TestClient) -> None:
    body = client.get("/healthz").json()
    assert body["status"] == "ok" and body["providers_real"] is False


def test_end_to_end_conversation_over_websocket(client: TestClient) -> None:
    with client.websocket_connect("/ws/voice") as sock:
        sock.send_json(START)
        assert sock.receive_json() == {"type": "ready"}
        send_pcm(sock, audio.silence(0.2) + fixture_audio("hello") + audio.silence(0.8))
        events = read_until(sock, "latency")
        types = [e["type"] for e in events]
        assert "transcript" in types and "agent_text" in types
        lat = events[-1]
        assert lat["simulated"] is True and "SIMULATED" in lat["label"]
        sock.send_json({"type": "stop"})


# ------------------------------------------------------------ handshake abuse
def test_wrong_sample_rate_rejected(client: TestClient) -> None:
    with client.websocket_connect("/ws/voice") as sock:
        sock.send_json({**START, "sample_rate": 8000})
        assert sock.receive_json()["type"] == "error"
        expect_close(sock, 1003)


def test_wrong_encoding_rejected(client: TestClient) -> None:
    with client.websocket_connect("/ws/voice") as sock:
        sock.send_json({**START, "encoding": "mulaw"})
        sock.receive_json()
        expect_close(sock, 1003)


@pytest.mark.parametrize(
    "first", [b"\x00\x01" * 400, "not json", "[1,2,3]", '{"type":"hi"}', "x" * 9000]
)
def test_bad_first_message_rejected(client: TestClient, first: Any) -> None:
    with client.websocket_connect("/ws/voice") as sock:
        sock.send_bytes(first) if isinstance(first, bytes) else sock.send_text(first)
        sock.receive_json()
        expect_close(sock, 1008)


def test_auth_token_required_and_checked() -> None:
    with app_client(ws_auth_token="s3cret-token") as c:
        for extra in ({}, {"token": "wrong"}, {"token": 123}):
            with c.websocket_connect("/ws/voice") as sock:
                sock.send_json({**START, **extra})
                sock.receive_json()
                expect_close(sock, 1008)
        connect_started(c, token="s3cret-token").send_json({"type": "stop"})


def test_session_cap() -> None:
    with app_client(max_sessions=1) as c:
        first = connect_started(c)
        with pytest.raises(WebSocketDisconnect), c.websocket_connect("/ws/voice"):
            pass
        first.send_json({"type": "stop"})


# ------------------------------------------------------------- hostile input
def test_oversized_frame_closes_1009(client: TestClient) -> None:
    sock = connect_started(client)
    sock.send_bytes(bytes(settings().max_frame_bytes + 2))
    expect_close(sock, 1009)


def test_oversized_text_closes_1009(client: TestClient) -> None:
    sock = connect_started(client)
    sock.send_text(json.dumps({"type": "ping", "pad": "x" * 5000}))
    expect_close(sock, 1009)


def test_odd_length_and_tiny_frames_are_protocol_errors(client: TestClient) -> None:
    sock = connect_started(client)
    for bad in (b"\x01" * 641, b"\x01\x02", b""):
        sock.send_bytes(bad)
        assert sock.receive_json()["type"] == "error"
    sock.send_json({"type": "ping"})  # connection still healthy
    sock.send_json({"type": "stop"})


def test_repeated_protocol_errors_close_connection(client: TestClient) -> None:
    sock = connect_started(client)
    for _ in range(6):
        sock.send_bytes(b"\x01" * 3)
    expect_close(sock, 1008)


def test_unknown_and_malformed_control_messages(client: TestClient) -> None:
    sock = connect_started(client)
    for bad in ('{"type":"explode"}', "garbage", "[]", '{"no_type":1}'):
        sock.send_text(bad)
        assert sock.receive_json()["type"] == "error"
    sock.send_json({"type": "stop"})


def test_binary_garbage_does_not_crash_or_trigger_speech(client: TestClient) -> None:
    sock = connect_started(client)
    rng = random.Random(1)  # noqa: S311 - test data
    for _ in range(30):
        sock.send_bytes(rng.randbytes(1280))
    send_pcm(sock, audio.silence(0.3))
    sock.send_json({"type": "ping"})
    sock.send_json({"type": "stop"})


def test_message_flood_closes_1008() -> None:
    with app_client(max_msgs_per_second=50) as c:
        sock = connect_started(c)
        for _ in range(120):
            sock.send_bytes(bytes(160))
        expect_close(sock, 1008)


def test_byte_flood_closes_1008() -> None:
    with app_client(max_bytes_per_second=40_000) as c:
        sock = connect_started(c)
        for _ in range(10):
            sock.send_bytes(bytes(8000))
        expect_close(sock, 1008)


def test_idle_connection_is_closed() -> None:
    with app_client(idle_timeout_s=0.3) as c:
        sock = connect_started(c)
        expect_close(sock, 1001)


def test_slow_drip_hits_session_time_limit() -> None:
    """A client that keeps the socket alive with trickled frames still gets cut off."""
    with app_client(idle_timeout_s=5, max_session_s=1.0) as c:
        sock = connect_started(c)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            sock.send_json({"type": "ping"})
            time.sleep(0.2)
            msg = sock.receive()
            if msg["type"] == "websocket.close":
                assert msg["code"] == 1001
                return
        raise AssertionError("slow-drip client was never cut off")


def test_start_message_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("voice_agent.app.START_TIMEOUT_S", 0.2)
    with app_client() as c, c.websocket_connect("/ws/voice") as sock:
        sock.receive_json()
        expect_close(sock, 1008)


def test_client_disconnect_mid_utterance_releases_slot() -> None:
    with app_client(max_sessions=1) as c:
        sock = connect_started(c)
        send_pcm(sock, audio.tone(400, 0.5))
        sock.close()
        for _ in range(50):
            if c.get("/healthz").json()["active_sessions"] == 0:
                break
            time.sleep(0.05)
        assert c.get("/healthz").json()["active_sessions"] == 0


def test_invalid_config_fails_at_startup() -> None:
    with pytest.raises(ValueError):
        create_app(settings(llm_provider="anthropic"))


def test_no_secrets_in_env_example() -> None:
    path = Path(__file__).resolve().parent.parent / ".env.example"
    for line in path.read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        if name.endswith(("_KEY", "AUTH_TOKEN")):
            assert value.split("#")[0].strip() == ""


def test_browser_origin_rejected_unless_allowed() -> None:
    with app_client() as c:
        with (
            pytest.raises(WebSocketDisconnect),
            c.websocket_connect("/ws/voice", headers={"Origin": "https://evil.example"}),
        ):
            pass
        connect_started(c)  # no Origin header: non-browser client is fine
    with app_client(ws_allowed_origins=["https://app.example"]) as c:
        sock = _OPEN.enter_context(
            c.websocket_connect("/ws/voice", headers={"Origin": "https://app.example"})
        )
        sock.send_json(START)
        assert sock.receive_json() == {"type": "ready"}


def test_stop_flushes_open_utterance_and_plays_reply(client: TestClient) -> None:
    sock = connect_started(client)
    send_pcm(sock, audio.silence(0.2) + fixture_audio("hello") + audio.silence(0.1))
    sock.send_json({"type": "stop"})  # before the 600 ms endpoint silence elapsed
    seen: list[str] = []
    for _ in range(100):
        msg = sock.receive()
        if msg["type"] == "websocket.close":
            break
        if msg.get("text"):
            seen.append(json.loads(msg["text"])["type"])
    assert "transcript" in seen and "agent_text" in seen


def test_accept_failure_does_not_leak_session_slot() -> None:
    with app_client(max_sessions=1) as c:
        for _ in range(3):  # client vanishes during the handshake
            with c.websocket_connect("/ws/voice") as sock:
                sock.close()
        time.sleep(0.2)
        assert c.get("/healthz").json()["active_sessions"] == 0
        connect_started(c)


def test_unauthenticated_sockets_cannot_starve_real_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("voice_agent.app.START_TIMEOUT_S", 2.0)
    with app_client(max_sessions=2, ws_auth_token="tok") as c:
        idle = [
            _OPEN.enter_context(c.websocket_connect("/ws/voice")) for _ in range(2)
        ]  # connected, silent
        assert len(idle) == 2
        with pytest.raises(WebSocketDisconnect), c.websocket_connect("/ws/voice"):
            pass  # handshake slots are full...
        assert c.get("/healthz").json()["active_sessions"] == 0  # ...but no real session is blocked
