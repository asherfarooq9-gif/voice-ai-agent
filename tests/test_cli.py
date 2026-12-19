from __future__ import annotations

from pathlib import Path

import pytest

from voice_agent import audio
from voice_agent.cli import main


def test_demo_runs_full_booking(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "caller: hello there" in out
    assert "Shall I confirm" in out and "all booked" in out
    assert "SIMULATED" in out


def test_fixture_then_run_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src, dst = tmp_path / "in.wav", tmp_path / "reply.wav"
    assert main(["fixture", "hello", str(src)]) == 0
    assert main(["run", str(src), "--out", str(dst)]) == 0
    reply = audio.wav_to_pcm(dst.read_bytes())
    assert len(reply) > 0
    assert "agent : Hello!" in capsys.readouterr().out


def test_run_rejects_bad_inputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", str(tmp_path / "missing.wav")]) == 2
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"RIFFnotawav")
    assert main(["run", str(bad)]) == 2
    wrong_rate = tmp_path / "rate.wav"
    import wave

    with wave.open(str(wrong_rate), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(bytes(1600))
    assert main(["run", str(wrong_rate)]) == 2
    assert "bad audio" in capsys.readouterr().err


def test_silent_wav_produces_no_reply(tmp_path: Path) -> None:
    src, dst = tmp_path / "s.wav", tmp_path / "o.wav"
    src.write_bytes(audio.pcm_to_wav(audio.silence(2)))
    assert main(["run", str(src), "--out", str(dst)]) == 0
    assert not dst.exists()


def test_unknown_fixture(tmp_path: Path) -> None:
    assert main(["fixture", "nope", str(tmp_path / "x.wav")]) == 2


def test_wav_parser_limits() -> None:
    with pytest.raises(audio.AudioError):
        audio.wav_to_pcm(bytes(audio.MAX_WAV_BYTES + 1))
    with pytest.raises(audio.AudioError):
        audio.bytes_to_samples(b"\x00")


def test_serve_refuses_public_bind_without_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICE_WS_AUTH_TOKEN", raising=False)
    assert main(["serve", "--host", "0.0.0.0"]) == 2  # noqa: S104 - testing the refusal
