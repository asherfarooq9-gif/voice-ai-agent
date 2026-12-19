from __future__ import annotations

import pytest

from voice_agent import audio
from voice_agent.vad import (
    Endpointer,
    EndReason,
    VadConfig,
    VadEventKind,
    frame_features,
    is_speech,
)

CFG = VadConfig()


def run(ep: Endpointer, pcm: bytes, chunk: int = 640) -> list:
    events = []
    for i in range(0, len(pcm), chunk):
        events.extend(ep.feed(pcm[i : i + chunk]))
    return events


def kinds(events: list) -> list[VadEventKind]:
    return [e.kind for e in events]


def test_features_silence_and_tone() -> None:
    db, zcr = frame_features(audio.silence(0.02))
    assert db == -120.0 and zcr == 0.0
    db, zcr = frame_features(audio.tone(440, 0.02))
    assert -12 < db < -6
    assert 0.04 < zcr < 0.1


def test_noise_rejected_by_zcr_even_when_loud() -> None:
    frame = audio.noise(0.02, amplitude=0.4)
    db, zcr = frame_features(frame)
    assert db > CFG.energy_db_threshold
    assert zcr > CFG.zcr_max
    assert not is_speech(frame, CFG)


def test_quiet_tone_below_energy_threshold() -> None:
    assert not is_speech(audio.tone(300, 0.02, amplitude=0.001), CFG)  # about -70 dBFS


def test_silence_only_never_triggers() -> None:
    ep = Endpointer()
    assert run(ep, audio.silence(5)) == []
    assert ep.flush() == []


def test_noise_only_never_triggers() -> None:
    assert run(Endpointer(), audio.noise(3, 0.5)) == []


def test_tone_then_silence_yields_start_and_end() -> None:
    ep = Endpointer()
    pcm = audio.silence(0.3) + audio.tone(400, 1.0) + audio.silence(1.0)
    events = run(ep, pcm)
    assert kinds(events) == [VadEventKind.SPEECH_START, VadEventKind.SPEECH_END]
    end = events[1]
    assert end.reason is EndReason.SILENCE
    # utterance holds the speech plus the trailing silence and some pre-roll
    assert 1.0 < audio.duration_s(end.audio) < 1.9


def test_short_click_does_not_start() -> None:
    pcm = audio.silence(0.2) + audio.tone(400, 0.04) + audio.silence(1.0)
    assert run(Endpointer(), pcm) == []


def test_pause_shorter_than_endpoint_keeps_one_utterance() -> None:
    pcm = audio.tone(400, 0.5) + audio.silence(0.3) + audio.tone(400, 0.5) + audio.silence(1.0)
    events = run(Endpointer(), pcm)
    assert kinds(events) == [VadEventKind.SPEECH_START, VadEventKind.SPEECH_END]


def test_two_utterances() -> None:
    pcm = (audio.tone(400, 0.5) + audio.silence(1.0)) * 2
    events = run(Endpointer(), pcm)
    assert kinds(events) == [VadEventKind.SPEECH_START, VadEventKind.SPEECH_END] * 2


def test_clipped_audio_is_still_detected_and_flagged() -> None:
    clipped = audio.clipped_tone(300, 0.5)
    assert audio.clipping_ratio(clipped) > 0.3
    events = run(Endpointer(), clipped + audio.silence(1.0))
    assert kinds(events) == [VadEventKind.SPEECH_START, VadEventKind.SPEECH_END]


def test_very_long_utterance_is_force_ended_and_bounded() -> None:
    cfg = VadConfig(max_utterance_frames=100)  # 2 s cap for a fast test
    ep = Endpointer(cfg)
    events = run(ep, audio.tone(400, 5.0))
    ends = [e for e in events if e.kind is VadEventKind.SPEECH_END]
    assert ends and all(e.reason is EndReason.MAX_LENGTH for e in ends)
    assert all(len(e.audio) <= 100 * audio.FRAME_BYTES for e in ends)


def test_default_cap_is_fifteen_seconds() -> None:
    ends = [
        e for e in run(Endpointer(), audio.tone(400, 16.0)) if e.kind is VadEventKind.SPEECH_END
    ]
    assert len(ends) == 1
    assert audio.duration_s(ends[0].audio) == pytest.approx(15.0, abs=0.05)


def test_odd_sized_chunks_are_reassembled() -> None:
    pcm = audio.tone(400, 0.5) + audio.silence(1.0)
    events = run(Endpointer(), pcm, chunk=317)
    assert kinds(events) == [VadEventKind.SPEECH_START, VadEventKind.SPEECH_END]


def test_flush_closes_open_utterance() -> None:
    ep = Endpointer()
    events = run(ep, audio.tone(400, 0.5))
    assert kinds(events) == [VadEventKind.SPEECH_START]
    assert kinds(ep.flush()) == [VadEventKind.SPEECH_END]
    assert not ep.in_speech


def test_reset_clears_state() -> None:
    ep = Endpointer()
    run(ep, audio.tone(400, 0.5))
    assert ep.in_speech
    ep.reset()
    assert not ep.in_speech


def test_invalid_config_rejected() -> None:
    with pytest.raises(ValueError):
        VadConfig(start_frames=0)
    with pytest.raises(ValueError):
        VadConfig(preroll_frames=-1)
