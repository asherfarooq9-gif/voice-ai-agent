from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from tests.helpers import GatedLLM, GatedTTS, Recorder, make_session, push, utterance, wait_for
from voice_agent import audio
from voice_agent.config import Settings
from voice_agent.memory import Message, ToolCall
from voice_agent.session import INTERRUPT_MARK
from voice_agent.state import State


async def test_happy_path_hello() -> None:
    out = Recorder()
    sess, _, _ = make_session(out)
    await push(sess, audio.silence(0.2) + utterance("hello"))
    await sess.wait_idle()
    assert out.states() == ["listening", "thinking", "speaking", "idle"]
    assert any(e["type"] == "transcript" and e["text"] == "hello there" for e in out.events)
    assert out.chunks and sess.state is State.IDLE
    lat = next(e for e in out.events if e["type"] == "latency")
    assert lat["simulated"] is True and "SIMULATED" in lat["label"]
    stages = lat["stages_ms"]
    assert stages == {"stt": 150.0, "llm_first_token": 300.0, "tts_first_byte": 100.0}


async def test_silence_and_noise_do_nothing() -> None:
    out = Recorder()
    sess, _, _ = make_session(out)
    await push(sess, audio.silence(2) + audio.noise(2, 0.4))
    await sess.finish()
    assert out.events == [] and sess.state is State.IDLE


async def test_unintelligible_speech_returns_to_idle_without_reply() -> None:
    out = Recorder()
    sess, _, _ = make_session(out)
    await push(sess, audio.tone(2222, 0.8) + audio.silence(0.8))
    await sess.wait_idle()
    assert out.states() == ["listening", "thinking", "idle"] and out.chunks == []


async def test_full_booking_conversation_writes_only_after_yes() -> None:
    out = Recorder()
    sess, cal, _ = make_session(out)
    await push(sess, utterance("book"))
    await sess.wait_idle()
    agent = [e["text"] for e in out.events if e["type"] == "agent_text"]
    assert "Shall I confirm" in agent[0]
    assert cal.list_day("2026-01-12") == []  # nothing written before the caller says yes
    await push(sess, utterance("yes"))
    await sess.wait_idle()
    assert [a.title for a in cal.list_day("2026-01-12")] == ["Cleaning"]
    assert "booked" in [e["text"] for e in out.events if e["type"] == "agent_text"][-1]


async def test_caller_says_no_nothing_written() -> None:
    out = Recorder()
    sess, cal, _ = make_session(out)
    await push(sess, utterance("book"))
    await sess.wait_idle()
    await push(sess, utterance("no"))
    await sess.wait_idle()
    assert cal.list_day("2026-01-12") == []


async def test_model_cannot_confirm_in_same_turn_even_if_it_tries() -> None:
    """A manipulated model calls confirm right after propose: code refuses."""
    out = Recorder()

    def propose(msgs: list[Message]) -> list[Any]:
        return [
            ToolCall(
                "1",
                "propose_booking",
                {
                    "start_local": "2026-01-12T10:00",
                    "duration_min": 30,
                    "title": "T",
                    "customer_name": "S",
                },
            )
        ]

    def confirm_immediately(msgs: list[Message]) -> list[Any]:
        pid = json.loads(msgs[-1].content)["pending_id"]
        return [ToolCall("2", "confirm_booking", {"pending_id": pid})]

    def final(msgs: list[Message]) -> list[Any]:
        assert json.loads(msgs[-1].content)["status"] == "refused"
        return ["I need you to confirm first."]

    from voice_agent.providers.fake import ScriptedLLM

    sess, cal, clock = make_session(out)
    sess._p = type(sess._p)(
        sess._p.stt, ScriptedLLM(clock, steps=[propose, confirm_immediately, final]), sess._p.tts
    )
    await push(sess, utterance("inject"))
    await sess.wait_idle()
    assert cal.list_day("2026-01-12") == []
    assert any("confirm first" in str(e.get("text")) for e in out.events)


async def test_barge_in_during_speaking_cancels_tts() -> None:
    out, tts = Recorder(), GatedTTS()
    sess, _, _ = make_session(out, tts=tts)
    await push(sess, utterance("hello"))
    await tts.started.wait()
    await wait_for(lambda: out.chunks)
    assert sess.state is State.SPEAKING
    chunks_before = len(out.chunks)
    await push(sess, audio.tone(500, 0.3))  # caller talks over the agent
    assert tts.cancelled and not tts.finished
    assert sess.state is State.LISTENING and sess.interruptions == 1
    idx = out.log.index("interrupt")
    assert "audio" not in out.log[idx:]  # nothing sent after the interrupt
    assert len(out.chunks) == chunks_before
    assert sess.memory.messages[-1].content.endswith(INTERRUPT_MARK)
    tts.release.set()
    await asyncio.sleep(0)
    assert len(out.chunks) == chunks_before  # cancelled task cannot leak audio


async def test_new_utterance_after_barge_in_is_processed() -> None:
    out, tts = Recorder(), GatedTTS()
    sess, _, _ = make_session(out, tts=tts)
    await push(sess, utterance("hello"))
    await tts.started.wait()
    tts.release.set()  # later responses may play to completion
    await push(sess, audio.tone(600, 0.8) + audio.silence(0.8))  # "yes" fixture, as interruption
    await sess.wait_idle()
    texts = [e["text"] for e in out.events if e["type"] == "transcript"]
    assert texts == ["hello there", "yes please"]


async def test_barge_in_during_thinking_cancels_llm() -> None:
    out, llm = Recorder(), GatedLLM()
    sess, _, _ = make_session(out, llm=llm)
    await push(sess, utterance("hello"))
    await llm.started.wait()
    assert sess.state is State.THINKING
    await push(sess, audio.tone(500, 0.3))
    assert llm.cancelled and sess.state is State.LISTENING
    assert out.chunks == []


async def test_barge_in_while_blocked_in_audio_send() -> None:
    out = Recorder()
    out.audio_gate = asyncio.Event()  # transport back-pressure: send never completes
    sess, _, _ = make_session(out)
    await push(sess, utterance("hello"))
    await wait_for(lambda: sess.state is State.SPEAKING)
    await push(sess, audio.tone(500, 0.3))
    assert sess.state is State.LISTENING and out.chunks == []


async def test_speech_right_after_tts_finished_is_not_a_barge_in() -> None:
    out = Recorder()
    sess, _, _ = make_session(out)
    await push(sess, utterance("hello"))
    await sess.wait_idle()
    assert sess.state is State.IDLE
    await push(sess, audio.tone(500, 0.3))
    assert sess.state is State.LISTENING and sess.interruptions == 0


async def test_rapid_repeated_barge_ins_leave_no_stray_tasks() -> None:
    out = Recorder()
    sess, _, _ = make_session(out)
    base = len(asyncio.all_tasks())
    for _ in range(25):
        await push(sess, audio.tone(300, 0.8) + audio.silence(0.7), chunk=1280)
        await push(sess, audio.tone(500, 0.2))
        await push(sess, audio.silence(0.7))
    await sess.wait_idle()
    await sess.aclose()
    assert len(asyncio.all_tasks()) <= base
    assert sess.state is State.IDLE


async def test_stt_failure_reports_error_and_recovers() -> None:
    out = Recorder()

    class Boom:
        calls = 0

        async def transcribe(self, pcm: bytes) -> str:
            Boom.calls += 1
            if Boom.calls == 1:
                raise RuntimeError("secret-detail 4158675310")
            return "hello there"

    sess, _, _ = make_session(out, stt=Boom())
    await push(sess, utterance("hello"))
    await sess.wait_idle()
    err = next(e for e in out.events if e["type"] == "error")
    assert "secret" not in json.dumps(err) and sess.state is State.IDLE
    await push(sess, utterance("hello"))
    await sess.wait_idle()
    assert out.states()[-1] == "idle" and out.chunks


async def test_tts_failure_midstream_returns_to_idle() -> None:
    out = Recorder()

    class BadTTS:
        async def stream(self, text: str) -> Any:
            yield audio.tone(300, 0.1)
            raise RuntimeError("tts down")

    sess, _, _ = make_session(out, tts=BadTTS())
    await push(sess, utterance("hello"))
    await sess.wait_idle()
    assert "error" in out.types() and sess.state is State.IDLE


async def test_slow_drip_listen_deadline_forces_endpoint() -> None:
    out = Recorder()
    now = [0.0]
    settings = Settings(_env_file=None, max_listen_wall_s=5.0)  # type: ignore[call-arg]
    sess, _, _ = make_session(out, settings=settings, wall=lambda: now[0])
    await push(sess, audio.tone(300, 0.5))  # speech starts, never ends
    assert sess.state is State.LISTENING
    now[0] = 4.0
    await sess.check_listen_deadline()
    assert sess.state is State.LISTENING
    now[0] = 6.0
    await sess.check_listen_deadline()
    await sess.wait_idle()
    assert "thinking" in out.states() and sess.state is State.IDLE


async def test_memory_budget_holds_over_long_call() -> None:
    out = Recorder()
    sess, _, _ = make_session(out)
    for _ in range(40):
        await push(sess, utterance("hello"))
        await sess.wait_idle()
        assert sess.memory.used_tokens() <= sess.memory.budget


async def test_transcripts_not_in_logs_by_default(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    out = Recorder()
    sess, _, _ = make_session(out)
    with caplog.at_level(logging.DEBUG):
        await push(sess, utterance("book"))
        await sess.wait_idle()
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "cleaning" not in text.lower() and "Sam" not in text and "redacted" in text


async def test_confirm_refused_when_readback_was_talked_over() -> None:
    """Caller barges in during the read-back with 'yes': nothing is booked."""
    out, tts = Recorder(), GatedTTS()
    sess, cal, _ = make_session(out, tts=tts)
    await push(sess, utterance("book"))
    await tts.started.wait()  # read-back is being spoken
    await push(sess, audio.tone(600, 0.8) + audio.silence(0.8))  # "yes please" over it
    tts.release.set()
    await sess.wait_idle()
    assert cal.list_day("2026-01-12") == []
    # once the read-back plays fully, a later yes works
    await push(sess, utterance("book"))
    await sess.wait_idle()
    await push(sess, utterance("yes"))
    await sess.wait_idle()
    assert len(cal.list_day("2026-01-12")) == 1


async def test_stalled_stt_times_out_and_session_recovers() -> None:
    out = Recorder()

    class Stuck:
        async def transcribe(self, pcm: bytes) -> str:
            await asyncio.Event().wait()
            return ""

    settings = Settings(_env_file=None, stage_timeout_s=0.05)  # type: ignore[call-arg]
    sess, _, _ = make_session(out, stt=Stuck(), settings=settings)
    await push(sess, utterance("hello"))
    await sess.wait_idle()
    assert "error" in out.types() and sess.state is State.IDLE


async def test_barge_in_during_thinking_after_propose_cannot_confirm() -> None:
    """Review finding: read-back never spoken because the caller cut in while thinking."""
    out, llm_gate = Recorder(), asyncio.Event()
    sess, cal, clock = make_session(out)
    inner = sess._p.llm

    class SlowSecondRound:
        calls = 0

        async def stream(
            self, system: str, messages: list[Message], tools: list[dict[str, Any]]
        ) -> Any:
            SlowSecondRound.calls += 1
            if SlowSecondRound.calls == 2:  # after propose_booking ran, before any speech
                llm_gate.set()
                await asyncio.Event().wait()
            async for c in inner.stream(system, messages, tools):
                yield c

    sess._p = type(sess._p)(sess._p.stt, SlowSecondRound(), sess._p.tts)
    await push(sess, utterance("book"))
    await llm_gate.wait()
    await push(sess, utterance("yes"))  # barges in, then answers "yes please"
    await sess.wait_idle()
    assert cal.list_day("2026-01-12") == []
