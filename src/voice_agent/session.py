"""One call: wires VAD -> STT -> LLM(+tools) -> TTS and owns the turn state machine.

Concurrency model (why barge-in is race-free):

* ``feed()`` runs on the receive loop and never blocks on the pipeline. The
  pipeline for one caller utterance is a single asyncio task (``_turn_task``)
  covering both THINKING and SPEAKING.
* A barge-in cancels that task and *awaits its cancellation* before the state
  moves on, so a stale task can never write to the client or the state machine
  after the caller has taken the floor.
* The task's final transition (TTS_DONE) has no ``await`` between its state check
  and the state change, so it is atomic on the event loop: a barge-in sees either
  SPEAKING (cancels) or IDLE (ordinary new utterance), never a half state.
* Tool execution is synchronous, so cancellation cannot land between "booking
  written" and "result recorded in memory".
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Protocol

from voice_agent import audio
from voice_agent.calendar_db import Calendar
from voice_agent.clock import Clock, LatencyTracker
from voice_agent.config import Settings
from voice_agent.memory import ConversationMemory, Message, ToolCall
from voice_agent.privacy import describe_text, log_kv
from voice_agent.prompts import SYSTEM_PROMPT, wrap_caller_speech
from voice_agent.providers import Providers
from voice_agent.state import Event, State, TurnStateMachine
from voice_agent.tools import TOOL_SPECS, ToolExecutor
from voice_agent.vad import Endpointer, EndReason, VadEvent, VadEventKind

log = logging.getLogger(__name__)

INTERRUPT_MARK = " [interrupted by caller]"


class Output(Protocol):
    async def event(self, payload: dict[str, object]) -> None: ...

    async def audio(self, pcm: bytes) -> None: ...


class VoiceSession:
    def __init__(
        self,
        settings: Settings,
        providers: Providers,
        calendar: Calendar,
        clock: Clock,
        output: Output,
        wall: Callable[[], float] = time.monotonic,
    ) -> None:
        self._s = settings
        self._p = providers
        self._out = output
        self._wall = wall
        self.sm = TurnStateMachine()
        self.endpointer = Endpointer()
        self.memory = ConversationMemory(SYSTEM_PROMPT, settings.memory_token_budget)
        self.tools = ToolExecutor(calendar)
        self.latency = LatencyTracker(clock)
        self.turn_no = 0
        self.interruptions = 0
        self._task: asyncio.Task[None] | None = None
        self._listen_started = 0.0
        self._last_reply_complete = True  # was the previous reply fully played out?

    # ------------------------------------------------------------ public API
    @property
    def state(self) -> State:
        return self.sm.state

    async def feed(self, chunk: bytes) -> None:
        for ev in self.endpointer.feed(chunk):
            await self._on_vad(ev)

    async def check_listen_deadline(self) -> None:
        """Slow-drip guard: a caller trickling audio cannot hold LISTENING forever."""
        if (
            self.state is State.LISTENING
            and self._wall() - self._listen_started > self._s.max_listen_wall_s
        ):
            log_kv(log, logging.WARNING, "listen_deadline_exceeded")
            for ev in self.endpointer.flush():
                await self._on_vad(ev)

    async def finish(self) -> None:
        """End of input (WAV file ended): close an open utterance."""
        for ev in self.endpointer.flush():
            await self._on_vad(ev)

    async def wait_idle(self) -> None:
        """Wait for the in-flight turn, if any (used by the sequential CLI)."""
        task = self._task
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    async def aclose(self) -> None:
        await self._cancel_turn()
        self.sm.fire(Event.RESET)

    # ------------------------------------------------------------------- VAD
    async def _on_vad(self, ev: VadEvent) -> None:
        if ev.kind is VadEventKind.SPEECH_START:
            await self._on_speech_start()
        elif self.sm.can(Event.SPEECH_END):
            self.sm.fire(Event.SPEECH_END)
            await self._emit_state()
            self._task = asyncio.create_task(self._run_turn(ev))
        else:  # should not happen; fail loudly in logs but keep serving
            log_kv(log, logging.WARNING, "speech_end_ignored", state=self.state.value)

    async def _on_speech_start(self) -> None:
        if self.state in (State.SPEAKING, State.THINKING):
            await self._barge_in()
        elif self.sm.can(Event.SPEECH_START):
            self.sm.fire(Event.SPEECH_START)
            self._listen_started = self._wall()
            await self._emit_state()

    async def _barge_in(self) -> None:
        """Caller talks over the agent: stop everything, then listen."""
        was = self.state
        self.sm.fire(Event.SPEECH_START)  # -> INTERRUPTED
        self.interruptions += 1
        await self._cancel_turn()
        await self._out.event({"type": "interrupt"})  # client must flush its playback buffer
        self.sm.fire(Event.CANCEL_COMPLETE)  # -> LISTENING
        self._listen_started = self._wall()
        log_kv(log, logging.INFO, "barge_in", during=was.value)
        await self._emit_state()

    async def _cancel_turn(self) -> None:
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    async def _emit_state(self) -> None:
        await self._out.event({"type": "state", "state": self.state.value})

    # -------------------------------------------------------------- pipeline
    async def _run_turn(self, ev: VadEvent) -> None:
        try:
            await self._pipeline(ev)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log_kv(log, logging.ERROR, "turn_failed", error=type(exc).__name__)
            self.sm.fire(Event.ERROR)
            try:
                await self._out.event({"type": "error", "message": "internal error"})
                await self._emit_state()
            except Exception:  # client already gone
                log.debug("could not report turn failure")

    async def _pipeline(self, ev: VadEvent) -> None:
        self.latency.reset()
        if ev.reason is EndReason.MAX_LENGTH:
            log_kv(log, logging.INFO, "utterance_truncated_at_max_length")
        self.latency.start("stt")
        transcript = (await self._p.stt.transcribe(ev.audio)).strip()
        self.latency.stop("stt")
        transcript = transcript[: self._s.max_transcript_chars]
        log_kv(
            log,
            logging.INFO,
            "transcribed",
            text=describe_text(transcript, allow_raw=self._s.log_transcripts),
            clipping=round(audio.clipping_ratio(ev.audio), 3),
        )
        if not transcript:
            await self._finish_silently()
            return
        self.turn_no += 1
        await self._out.event({"type": "transcript", "text": transcript})
        self.memory.add(
            Message("user", wrap_caller_speech(transcript, self._s.max_transcript_chars))
        )
        reply = await self._think(transcript, readback_heard=self._last_reply_complete)
        if not reply.strip():
            await self._finish_silently()
            return
        self.memory.add(Message("assistant", reply))
        await self._speak(reply)

    async def _finish_silently(self) -> None:
        self.sm.fire(Event.NO_RESPONSE)
        await self._emit_state()

    async def _think(self, transcript: str, readback_heard: bool) -> str:
        """LLM loop. Tool calls run synchronously so cancellation is safe around writes."""
        for _ in range(self._s.max_tool_rounds):
            text_parts: list[str] = []
            calls: list[ToolCall] = []
            self.latency.start("llm_first_token")
            first = True
            async for chunk in self._p.llm.stream(SYSTEM_PROMPT, self.memory.messages, TOOL_SPECS):
                if first:
                    self.latency.stop("llm_first_token")
                    first = False
                if isinstance(chunk, str):
                    text_parts.append(chunk)
                else:
                    calls.append(chunk)
            text = "".join(text_parts).strip()
            if not calls:
                return text
            self.memory.add(Message("assistant", text, tool_calls=tuple(calls)))
            for call in calls:
                result = self.tools.execute(
                    call,
                    turn_no=self.turn_no,
                    latest_utterance=transcript,
                    readback_heard=readback_heard,
                )
                self.memory.add(Message("tool", result, tool_call_id=call.id))
        return "Sorry, I could not complete that request."

    async def _speak(self, reply: str) -> None:
        self._last_reply_complete = False
        try:
            self.sm.fire(Event.RESPONSE_READY)
            await self._emit_state()
            await self._out.event({"type": "agent_text", "text": reply})
            self.latency.start("tts_first_byte")
            first = True
            async for pcm in self._p.tts.stream(reply):
                if first:
                    self.latency.stop("tts_first_byte")
                    first = False
                await self._out.audio(pcm)
        except BaseException:  # barge-in cancellation or provider/transport failure
            self.memory.annotate_last_assistant(INTERRUPT_MARK)
            raise
        # No await between the last audio send and the state change: atomic on the loop.
        self.sm.fire(Event.TTS_DONE)
        self._last_reply_complete = True
        await self._emit_state()
        await self._out.event({"type": "latency", **self.latency.report()})
