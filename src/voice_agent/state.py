"""Turn state machine: idle / listening / thinking / speaking / interrupted.

The transition table is the single source of truth and is tested exhaustively:
every (state, event) pair either appears in ``TRANSITIONS`` or raises
``InvalidTransition``. Making illegal transitions loud (instead of ignoring
them) is what surfaces race bugs in barge-in handling.
"""

from __future__ import annotations

from enum import Enum


class State(Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"


class Event(Enum):
    SPEECH_START = "speech_start"  # VAD: caller began talking
    SPEECH_END = "speech_end"  # VAD: endpoint reached
    RESPONSE_READY = "response_ready"  # LLM finished, audio about to stream
    NO_RESPONSE = "no_response"  # empty transcript / nothing to say
    TTS_DONE = "tts_done"  # all audio sent
    CANCEL_COMPLETE = "cancel_complete"  # in-flight work cancelled after barge-in
    ERROR = "error"  # pipeline failure
    RESET = "reset"  # connection (re)start


TRANSITIONS: dict[tuple[State, Event], State] = {
    (State.IDLE, Event.SPEECH_START): State.LISTENING,
    (State.LISTENING, Event.SPEECH_END): State.THINKING,
    (State.THINKING, Event.RESPONSE_READY): State.SPEAKING,
    (State.THINKING, Event.NO_RESPONSE): State.IDLE,
    # Caller talks over the agent while it is still thinking: drop the stale answer.
    (State.THINKING, Event.SPEECH_START): State.INTERRUPTED,
    # Barge-in: caller talks over the agent's audio.
    (State.SPEAKING, Event.SPEECH_START): State.INTERRUPTED,
    (State.SPEAKING, Event.TTS_DONE): State.IDLE,
    (State.INTERRUPTED, Event.CANCEL_COMPLETE): State.LISTENING,
    # ERROR and RESET are accepted everywhere and land in IDLE.
    **{(s, Event.ERROR): State.IDLE for s in State},
    **{(s, Event.RESET): State.IDLE for s in State},
}


class InvalidTransition(Exception):  # noqa: N818 - domain name reads better
    def __init__(self, state: State, event: Event) -> None:
        super().__init__(f"event {event.value!r} is not valid in state {state.value!r}")
        self.state = state
        self.event = event


class TurnStateMachine:
    def __init__(self) -> None:
        self._state = State.IDLE

    @property
    def state(self) -> State:
        return self._state

    def can(self, event: Event) -> bool:
        return (self._state, event) in TRANSITIONS

    def fire(self, event: Event) -> State:
        try:
            self._state = TRANSITIONS[(self._state, event)]
        except KeyError:
            raise InvalidTransition(self._state, event) from None
        return self._state
