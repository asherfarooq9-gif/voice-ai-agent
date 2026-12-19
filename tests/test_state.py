from __future__ import annotations

import itertools

import pytest

from voice_agent.state import TRANSITIONS, Event, InvalidTransition, State, TurnStateMachine


@pytest.mark.parametrize(("state", "event"), list(itertools.product(State, Event)))
def test_every_state_event_pair(state: State, event: Event) -> None:
    sm = TurnStateMachine()
    sm._state = state  # noqa: SLF001 - exhaustive test drives each start state
    if (state, event) in TRANSITIONS:
        assert sm.can(event)
        assert sm.fire(event) is TRANSITIONS[(state, event)]
    else:
        assert not sm.can(event)
        with pytest.raises(InvalidTransition):
            sm.fire(event)
        assert sm.state is state  # failed transition must not mutate state


def test_error_and_reset_reach_idle_from_everywhere() -> None:
    for state in State:
        for ev in (Event.ERROR, Event.RESET):
            assert TRANSITIONS[(state, ev)] is State.IDLE


def test_happy_path_and_barge_in_path() -> None:
    sm = TurnStateMachine()
    for ev, expect in [
        (Event.SPEECH_START, State.LISTENING),
        (Event.SPEECH_END, State.THINKING),
        (Event.RESPONSE_READY, State.SPEAKING),
        (Event.SPEECH_START, State.INTERRUPTED),
        (Event.CANCEL_COMPLETE, State.LISTENING),
        (Event.SPEECH_END, State.THINKING),
        (Event.NO_RESPONSE, State.IDLE),
    ]:
        assert sm.fire(ev) is expect


def test_all_states_reachable() -> None:
    reachable = {State.IDLE}
    frontier = [State.IDLE]
    while frontier:
        s = frontier.pop()
        for (src, _), dst in TRANSITIONS.items():
            if src is s and dst not in reachable:
                reachable.add(dst)
                frontier.append(dst)
    assert reachable == set(State)
