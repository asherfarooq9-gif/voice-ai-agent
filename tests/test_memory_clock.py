from __future__ import annotations

import pytest

from voice_agent.clock import LatencyTracker, MonotonicClock, SimulatedClock
from voice_agent.memory import ConversationMemory, Message, ToolCall, estimate_tokens


def test_budget_is_hard_cap_over_many_turns() -> None:
    mem = ConversationMemory("system " * 20, budget_tokens=300)
    for i in range(200):
        mem.add(Message("user", f"question number {i} " * 5))
        mem.add(Message("assistant", f"answer {i} " * 8))
        assert mem.used_tokens() <= 300
    assert mem.messages[-1].content.startswith("answer 199")


def test_oldest_whole_turns_dropped_first() -> None:
    mem = ConversationMemory("sys", budget_tokens=200)
    for i in range(30):
        mem.add(Message("user", f"u{i} " * 10))
        mem.add(Message("assistant", f"a{i} " * 10))
    msgs = mem.messages
    assert msgs[0].role == "user"  # never starts mid-turn


def test_tool_call_never_orphaned() -> None:
    mem = ConversationMemory("sys", budget_tokens=220)
    for i in range(40):
        mem.add(Message("user", f"book {i} " * 4))
        mem.add(Message("assistant", "", tool_calls=(ToolCall(f"c{i}", "t", {"a": i}),)))
        mem.add(Message("tool", "result " * 4, tool_call_id=f"c{i}"))
        mem.add(Message("assistant", "done"))
        roles = [m.role for m in mem.messages]
        assert roles[0] == "user"
        for j, m in enumerate(mem.messages):
            if m.role == "tool":
                assert mem.messages[j - 1].tool_calls


def test_oversized_assistant_text_truncated_within_budget() -> None:
    mem = ConversationMemory("sys", budget_tokens=200)
    mem.add(Message("user", "hi"))
    mem.add(Message("assistant", "x" * 100_000))
    assert mem.used_tokens() <= 200
    assert mem.messages[-1].content.endswith("[truncated]")
    assert mem.messages[0].content == "hi"


def test_oversized_user_turn_is_dropped_whole_not_cut_mid_delimiter() -> None:
    mem = ConversationMemory("sys", budget_tokens=200)
    mem.add(Message("user", "<caller_speech>" + "x" * 100_000 + "</caller_speech>"))
    assert mem.used_tokens() <= 200
    assert all("</caller_speech>" in m.content for m in mem.messages if m.role == "user")


def test_annotate_last_assistant() -> None:
    mem = ConversationMemory("sys", budget_tokens=200)
    mem.add(Message("user", "q"))
    mem.add(Message("assistant", "a"))
    mem.annotate_last_assistant(" [cut]")
    assert mem.messages[-1].content == "a [cut]"


def test_budget_smaller_than_system_prompt_rejected() -> None:
    with pytest.raises(ValueError):
        ConversationMemory("s" * 4000, budget_tokens=200)


def test_estimate_tokens_rounds_up() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcde") == 2


async def test_simulated_clock_is_virtual_and_labelled() -> None:
    clock = SimulatedClock()
    tr = LatencyTracker(clock)
    tr.start("stt")
    await clock.sleep(0.12)
    tr.stop("stt")
    tr.stop("stt")  # second stop ignored
    rep = tr.report()
    assert rep["simulated"] is True
    assert "SIMULATED" in str(rep["label"])
    assert rep["stages_ms"] == {"stt": 120.0, "llm_first_token": None, "tts_first_byte": None}
    assert rep["sum_ms"] == 120.0
    tr.reset()
    assert tr.report()["sum_ms"] is None


def test_real_clock_not_labelled_simulated() -> None:
    rep = LatencyTracker(MonotonicClock()).report()
    assert rep["simulated"] is False and "SIMULATED" not in str(rep["label"])
