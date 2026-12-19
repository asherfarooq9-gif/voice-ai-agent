"""Conversation memory with a hard token budget.

The budget is a *hard* cap on the estimated size of what we send to the LLM:
system prompt + kept history <= budget, always. We drop whole oldest turns
(a turn = one user message and everything that followed it) so a tool call is
never separated from its result, which providers reject. If even the newest
turn does not fit, its text is truncated rather than the budget exceeded.

Token counting is an estimate (4 chars ~ 1 token, rounded up, plus 4 tokens
per-message overhead). It is a conservative heuristic, not a real tokenizer;
keep headroom below the model's true context limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

MESSAGE_OVERHEAD = 4


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant", "tool"]
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str = ""

    def tokens(self) -> int:
        extra = sum(estimate_tokens(f"{c.name}{c.arguments}") for c in self.tool_calls)
        return estimate_tokens(self.content) + extra + MESSAGE_OVERHEAD


class ConversationMemory:
    def __init__(self, system_prompt: str, budget_tokens: int) -> None:
        self.system_prompt = system_prompt
        self.budget = budget_tokens
        self._system_tokens = estimate_tokens(system_prompt) + MESSAGE_OVERHEAD
        if self._system_tokens >= budget_tokens:
            raise ValueError("token budget must exceed the system prompt size")
        self._messages: list[Message] = []

    @property
    def messages(self) -> list[Message]:
        return list(self._messages)

    def used_tokens(self) -> int:
        return self._system_tokens + sum(m.tokens() for m in self._messages)

    def add(self, message: Message) -> None:
        self._messages.append(message)
        self._enforce()

    def annotate_last_assistant(self, suffix: str) -> None:
        """Append a note to the newest assistant message (e.g. it was cut off)."""
        if self._messages and self._messages[-1].role == "assistant":
            self._messages[-1] = replace(
                self._messages[-1], content=self._messages[-1].content + suffix
            )
            self._enforce()

    def _enforce(self) -> None:
        while self.used_tokens() > self.budget:
            starts = [i for i, m in enumerate(self._messages) if m.role == "user"]
            if len(starts) > 1:
                del self._messages[: starts[1]]  # drop the oldest whole turn
                continue
            self._truncate_last()
            return

    def _truncate_last(self) -> None:
        """One turn left and still too big: shrink plain assistant text, else drop the turn.

        User text (which carries the untrusted-data delimiters) and tool JSON are never
        cut mid-way, and dropping the whole turn keeps tool calls paired with results.
        Settings validation guarantees headroom so this is a last resort.
        """
        plain = [
            i for i, m in enumerate(self._messages) if m.role == "assistant" and not m.tool_calls
        ]
        for idx in sorted(plain, key=lambda i: -self._messages[i].tokens()):
            overflow = self.used_tokens() - self.budget
            if overflow <= 0:
                return
            msg = self._messages[idx]
            keep = max(len(msg.content) - overflow * 4 - 16, 0)
            self._messages[idx] = replace(msg, content=msg.content[:keep] + " [truncated]")
        if self.used_tokens() > self.budget:
            self._messages.clear()
