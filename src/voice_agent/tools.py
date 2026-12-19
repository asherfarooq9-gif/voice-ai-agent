"""LLM-callable tools for appointment booking, with a code-enforced confirmation step.

The model can *propose* a booking but cannot *write* one by itself:
``confirm_booking`` only succeeds when (a) a proposal exists, (b) it was made in
an EARLIER caller turn, and (c) the caller's latest utterance is a short,
unambiguous "yes". This is enforced here, in code, because anything the caller
says (or an injected instruction hidden in it) can steer the model. Failing
closed means a jailbroken model still cannot book without a real "yes".
"""

from __future__ import annotations

import json
import logging
import secrets
from dataclasses import dataclass
from typing import Any

from voice_agent.calendar_db import Calendar, CalendarError, Slot
from voice_agent.memory import ToolCall
from voice_agent.privacy import log_kv

log = logging.getLogger(__name__)

PENDING_TTL_TURNS = 3
MAX_STR = 80

_YES = frozenset(
    {"yes", "yeah", "yep", "yup", "confirm", "confirmed", "correct", "sure", "ok", "okay"}
)
# Allowlist, not denylist: EVERY word must be a yes-word or harmless filler. "are you sure?",
# "ok so what time was that" or "yes but make it four" contain other words and are refused.
_FILLER = frozenset(
    {
        "please", "thanks", "thank", "that", "that's", "thats", "is", "works", "work", "sounds",
        "good", "great", "perfect", "go", "ahead", "right", "it", "book", "absolutely",
        "definitely", "do", "and", "all",
    }
)  # fmt: skip


def is_affirmation(utterance: str) -> bool:
    """Strict yes-detector: short, no question mark, only yes/filler words. Fails closed."""
    if "?" in utterance:
        return False
    text = utterance.lower().replace("’", "'")
    words = ["".join(c for c in w if c.isalpha() or c == "'") for w in text.split()]
    words = [w for w in words if w]
    if not words or len(words) > 6:
        return False
    if not all(w in _YES or w in _FILLER for w in words):
        return False
    return any(w in _YES for w in words) or " ".join(words) in _PHRASES


_PHRASES = frozenset({"go ahead", "that works", "sounds good", "book it", "do it", "that is right"})


def _str_prop(desc: str) -> dict[str, Any]:
    return {"type": "string", "description": desc, "maxLength": MAX_STR}


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "check_availability",
        "description": "Check whether a time slot is free. Does not book anything.",
        "parameters": {
            "type": "object",
            "properties": {
                "start_local": _str_prop("Local start time, ISO format YYYY-MM-DDTHH:MM"),
                "duration_min": {"type": "integer", "minimum": 15, "maximum": 120},
                "timezone": _str_prop("IANA timezone; omit for the business timezone"),
            },
            "required": ["start_local", "duration_min"],
        },
    },
    {
        "name": "propose_booking",
        "description": (
            "Prepare a booking and read it back to the caller. Writes nothing. "
            "Afterwards ask the caller to confirm."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "start_local": _str_prop("Local start time, ISO format YYYY-MM-DDTHH:MM"),
                "duration_min": {"type": "integer", "minimum": 15, "maximum": 120},
                "title": _str_prop("Short appointment title"),
                "customer_name": _str_prop("Caller's first name"),
                "timezone": _str_prop("IANA timezone; omit for the business timezone"),
            },
            "required": ["start_local", "duration_min", "title", "customer_name"],
        },
    },
    {
        "name": "confirm_booking",
        "description": (
            "Commit a proposed booking. Only works after the caller said yes to the read-back."
        ),
        "parameters": {
            "type": "object",
            "properties": {"pending_id": _str_prop("id returned by propose_booking")},
            "required": ["pending_id"],
        },
    },
    {
        "name": "list_appointments",
        "description": "List booked appointments on one local date (times only, no names).",
        "parameters": {
            "type": "object",
            "properties": {"date": _str_prop("YYYY-MM-DD")},
            "required": ["date"],
        },
    },
]

_ALLOWED_ARGS = {t["name"]: set(t["parameters"]["properties"]) for t in TOOL_SPECS}
_REQUIRED_ARGS = {t["name"]: set(t["parameters"]["required"]) for t in TOOL_SPECS}


@dataclass
class Pending:
    slot: Slot
    title: str
    customer: str
    turn_no: int


class ToolExecutor:
    """One per call session: holds the (single) pending proposal."""

    def __init__(self, calendar: Calendar) -> None:
        self._cal = calendar
        self._pending: dict[str, Pending] = {}

    def execute(
        self, call: ToolCall, *, turn_no: int, latest_utterance: str, readback_heard: bool = True
    ) -> str:
        try:
            args = self._validate(call)
            result = self._dispatch(call.name, args, turn_no, latest_utterance, readback_heard)
        except CalendarError as exc:
            result = {"status": "error", "message": str(exc)}
        except ValueError as exc:
            result = {"status": "error", "message": f"bad arguments: {exc}"}
        except Exception as exc:  # defensive: never leak internals to the model or caller
            # type name only: tracebacks could carry caller-supplied argument text
            log_kv(log, logging.ERROR, "tool_crashed", error=type(exc).__name__)
            result = {"status": "error", "message": "internal error"}
        log_kv(log, logging.INFO, "tool_call", name=call.name, status=result["status"])
        return json.dumps(result)

    @staticmethod
    def _validate(call: ToolCall) -> dict[str, Any]:
        if call.name not in _ALLOWED_ARGS:
            raise ValueError(f"unknown tool {call.name[:30]!r}")
        args = call.arguments
        extra = set(args) - _ALLOWED_ARGS[call.name]
        missing = _REQUIRED_ARGS[call.name] - set(args)
        if extra or missing:
            raise ValueError("unexpected or missing arguments")
        for k, v in args.items():
            if k == "duration_min":
                if isinstance(v, bool) or not isinstance(v, int):
                    raise ValueError("duration_min must be an integer")
            elif not isinstance(v, str) or len(v) > MAX_STR:
                raise ValueError(f"{k} must be a short string")
        return dict(args)

    def _dispatch(
        self, name: str, a: dict[str, Any], turn_no: int, latest: str, heard: bool
    ) -> dict[str, Any]:
        if name == "check_availability":
            slot = self._cal.make_slot(a["start_local"], a["duration_min"], a.get("timezone"))
            clash = self._cal.check(slot)
            return {"status": "ok", "available": not clash, "when": self._cal.describe(slot)}
        if name == "propose_booking":
            slot = self._cal.make_slot(a["start_local"], a["duration_min"], a.get("timezone"))
            if self._cal.check(slot):
                return {"status": "error", "message": "that time is already taken"}
            pid = secrets.token_hex(4)
            self._pending = {pid: Pending(slot, a["title"], a["customer_name"], turn_no)}
            summary = f"{a['title']} for {a['customer_name']} on {self._cal.describe(slot)}"
            return {"status": "awaiting_confirmation", "pending_id": pid, "summary": summary}
        if name == "confirm_booking":
            return self._confirm(a["pending_id"], turn_no, latest, heard)
        day = self._cal.list_day(a["date"])
        times = [x.start_utc.astimezone(self._cal.business_zone).strftime("%H:%M") for x in day]
        return {"status": "ok", "booked_start_times": times}

    def _confirm(self, pid: str, turn_no: int, latest: str, heard: bool) -> dict[str, Any]:
        p = self._pending.get(pid)
        if p is None:
            return {"status": "refused", "reason": "no such pending booking; propose first"}
        if turn_no <= p.turn_no:
            return {"status": "refused", "reason": "the caller has not yet answered the read-back"}
        if turn_no - p.turn_no > PENDING_TTL_TURNS:
            self._pending.clear()
            return {"status": "refused", "reason": "proposal expired; propose again"}
        if not heard:
            return {
                "status": "refused",
                "reason": "the caller interrupted the read-back; read the details again first",
            }
        if not is_affirmation(latest):
            return {"status": "refused", "reason": "the caller did not clearly say yes"}
        self._pending.clear()  # single use, consumed before the write
        appt = self._cal.book(p.slot, p.title, p.customer)
        return {"status": "booked", "appointment_id": appt.id, "when": self._cal.describe(p.slot)}
