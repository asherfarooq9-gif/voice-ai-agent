"""PII-aware logging helpers.

Transcripts and phone numbers are personal data. Policy: they never appear in
logs by default. Two layers:

1. Call sites log *metadata* (lengths, counts, ids) via ``describe_text``.
2. ``RedactingFilter`` is a safety net that scrubs phone numbers and e-mail
   addresses from any log message or args that slip through.

Both scrubbers use linear scans, not regexes with nested quantifiers, so a
hostile transcript cannot cause catastrophic backtracking.
"""

from __future__ import annotations

import logging
from typing import Any

_PHONE_CHARS = frozenset("0123456789 -().+")
_EMAIL_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._%+-")
_EMAIL_DOMAIN_CHARS = _EMAIL_CHARS - {"_", "%", "+"}
MAX_SCRUB_CHARS = 8_192


def _looks_like_iso_date(run: str) -> bool:
    return (
        len(run) == 10
        and run[4] == "-"
        and run[7] == "-"
        and run[:4].isdigit()
        and run[5:7].isdigit()
        and run[8:].isdigit()
    )


def redact_phones(text: str) -> str:
    """Replace any run of phone-like characters containing >= 7 digits.

    ISO dates (2026-03-10) are exempt so ordinary log fields stay readable.
    """
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] not in _PHONE_CHARS:
            out.append(text[i])
            i += 1
            continue
        j = i
        while j < n and text[j] in _PHONE_CHARS:
            j += 1
        run = text[i:j]
        core = run.strip(" ")
        digits = sum(c.isdigit() for c in core)
        if digits >= 7 and not _looks_like_iso_date(core):
            lead = run[: len(run) - len(run.lstrip(" "))]
            trail = run[len(run.rstrip(" ")) :]
            out.append(f"{lead}[phone]{trail}")
        else:
            out.append(run)
        i = j
    return "".join(out)


def redact_emails(text: str) -> str:
    """Replace local@domain tokens using a bounded outward scan from each '@'."""
    if "@" not in text:
        return text
    chars = list(text)
    spans: list[tuple[int, int]] = []
    for at, ch in enumerate(chars):
        if ch != "@":
            continue
        start = at
        while start > 0 and chars[start - 1] in _EMAIL_CHARS:
            start -= 1
        end = at + 1
        while end < len(chars) and chars[end] in _EMAIL_DOMAIN_CHARS:
            end += 1
        if start < at and end > at + 1:
            spans.append((start, end))
    for start, end in reversed(spans):
        chars[start:end] = list("[email]")
    return "".join(chars)


def scrub(text: str) -> str:
    if len(text) > MAX_SCRUB_CHARS:
        text = text[:MAX_SCRUB_CHARS] + "...[truncated]"
    return redact_emails(redact_phones(text))


class RedactingFilter(logging.Filter):
    """Scrub the fully formatted message so args cannot leak PII either."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = scrub(record.getMessage())
        record.args = None
        return True


def describe_text(text: str, *, allow_raw: bool = False) -> str:
    """Loggable stand-in for caller-derived text."""
    if allow_raw:
        return scrub(text)
    return f"<redacted chars={len(text)}>"


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(level.upper())
    if not any(isinstance(f, RedactingFilter) for h in root.handlers for f in h.filters):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        handler.addFilter(RedactingFilter())
        root.addHandler(handler)


def log_kv(logger: logging.Logger, level: int, event: str, **fields: Any) -> None:
    """Structured key=value line. Values are scrubbed; never pass raw transcripts."""
    parts = " ".join(f"{k}={scrub(str(v))}" for k, v in fields.items())
    logger.log(level, "%s %s", event, parts)
