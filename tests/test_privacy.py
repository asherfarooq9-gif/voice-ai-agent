from __future__ import annotations

import logging
import time

import pytest

from voice_agent.privacy import (
    RedactingFilter,
    describe_text,
    log_kv,
    redact_emails,
    redact_phones,
    scrub,
)


@pytest.mark.parametrize(
    "text",
    ["call me on +1 (415) 867-5310 now", "my number is 4158675310.", "07911 123456 please"],
)
def test_phone_numbers_redacted(text: str) -> None:
    out = redact_phones(text)
    assert "[phone]" in out
    assert not any(c.isdigit() for c in out)


def test_short_numbers_and_dates_survive() -> None:
    assert redact_phones("room 42 at 10:30") == "room 42 at 10:30"
    assert redact_phones("start 2026-03-10 ok") == "start 2026-03-10 ok"


def test_emails_redacted() -> None:
    assert redact_emails("mail bob.smith+x@example.co.uk please") == "mail [email] please"
    assert redact_emails("a @ b and @@") == "a @ b and @@"


def test_scrub_is_linear_on_hostile_input() -> None:
    hostile = "1 " * 50_000 + "x" + "@" * 20_000
    t0 = time.perf_counter()
    scrub(hostile)
    assert time.perf_counter() - t0 < 2.0


def test_describe_text_hides_content() -> None:
    assert "secret" not in describe_text("secret words")
    assert "4158675310" not in describe_text("call 4158675310", allow_raw=True)


def test_filter_scrubs_args(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("pii-test")
    logger.addFilter(RedactingFilter())
    with caplog.at_level(logging.INFO, logger="pii-test"):
        logger.info("caller said %s", "reach me at 4158675310 or a@b.com")
        log_kv(logger, logging.INFO, "evt", number="415 867 5310")
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "4158675310" not in text and "a@b.com" not in text and "867" not in text
