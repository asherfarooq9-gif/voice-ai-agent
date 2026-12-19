from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from voice_agent.calendar_db import Calendar, CalendarError, Slot, clean_text, load_zone

NOW = datetime(2026, 1, 5, 12, 0, tzinfo=UTC)
NY = "America/New_York"


def make(open_hour: int = 9, close_hour: int = 17, weekdays_only: bool = True) -> Calendar:
    return Calendar(":memory:", NY, open_hour, close_hour, lambda: NOW, weekdays_only)


def test_book_and_list() -> None:
    cal = make()
    slot = cal.make_slot("2026-03-10T10:00", 30, None)
    appt = cal.book(slot, "Cleaning", "Sam")
    assert appt.id == 1
    assert [a.id for a in cal.list_day("2026-03-10")] == [1]
    assert cal.describe(slot) == "Tuesday March 10 at 10:00 AM EDT"


def test_conflict_overlap_and_back_to_back() -> None:
    cal = make()
    cal.book(cal.make_slot("2026-03-10T10:00", 60, None), "A", "x")
    for start, dur in [
        ("2026-03-10T10:30", 30),
        ("2026-03-10T09:30", 60),
        ("2026-03-10T10:00", 15),
    ]:
        with pytest.raises(CalendarError, match="conflicts"):
            cal.book(cal.make_slot(start, dur, None), "B", "y")
    # half-open intervals: adjacent bookings are fine
    cal.book(cal.make_slot("2026-03-10T11:00", 30, None), "C", "z")
    cal.book(cal.make_slot("2026-03-10T09:30", 30, None), "D", "z")
    assert len(cal.list_day("2026-03-10")) == 3


def test_conflict_detected_across_timezones() -> None:
    cal = make()
    cal.book(cal.make_slot("2026-03-10T10:00", 60, NY), "A", "x")
    # 14:00 UTC == 10:00 EDT (DST began Mar 8)
    london = cal.make_slot("2026-03-10T14:00", 30, "UTC")
    assert cal.check(london)


def test_spring_forward_gap_rejected() -> None:
    cal = make(0, 24, False)
    with pytest.raises(CalendarError, match="does not exist"):
        cal.make_slot("2026-03-08T02:30", 30, NY)


def test_fall_back_overlap_rejected() -> None:
    cal = make(0, 24, False)
    with pytest.raises(CalendarError, match="twice"):
        cal.make_slot("2026-11-01T01:30", 30, NY)


def test_utc_offsets_either_side_of_dst() -> None:
    cal = make()
    before = cal.make_slot("2026-03-06T09:00", 30, NY)  # Friday, EST (-5)
    after = cal.make_slot("2026-03-09T09:00", 30, NY)  # Monday, EDT (-4)
    assert before.start_utc.hour == 14
    assert after.start_utc.hour == 13


def test_duration_is_absolute_across_dst() -> None:
    cal = make(0, 24, False)
    slot = cal.make_slot("2026-03-08T01:30", 60, NY)  # ends in the gap, 03:30 EDT wall clock
    assert slot.end_utc - slot.start_utc == timedelta(minutes=60)
    local_end = slot.end_utc.astimezone(ZoneInfo(NY))
    assert (local_end.hour, local_end.minute) == (3, 30)


def test_list_day_spans_23_and_25_hour_days() -> None:
    cal = make(0, 24, False)
    cal.book(cal.make_slot("2026-03-08T23:30", 30, NY), "late", "x")
    cal.book(cal.make_slot("2026-03-09T00:00", 30, NY), "early", "x")
    assert [a.title for a in cal.list_day("2026-03-08")] == ["late"]
    assert [a.title for a in cal.list_day("2026-03-09")] == ["early"]
    cal.book(cal.make_slot("2026-11-01T23:30", 30, NY), "fall", "x")
    assert len(cal.list_day("2026-11-01")) == 1


def test_close_hour_uses_wall_clock_on_dst_day() -> None:
    cal = make()
    cal.book(cal.make_slot("2026-03-09T16:30", 30, NY), "ok", "x")  # ends 17:00 sharp
    with pytest.raises(CalendarError, match="between"):
        cal.make_slot("2026-03-09T16:45", 30, NY)


@pytest.mark.parametrize(
    ("start", "dur", "msg"),
    [
        ("2026-03-14T10:00", 30, "weekdays"),  # Saturday
        ("2026-03-10T08:45", 30, "between"),
        ("2026-03-10T16:45", 30, "between"),
        ("2025-12-01T10:00", 30, "past"),
        ("2028-03-10T10:00", 30, "far"),
        ("2026-03-10T10:00", 7, "duration"),
        ("2026-03-10T10:00", 500, "duration"),
        ("2026-03-10T10:00", 31, "duration"),
        ("tomorrow", 30, "invalid"),
        ("2026-03-10T10:00+05:00", 30, "offset"),
        ("x" * 100, 30, "invalid"),
    ],
)
def test_validation_errors(start: str, dur: int, msg: str) -> None:
    with pytest.raises(CalendarError, match=msg):
        make().make_slot(start, dur, None)


@pytest.mark.parametrize("tz", ["Mars/Base", "", "../etc/passwd", "A" * 80, "UTC; DROP TABLE"])
def test_bad_timezones(tz: str) -> None:
    with pytest.raises(CalendarError):
        load_zone(tz)


def test_sql_injection_text_is_stored_inertly() -> None:
    cal = make()
    evil = "x'); DROP TABLE appointments;--"
    cal.book(cal.make_slot("2026-03-10T10:00", 30, None), evil, evil)
    assert cal.list_day("2026-03-10")[0].title == evil[:60]
    assert len(cal.list_day("2026-03-10")) == 1  # table still exists


def test_list_day_rejects_bad_date() -> None:
    with pytest.raises(CalendarError):
        make().list_day("2026-13-45")


def test_clean_text() -> None:
    assert clean_text("a\x00b\n", "t") == "ab"
    with pytest.raises(CalendarError):
        clean_text(" \x00 ", "t")


def test_failed_book_rolls_back_transaction() -> None:
    cal = make()
    slot = cal.make_slot("2026-03-10T10:00", 30, None)
    cal.book(slot, "a", "b")
    with pytest.raises(CalendarError):
        cal.book(Slot(slot.start_utc, slot.end_utc, slot.tz), "c", "d")
    cal.book(cal.make_slot("2026-03-10T11:00", 30, None), "ok", "e")  # DB not left in txn
