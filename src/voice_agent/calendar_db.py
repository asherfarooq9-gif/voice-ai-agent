"""SQLite appointment calendar: timezone/DST-correct, conflict-checked.

Design notes (see docs/DECISIONS.md):

* Instants are stored as UTC epoch seconds. Local wall-clock times only exist at
  the edges (parsing input, formatting output), so DST never corrupts storage.
* A local time that does not exist (spring-forward gap) or occurs twice
  (fall-back overlap) is REJECTED with an explanatory error instead of being
  silently guessed. A voice agent should ask again, not double-book an hour.
* Every statement is parameterised; user text never reaches SQL as code.
* Check-and-insert happens inside one ``BEGIN IMMEDIATE`` transaction so two
  concurrent bookings cannot both pass the conflict check.
* Appointments are half-open intervals [start, end): back-to-back is allowed.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

MIN_DURATION_MIN = 15
MAX_DURATION_MIN = 120
MAX_DAYS_AHEAD = 365
MAX_TEXT = 60

SCHEMA = """
CREATE TABLE IF NOT EXISTS appointments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    start_utc INTEGER NOT NULL,
    end_utc INTEGER NOT NULL,
    title TEXT NOT NULL,
    customer_label TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    CHECK (end_utc > start_utc)
);
CREATE INDEX IF NOT EXISTS idx_appt_start ON appointments (start_utc, end_utc);
"""


class CalendarError(Exception):
    """User-facing, safe-to-speak validation error."""


@dataclass(frozen=True)
class Slot:
    start_utc: datetime
    end_utc: datetime
    tz: str


@dataclass(frozen=True)
class Appointment:
    id: int
    start_utc: datetime
    end_utc: datetime
    title: str
    customer_label: str


def load_zone(name: str) -> ZoneInfo:
    if not name or len(name) > 40 or not name.replace("/", "").replace("_", "").isalnum():
        raise CalendarError("unknown timezone")
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        raise CalendarError("unknown timezone") from None


def clean_text(value: str, field: str) -> str:
    """Strip control characters and cap length of untrusted free text."""
    cleaned = "".join(c for c in value if c.isprintable()).strip()[:MAX_TEXT]
    if not cleaned:
        raise CalendarError(f"{field} must not be empty")
    return cleaned


def resolve_local(local_iso: str, zone: ZoneInfo) -> datetime:
    """Naive 'YYYY-MM-DDTHH:MM' in ``zone`` -> aware UTC datetime, DST-checked."""
    if len(local_iso) > 25:
        raise CalendarError("invalid date-time")
    try:
        naive = datetime.fromisoformat(local_iso)
    except ValueError:
        raise CalendarError("invalid date-time, expected YYYY-MM-DDTHH:MM") from None
    if naive.tzinfo is not None:
        raise CalendarError("give local time without a UTC offset")
    first = naive.replace(tzinfo=zone, fold=0)
    second = naive.replace(tzinfo=zone, fold=1)
    exists = first.astimezone(UTC).astimezone(zone).replace(tzinfo=None) == naive
    if not exists:
        raise CalendarError("that local time does not exist (clocks jump forward); pick another")
    if first.utcoffset() != second.utcoffset():
        raise CalendarError("that local time happens twice (clocks fall back); pick another")
    return first.astimezone(UTC)


class Calendar:
    def __init__(
        self,
        path: str,
        business_tz: str,
        open_hour: int = 9,
        close_hour: int = 17,
        now: Callable[[], datetime] | None = None,
        weekdays_only: bool = True,
    ) -> None:
        self.business_zone = load_zone(business_tz)
        self.business_tz = business_tz
        self.open_hour = open_hour
        self.close_hour = close_hour
        self.weekdays_only = weekdays_only
        self._now = now or (lambda: datetime.now(UTC))
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        self._db.close()

    # ----------------------------------------------------------- validation
    def make_slot(self, start_local: str, duration_min: int, tz: str | None) -> Slot:
        if not MIN_DURATION_MIN <= duration_min <= MAX_DURATION_MIN or duration_min % 5:
            raise CalendarError(
                f"duration must be {MIN_DURATION_MIN}-{MAX_DURATION_MIN} minutes in 5 minute steps"
            )
        tz_name = tz or self.business_tz
        start = resolve_local(start_local, load_zone(tz_name))
        end = start + timedelta(minutes=duration_min)  # absolute time: DST-safe
        now = self._now()
        if start <= now:
            raise CalendarError("that time is in the past")
        if start > now + timedelta(days=MAX_DAYS_AHEAD):
            raise CalendarError("that is too far in the future")
        self._check_business_hours(start, end)
        return Slot(start, end, tz_name)

    def _check_business_hours(self, start: datetime, end: datetime) -> None:
        s = start.astimezone(self.business_zone)
        e = end.astimezone(self.business_zone)
        if self.weekdays_only and s.weekday() >= 5:
            raise CalendarError("we only book on weekdays")
        close = s.replace(hour=0, minute=0, second=0, microsecond=0)
        # build the close instant from wall-clock midnight so DST days stay correct
        close_at = (close.replace(tzinfo=None) + timedelta(hours=self.close_hour)).replace(
            tzinfo=self.business_zone
        )
        open_at = (close.replace(tzinfo=None) + timedelta(hours=self.open_hour)).replace(
            tzinfo=self.business_zone
        )
        if s < open_at or e > close_at:
            raise CalendarError(
                f"we book between {self.open_hour}:00 and {self.close_hour}:00 {self.business_tz}"
            )

    # -------------------------------------------------------------- queries
    def conflicts(self, slot: Slot) -> list[Appointment]:
        rows = self._db.execute(
            "SELECT id, start_utc, end_utc, title, customer_label FROM appointments "
            "WHERE start_utc < ? AND end_utc > ? ORDER BY start_utc",
            (int(slot.end_utc.timestamp()), int(slot.start_utc.timestamp())),
        ).fetchall()
        return [_row(r) for r in rows]

    def check(self, slot: Slot) -> list[Appointment]:
        with self._lock:
            return self.conflicts(slot)

    def book(self, slot: Slot, title: str, customer_label: str) -> Appointment:
        title = clean_text(title, "title")
        customer_label = clean_text(customer_label, "customer name")
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                if self.conflicts(slot):
                    raise CalendarError("that time conflicts with an existing appointment")
                cur = self._db.execute(
                    "INSERT INTO appointments (start_utc, end_utc, title, customer_label, "
                    "created_at) VALUES (?, ?, ?, ?, ?)",
                    (
                        int(slot.start_utc.timestamp()),
                        int(slot.end_utc.timestamp()),
                        title,
                        customer_label,
                        int(self._now().timestamp()),
                    ),
                )
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
        return Appointment(
            int(cur.lastrowid or 0), slot.start_utc, slot.end_utc, title, customer_label
        )

    def list_day(self, day_iso: str, tz: str | None = None) -> list[Appointment]:
        """Appointments in the local calendar day (23, 24 or 25 hours long)."""
        zone = load_zone(tz or self.business_tz)
        try:
            day = datetime.fromisoformat(day_iso).date()
        except ValueError:
            raise CalendarError("invalid date, expected YYYY-MM-DD") from None
        start = datetime(day.year, day.month, day.day, tzinfo=zone).astimezone(UTC)
        nxt = day + timedelta(days=1)
        end = datetime(nxt.year, nxt.month, nxt.day, tzinfo=zone).astimezone(UTC)
        with self._lock:
            rows = self._db.execute(
                "SELECT id, start_utc, end_utc, title, customer_label FROM appointments "
                "WHERE start_utc >= ? AND start_utc < ? ORDER BY start_utc",
                (int(start.timestamp()), int(end.timestamp())),
            ).fetchall()
        return [_row(r) for r in rows]

    def describe(self, slot: Slot) -> str:
        """Speakable local time, e.g. 'Tuesday March 10 at 10:00 AM EDT'."""
        local = slot.start_utc.astimezone(load_zone(slot.tz))
        return local.strftime("%A %B %d at %I:%M %p %Z").replace(" 0", " ")


def _row(r: tuple[int, int, int, str, str]) -> Appointment:
    return Appointment(
        r[0],
        datetime.fromtimestamp(r[1], UTC),
        datetime.fromtimestamp(r[2], UTC),
        r[3],
        r[4],
    )
