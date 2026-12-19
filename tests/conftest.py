from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from voice_agent.calendar_db import Calendar


@pytest.fixture(autouse=True)
def _close_calendars(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Close every SQLite connection a test opened (avoids ResourceWarnings)."""
    created: list[Calendar] = []
    original = Calendar.__init__

    def tracking_init(self: Calendar, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        created.append(self)

    monkeypatch.setattr(Calendar, "__init__", tracking_init)
    yield
    for cal in created:
        cal.close()
