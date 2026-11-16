"""Trading days and the minute-by-minute snapshot schedule."""

from __future__ import annotations

from datetime import date, datetime, timedelta

from optagent.config import Settings


def is_trading_day(day: date, s: Settings) -> bool:
    return day.weekday() < 5 and day not in s.holidays


def holidays_known_for(year: int, s: Settings) -> bool:
    """True when config/holidays.toml lists at least one holiday in that year."""
    return any(h.year == year for h in s.holidays)


def snapshot_minutes(day: date, s: Settings) -> list[datetime]:
    """Every minute from market open to market close, inclusive, as tz-aware times."""
    start = datetime.combine(day, s.market_open, tzinfo=s.timezone)
    end = datetime.combine(day, s.market_close, tzinfo=s.timezone)
    minutes: list[datetime] = []
    t = start
    while t <= end:
        minutes.append(t)
        t += timedelta(minutes=1)
    return minutes


def next_snapshot_time(now: datetime, s: Settings) -> datetime | None:
    """First scheduled snapshot (minute + offset) at or after `now` on now's date."""
    local = now.astimezone(s.timezone)
    if not is_trading_day(local.date(), s):
        return None
    offset = timedelta(seconds=s.snapshot_offset_seconds)
    for minute in snapshot_minutes(local.date(), s):
        if minute + offset >= local:
            return minute + offset
    return None
