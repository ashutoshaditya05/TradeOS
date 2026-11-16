from dataclasses import replace
from datetime import date, datetime

import pytest

from optagent.market_calendar import is_trading_day, next_snapshot_time, snapshot_minutes
from tests.conftest import IST


def test_weekend_and_holiday_not_trading(settings):
    s = replace(settings, holidays=frozenset({date(2026, 12, 25)}))
    assert not is_trading_day(date(2026, 11, 21), s)  # Saturday
    assert not is_trading_day(date(2026, 12, 25), s)
    assert is_trading_day(date(2026, 11, 17), s)


def test_snapshot_minutes_span_session(settings):
    m = snapshot_minutes(date(2026, 11, 17), settings)
    assert len(m) == 391  # F&O trades until 15:45 (NSE, from 7 Dec 2026)
    assert m[0] == datetime(2026, 11, 17, 9, 15, tzinfo=IST)
    assert m[-1] == datetime(2026, 11, 17, 15, 45, tzinfo=IST)


@pytest.mark.parametrize(
    "now,expected",
    [((9, 0, 0), (9, 15, 5)), ((11, 30, 3), (11, 30, 5)), ((11, 30, 20), (11, 31, 5)), ((15, 31, 0), (15, 31, 5)), ((15, 46, 0), None)],
)
def test_next_snapshot_time(settings, now, expected):
    got = next_snapshot_time(datetime(2026, 11, 17, *now, tzinfo=IST), settings)
    if expected is None:
        assert got is None
    else:
        assert got == datetime(2026, 11, 17, *expected, tzinfo=IST)


def test_next_snapshot_time_none_on_weekend(settings):
    assert next_snapshot_time(datetime(2026, 11, 21, 10, 0, tzinfo=IST), settings) is None


def test_holidays_known_for(settings):
    from optagent.market_calendar import holidays_known_for
    assert holidays_known_for(2026, settings)
    assert not holidays_known_for(2027, settings)
