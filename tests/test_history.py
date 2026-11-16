from datetime import date, datetime

import pytest

from optagent.dhan.errors import DhanDataError, DhanInputError
from optagent.dhan.parse import TimestampOffsetError
from datetime import timedelta

from optagent.history import (
    ROLLING_ANCHOR,
    TooManyEmptyResults,
    backfill_index,
    backfill_rolling,
    rolling_grid_start,
    strike_label,
)
from optagent.storage import ParquetStore
from tests.conftest import IST
from tests.fakes import FakeDhanClient, make_candles


@pytest.mark.parametrize("o,label", [(0, "ATM"), (3, "ATM+3"), (-2, "ATM-2")])
def test_strike_label(o, label):
    assert strike_label(o) == label


def test_rolling_chunks_on_fixed_grid(settings, tmp_path):
    client = FakeDhanClient()
    client.rolling_fn = _two_candles
    backfill_rolling(settings.indices["NIFTY"], date(2026, 1, 1), date(2026, 3, 1), 1, client, ParquetStore(tmp_path))
    calls = client.calls_of("rolling_option")
    starts = sorted({kw["start"] for kw in calls})
    assert all((s - ROLLING_ANCHOR).days % 2 == 0 for s in starts)
    assert date(2026, 1, 1) <= starts[0] < date(2026, 1, 3)
    assert max(kw["end"] for kw in calls) == date(2026, 2, 28)  # toDate is inclusive
    assert all(0 <= (kw["end"] - kw["start"]).days <= 1 for kw in calls)
    assert not any(kw["start"].weekday() == 5 and (kw["end"] - kw["start"]).days == 1 for kw in calls)  # Sat-Sun
    assert len(calls) == len(starts) * 6
    assert {kw["strike"] for kw in calls} == {"ATM-1", "ATM", "ATM+1"}
    assert {kw["option_type"] for kw in calls} == {"CE", "PE"}
    assert all(kw["exchange_segment"] == "NSE_FNO" and kw["expiry_flag"] == "WEEK" and kw["expiry_code"] == 1
               and kw["underlying_id"] == 13 for kw in calls)


def test_rolling_resume_next_day_makes_no_new_calls(settings, tmp_path):
    client = FakeDhanClient()
    client.rolling_fn = _two_candles
    store = ParquetStore(tmp_path)
    g = _weekday_grid_point(date(2026, 1, 15))
    backfill_rolling(settings.indices["NIFTY"], g + timedelta(days=1), date(2026, 6, 1), 1, client, store)
    client.calls.clear()
    backfill_rolling(settings.indices["NIFTY"], g + timedelta(days=2), date(2026, 6, 1), 1, client, store)
    assert client.calls_of("rolling_option") == []


def _weekday_grid_point(near: date) -> date:
    g = rolling_grid_start(near)
    while g.weekday() > 3:  # want a Mon-Thu grid point so both chunk days are weekdays
        g += timedelta(days=2)
    return g


def test_rolling_extending_end_replaces_partial_chunk(settings, tmp_path):
    client = FakeDhanClient()
    client.rolling_fn = _two_candles
    store = ParquetStore(tmp_path)
    g = _weekday_grid_point(date(2026, 3, 2))
    backfill_rolling(settings.indices["NIFTY"], g, g + timedelta(days=1), 0, client, store)  # 1 of 2 days
    backfill_rolling(settings.indices["NIFTY"], g, g + timedelta(days=2), 0, client, store)  # full chunk
    calls = [kw for kw in client.calls_of("rolling_option") if kw["start"] == g]
    assert {kw["end"] for kw in calls} == {g, g + timedelta(days=1)}
    folder = tmp_path / "rolling_1m" / "idx=NIFTY" / "flag=WEEK" / "code=1"
    names = sorted(p.name for p in folder.glob(f"{g:%Y%m%d}_*"))
    assert names == [f"{g:%Y%m%d}_CE_+0.parquet", f"{g:%Y%m%d}_PE_+0.parquet"]
    out = store.read("rolling_1m")
    assert not out.duplicated(["option_type", "offset", "ts"]).any()


def test_rolling_stops_after_consecutive_empty(settings, tmp_path):
    client = FakeDhanClient()  # every response empty
    store = ParquetStore(tmp_path)
    with pytest.raises(TooManyEmptyResults):
        backfill_rolling(settings.indices["NIFTY"], date(2026, 1, 1), date(2026, 3, 1), 10, client, store)
    assert len(client.calls_of("rolling_option")) == 3 * 42  # three fully empty chunks in a row
    assert store.read("rolling_1m").empty
    assert not any((tmp_path / "rolling_1m").rglob("*.parquet"))


def test_retry_empty_refetches_zero_row_files(settings, tmp_path):
    client = FakeDhanClient()
    store = ParquetStore(tmp_path)
    g = _weekday_grid_point(date(2026, 1, 15))
    backfill_rolling(settings.indices["NIFTY"], g, g + timedelta(days=2), 0, client, store)
    client.rolling_fn = _two_candles
    client.calls.clear()
    n = backfill_rolling(settings.indices["NIFTY"], g, g + timedelta(days=2), 0, client, store, retry_empty=True)
    assert len(client.calls_of("rolling_option")) == 2 and n == 4


def _two_candles(strike, option_type, start, end):
    times = [datetime(start.year, start.month, start.day, 9, 15, tzinfo=IST),
             datetime(start.year, start.month, start.day, 9, 16, tzinfo=IST)]
    side = make_candles(times)
    side.update({"iv": [14.0, 14.1], "oi": [10, 11], "strike": [25650.0, 25650.0], "spot": [25640.0, 25645.0]})
    key = "ce" if option_type == "CE" else "pe"
    return {"data": {"ce": None, "pe": None, key: side}}


def test_rolling_writes_rows(settings, tmp_path):
    client = FakeDhanClient()
    client.rolling_fn = _two_candles
    store = ParquetStore(tmp_path)
    g = _weekday_grid_point(date(2026, 1, 15))
    n = backfill_rolling(settings.indices["SENSEX"], g, g + timedelta(days=2), 0, client, store)
    out = store.read("rolling_1m")
    assert n == len(out) == 4
    assert set(out.idx) == {"SENSEX"} and set(out.flag) == {"WEEK"} and set(out.code) == {"1"}
    assert all(kw["exchange_segment"] == "BSE_FNO" for kw in client.calls_of("rolling_option"))


def test_rolling_resume_skips_existing(settings, tmp_path):
    client = FakeDhanClient()
    client.rolling_fn = _two_candles
    store = ParquetStore(tmp_path)
    backfill_rolling(settings.indices["NIFTY"], date(2026, 1, 1), date(2026, 3, 1), 1, client, store)
    client.calls.clear()
    assert backfill_rolling(settings.indices["NIFTY"], date(2026, 1, 1), date(2026, 3, 1), 1, client, store) == 0
    assert client.calls_of("rolling_option") == []


def test_rolling_empty_marks_done(settings, tmp_path):
    client = FakeDhanClient()  # default: ce and pe are null
    store = ParquetStore(tmp_path)
    g = _weekday_grid_point(date(2026, 1, 15))
    backfill_rolling(settings.indices["NIFTY"], g, g + timedelta(days=2), 1, client, store)
    assert store.exists("rolling_1m", {"idx": "NIFTY", "flag": "WEEK", "code": "1"}, f"{g:%Y%m%d}_PE_-1")
    client.calls.clear()
    backfill_rolling(settings.indices["NIFTY"], g, g + timedelta(days=2), 1, client, store)
    assert client.calls_of("rolling_option") == []


def test_rolling_data_error_marks_done(settings, tmp_path):
    client = FakeDhanClient()
    client.fail["rolling_option"] = lambda kw: DhanDataError("no data", "DH-907")
    store = ParquetStore(tmp_path)
    g = _weekday_grid_point(date(2021, 1, 15))
    assert backfill_rolling(settings.indices["SENSEX"], g, g + timedelta(days=2), 0, client, store) == 0
    assert store.exists("rolling_1m", {"idx": "SENSEX", "flag": "WEEK", "code": "1"}, f"{g:%Y%m%d}_CE_+0")
    client.calls.clear()
    client.fail.clear()
    backfill_rolling(settings.indices["SENSEX"], g, g + timedelta(days=2), 0, client, store)
    assert client.calls_of("rolling_option") == []


def _two_days(security_id, start, end, oi):
    times = [datetime(2026, 11, d, 9, m, tzinfo=IST) for d in (16, 17) for m in (15, 16, 17)]
    return make_candles(times)


def test_index_backfill_splits_by_day(tmp_path):
    client = FakeDhanClient()
    client.intraday_fn = _two_days
    store = ParquetStore(tmp_path)
    assert backfill_index("NIFTY", 13, date(2026, 11, 16), date(2026, 11, 18), client, store) == 6
    out = store.read("index_1m")
    assert set(out.day) == {"2026-11-16", "2026-11-17"} and set(out.idx) == {"NIFTY"}
    kw = client.calls_of("intraday")[0]
    assert kw["exchange_segment"] == "IDX_I" and kw["instrument"] == "INDEX" and kw["security_id"] == 13
    assert kw["start"] == datetime(2026, 11, 16, 9, 15, tzinfo=IST)
    assert kw["end"] == datetime(2026, 11, 17, 15, 30, tzinfo=IST)


def test_index_backfill_skips_complete_chunk(tmp_path):
    client = FakeDhanClient()
    client.intraday_fn = _two_days
    store = ParquetStore(tmp_path)
    backfill_index("NIFTY", 13, date(2026, 11, 16), date(2026, 11, 18), client, store)
    client.calls.clear()
    assert backfill_index("NIFTY", 13, date(2026, 11, 16), date(2026, 11, 18), client, store) == 0
    assert client.calls_of("intraday") == []


def test_index_backfill_chunks_90_days(tmp_path):
    client = FakeDhanClient()
    client.intraday_fn = lambda **kw: make_candles([])
    backfill_index("NIFTY", 13, date(2026, 1, 1), date(2026, 7, 1), client, ParquetStore(tmp_path))
    starts = [kw["start"].date() for kw in client.calls_of("intraday")]
    assert starts == [date(2026, 1, 1), date(2026, 4, 1), date(2026, 6, 30)]
    assert all((kw["end"] - kw["start"]).days < 90 for kw in client.calls_of("intraday"))


def test_index_backfill_rejects_utc_offset(tmp_path):
    client = FakeDhanClient()
    client.intraday_fn = lambda **kw: make_candles([datetime(2026, 11, 16, 3, 45, tzinfo=IST)])
    store = ParquetStore(tmp_path)
    with pytest.raises(TimestampOffsetError):
        backfill_index("NIFTY", 13, date(2026, 11, 16), date(2026, 11, 17), client, store)
    assert store.read("index_1m").empty


def test_rolling_input_error_stops_backfill(settings, tmp_path):
    client = FakeDhanClient()
    client.fail["rolling_option"] = lambda kw: DhanInputError("bad values", "DH-905")
    store = ParquetStore(tmp_path)
    with pytest.raises(DhanInputError):
        backfill_rolling(settings.indices["NIFTY"], date(2026, 1, 1), date(2026, 3, 1), 1, client, store)
    assert store.read("rolling_1m").empty
    assert not (tmp_path / "rolling_1m").exists() or not any((tmp_path / "rolling_1m").rglob("*.parquet"))


def test_one_empty_holiday_chunk_does_not_trip(settings, tmp_path):
    client = FakeDhanClient()
    g = _weekday_grid_point(date(2026, 3, 2))
    holiday = g + timedelta(days=2) if (g + timedelta(days=2)).weekday() <= 3 else g

    def maybe(strike, option_type, start, end):
        return {"data": {"ce": None, "pe": None}} if start == holiday else _two_candles(strike, option_type, start, end)

    client.rolling_fn = maybe
    store = ParquetStore(tmp_path)
    backfill_rolling(settings.indices["NIFTY"], g, g + timedelta(days=8), 10, client, store)
    assert store.exists("rolling_1m", {"idx": "NIFTY", "flag": "WEEK", "code": "1"}, f"{holiday:%Y%m%d}_CE_+0")


def test_index_backfill_drops_out_of_session_candles(tmp_path):
    client = FakeDhanClient()
    times = [datetime(2021, 11, 18, h, m, tzinfo=IST) for h, m in ((5, 40), (9, 15), (9, 16), (15, 29), (19, 25))]
    client.intraday_fn = lambda **kw: make_candles(times)
    store = ParquetStore(tmp_path)
    assert backfill_index("NIFTY", 13, date(2021, 11, 18), date(2021, 11, 19), client, store) == 3
    assert sorted(store.read("index_1m").ts.dt.strftime("%H:%M")) == ["09:15", "09:16", "15:29"]
