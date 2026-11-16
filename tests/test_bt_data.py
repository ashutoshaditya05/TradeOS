from datetime import date, datetime, timedelta

import pandas as pd

from optagent.backtest.data import CONTRACT_COLUMNS, MarketData
from optagent.dhan.parse import CANDLE_COLUMNS, ROLLING_COLUMNS
from optagent.storage import ParquetStore
from tests.conftest import IST


def _minutes(day: date, n: int, start=(9, 15)) -> list[datetime]:
    t0 = datetime(day.year, day.month, day.day, *start, tzinfo=IST)
    return [t0 + timedelta(minutes=i) for i in range(n)]


def _candles(times, base=100.0) -> pd.DataFrame:
    n = len(times)
    return pd.DataFrame({"ts": times, "open": [base + i for i in range(n)], "high": [base + i + 2 for i in range(n)],
                         "low": [base + i - 1 for i in range(n)], "close": [base + i + 1 for i in range(n)],
                         "volume": [10] * n, "oi": [float("nan")] * n}, columns=CANDLE_COLUMNS)


def _write_index(st, u, day, n=375):
    st.write(_candles(_minutes(day, n), 25000.0), "index_1m", {"idx": u, "day": day.isoformat()}, "data")


def _write_option_1m(st, u, day, expiry, strikes=(25000.0,), n=375):
    frames = []
    for k in strikes:
        for opt in ("CE", "PE"):
            df = _candles(_minutes(day, n), 120.0)
            frames.append(df.assign(underlying=u, expiry=expiry, strike=k, option_type=opt, security_id=int(k) * 10))
    st.write(pd.concat(frames, ignore_index=True), "option_1m", {"idx": u, "day": day.isoformat()}, "data",
             overwrite=True)


def _write_rolling(st, u, chunk_start, rows: list[dict]):
    df = pd.DataFrame(rows, columns=ROLLING_COLUMNS)
    for (opt, off), part in df.groupby(["option_type", "offset"]):
        st.write(part.reset_index(drop=True), "rolling_1m", {"idx": u, "flag": "WEEK", "code": "1"},
                 f"{chunk_start:%Y%m%d}_{opt}_{off:+d}")


def _rrow(ts, off, strike, opt="CE", close=100.0):
    return {"ts": ts, "underlying": "NIFTY", "option_type": opt, "offset": off, "strike": strike, "spot": 25640.0,
            "open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 5, "oi": 1000, "iv": 14.0}


D = date(2026, 11, 17)


def test_contract_bars_from_option_1m_nearest_expiry(tmp_path):
    st = ParquetStore(tmp_path)
    _write_option_1m(st, "NIFTY", D, date(2026, 11, 24))
    df_far = st.read("option_1m")
    _write_option_1m(st, "NIFTY", D, D)
    near = st.read("option_1m")
    st.write(pd.concat([df_far.drop(columns=["idx", "day"]), near.drop(columns=["idx", "day"])]), "option_1m",
             {"idx": "NIFTY", "day": D.isoformat()}, "data", overwrite=True)
    out = MarketData(st).contract_bars("NIFTY", D)
    assert list(out.columns) == CONTRACT_COLUMNS
    assert len(out) == 2 * 375  # CE + PE of the nearest expiry only


def test_contract_bars_from_rolling_maps_offsets_to_strikes(tmp_path):
    st = ParquetStore(tmp_path)
    t = datetime(2026, 11, 17, 9, 15, tzinfo=IST)
    _write_rolling(st, "NIFTY", date(2026, 11, 16), [_rrow(t, 0, 25650.0), _rrow(t, 1, 25700.0)])
    out = MarketData(st).contract_bars("NIFTY", D)
    assert list(out.columns) == CONTRACT_COLUMNS
    assert sorted(out.strike) == [25650.0, 25700.0] and set(out.option_type) == {"CE"}


def test_contract_bars_dedupes_by_smallest_offset(tmp_path):
    st = ParquetStore(tmp_path)
    t = datetime(2026, 11, 17, 9, 15, tzinfo=IST)
    _write_rolling(st, "NIFTY", date(2026, 11, 16), [_rrow(t, 0, 25650.0, close=100.0), _rrow(t, 1, 25650.0, close=999.0)])
    out = MarketData(st).contract_bars("NIFTY", D)
    assert len(out) == 1 and out.close.iloc[0] == 100.0


def test_contract_bars_prefers_option_1m_over_rolling(tmp_path):
    st = ParquetStore(tmp_path)
    _write_option_1m(st, "NIFTY", D, D, strikes=(25000.0,))
    _write_rolling(st, "NIFTY", date(2026, 11, 16), [_rrow(datetime(2026, 11, 17, 9, 15, tzinfo=IST), 0, 25650.0)])
    out = MarketData(st).contract_bars("NIFTY", D)
    assert set(out.strike) == {25000.0}


def test_rolling_chunk_spanning_month_boundary(tmp_path):
    st = ParquetStore(tmp_path)
    t = datetime(2026, 10, 1, 9, 15, tzinfo=IST)
    _write_rolling(st, "NIFTY", date(2026, 9, 30), [_rrow(t, 0, 25000.0)])
    assert len(MarketData(st).contract_bars("NIFTY", date(2026, 10, 1))) == 1


def test_index_bars_sorted_and_ist(tmp_path):
    st = ParquetStore(tmp_path)
    _write_index(st, "NIFTY", D)
    out = MarketData(st).index_bars("NIFTY", D)
    assert list(out.columns) == CANDLE_COLUMNS and len(out) == 375
    assert out.ts.is_monotonic_increasing and str(out.ts.dt.tz) == "Asia/Kolkata"
    assert out.ts.iloc[0] == datetime(2026, 11, 17, 9, 15, tzinfo=IST)


def test_index_bars_5_minute_resample(tmp_path):
    st = ParquetStore(tmp_path)
    st.write(_candles(_minutes(D, 10), 100.0), "index_1m", {"idx": "NIFTY", "day": D.isoformat()}, "data")
    out = MarketData(st).index_bars("NIFTY", D, minutes=5)
    assert list(out.ts) == [datetime(2026, 11, 17, 9, 15, tzinfo=IST), datetime(2026, 11, 17, 9, 20, tzinfo=IST)]
    first = out.iloc[0]
    assert (first.open, first.high, first.low, first.close, first.volume) == (100.0, 106.0, 99.0, 105.0, 50)


def test_trading_days_requires_both_and_full_session(tmp_path):
    st = ParquetStore(tmp_path)
    a, b, c = date(2026, 11, 11), date(2026, 11, 12), date(2026, 11, 13)
    _write_index(st, "NIFTY", a)
    _write_index(st, "NIFTY", b)
    _write_option_1m(st, "NIFTY", b, date(2026, 11, 17))
    _write_index(st, "NIFTY", c, n=60)  # special 1-hour session (e.g. Muhurat)
    _write_option_1m(st, "NIFTY", c, date(2026, 11, 17), n=60)
    assert MarketData(st).trading_days("NIFTY", a, date(2026, 11, 14)) == [b]


def test_missing_data_gives_empty_frames(tmp_path):
    md = MarketData(ParquetStore(tmp_path))
    assert md.index_bars("NIFTY", D).empty and md.contract_bars("NIFTY", D).empty
    assert md.trading_days("NIFTY", D, date(2026, 11, 20)) == []
