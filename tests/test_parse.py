from datetime import date, datetime, time

import pandas as pd
import pytest

from optagent.dhan.parse import (
    CANDLE_COLUMNS,
    OPTION_CHAIN_COLUMNS,
    ROLLING_COLUMNS,
    TimestampOffsetError,
    check_session_times,
    parse_candles,
    parse_option_chain,
    parse_rolling,
)
from tests.conftest import IST
from tests.fakes import make_candles, make_chain

TS = datetime(2026, 11, 17, 9, 15, tzinfo=IST)


def test_parse_option_chain_columns_and_atm_window():
    raw = make_chain(25640.0, range(25500, 25801, 50))
    df = parse_option_chain(raw, "NIFTY", date(2026, 11, 17), TS, strikes_each_side=1)
    assert list(df.columns) == OPTION_CHAIN_COLUMNS
    assert sorted(df.strike.unique()) == [25600.0, 25650.0, 25700.0] and len(df) == 6
    assert (df.spot == 25640.0).all() and (df.ts == TS).all()
    assert (df.underlying == "NIFTY").all() and (df.expiry == date(2026, 11, 17)).all()


def test_parse_option_chain_maps_fields():
    raw = make_chain(25640.0, [25650])
    side = raw["data"]["oc"]["25650.000000"]["ce"]
    df = parse_option_chain(raw, "NIFTY", date(2026, 11, 17), TS, strikes_each_side=5)
    ce = df[df.option_type == "CE"].iloc[0]
    assert ce.bid == side["top_bid_price"] and ce.ask == side["top_ask_price"]
    assert ce.bid_qty == side["top_bid_quantity"] and ce.ask_qty == side["top_ask_quantity"]
    assert ce.iv == side["implied_volatility"] and ce.delta == side["greeks"]["delta"]
    assert ce.ltp == side["last_price"] and ce.prev_oi == side["previous_oi"]
    assert ce.security_id == side["security_id"]


def test_parse_option_chain_missing_side():
    raw = make_chain(25640.0, [25600, 25650], sides="ce")
    df = parse_option_chain(raw, "NIFTY", date(2026, 11, 17), TS, strikes_each_side=5)
    assert set(df.option_type) == {"CE"} and len(df) == 2


def test_parse_option_chain_missing_greeks_are_nan():
    raw = make_chain(25640.0, [25650])
    del raw["data"]["oc"]["25650.000000"]["pe"]["greeks"]
    df = parse_option_chain(raw, "NIFTY", date(2026, 11, 17), TS, strikes_each_side=5)
    assert pd.isna(df[df.option_type == "PE"].iloc[0].delta)


def test_parse_candles_converts_epoch_to_ist():
    t = datetime(2026, 11, 16, 9, 15, tzinfo=IST)
    df = parse_candles(make_candles([t]))
    assert df.ts.iloc[0] == t and list(df.columns) == CANDLE_COLUMNS
    assert pd.isna(df.oi.iloc[0])


def test_parse_candles_reads_open_interest():
    t = datetime(2026, 11, 16, 9, 15, tzinfo=IST)
    df = parse_candles(make_candles([t], with_oi=True))
    assert df.oi.iloc[0] == 50000


def test_parse_candles_empty():
    df = parse_candles(make_candles([]))
    assert len(df) == 0 and list(df.columns) == CANDLE_COLUMNS


def _rolling_side(times):
    return {
        "iv": [14.1, 14.2], "oi": [1000, 1100], "strike": [25650.0, 25700.0], "spot": [25640.0, 25690.0],
        "open": [100.0, 101.0], "high": [102.0, 103.0], "low": [99.0, 100.0], "close": [101.0, 102.0],
        "volume": [500, 600], "timestamp": [int(t.timestamp()) for t in times],
    }


def test_parse_rolling_values():
    times = [TS, datetime(2026, 11, 17, 9, 16, tzinfo=IST)]
    raw = {"data": {"ce": _rolling_side(times), "pe": None}}
    df = parse_rolling(raw, "NIFTY", 1, "CE")
    assert list(df.columns) == ROLLING_COLUMNS and len(df) == 2
    assert (df.offset == 1).all() and (df.option_type == "CE").all() and (df.underlying == "NIFTY").all()
    assert list(df.strike) == [25650.0, 25700.0] and list(df.iv) == [14.1, 14.2]
    assert df.ts.iloc[1] == datetime(2026, 11, 17, 9, 16, tzinfo=IST)


def test_parse_rolling_null_side_empty():
    raw = {"data": {"ce": _rolling_side([TS, TS]), "pe": None}}
    df = parse_rolling(raw, "NIFTY", 0, "PE")
    assert len(df) == 0 and list(df.columns) == ROLLING_COLUMNS


def test_check_session_times_flags_utc_offset():
    bad = pd.DataFrame({"ts": [datetime(2026, 11, 16, 3, 45, tzinfo=IST)]})
    with pytest.raises(TimestampOffsetError):
        check_session_times(bad)
    check_session_times(pd.DataFrame({"ts": [datetime(2026, 11, 16, 9, 15, tzinfo=IST)]}))
    check_session_times(pd.DataFrame({"ts": pd.Series([], dtype="datetime64[ns, Asia/Kolkata]")}))


def test_parse_option_chain_fixed_dtypes():
    raw = make_chain(25640.0, [25600, 25650])
    raw["data"]["oc"]["25650.000000"]["ce"]["top_bid_quantity"] = None
    df = parse_option_chain(raw, "NIFTY", date(2026, 11, 17), TS, strikes_each_side=5)
    clean = parse_option_chain(make_chain(25640.0, [25600, 25650]), "NIFTY", date(2026, 11, 17), TS, 5)
    for frame in (df, clean):
        for col in ("ltp", "bid", "bid_qty", "ask", "ask_qty", "oi", "prev_oi", "volume", "iv", "delta"):
            assert frame[col].dtype == "float64", col
        assert str(frame.security_id.dtype) == "Int64"


def _times(*hm):
    return pd.DataFrame({"ts": [datetime(2021, 11, 18, h, m, tzinfo=IST) for h, m in hm], "close": range(len(hm))})


def test_check_session_times_tolerates_a_few_junk_rows():
    # Old Dhan index data (2021) carries stray candles at 05:40 and 19:25 next to a normal session.
    check_session_times(_times(*[(9, 15 + i) for i in range(10)], (5, 40), (19, 25)))


def test_check_session_times_flags_mostly_shifted_data():
    with pytest.raises(TimestampOffsetError):
        check_session_times(_times(*[(3, 45 + i) for i in range(10)], (9, 30)))


def test_clip_to_session_drops_out_of_hours_rows():
    from optagent.dhan.parse import clip_to_session
    out = clip_to_session(_times((5, 40), (9, 15), (15, 30), (15, 31), (19, 25)), time(9, 15), time(15, 30))
    assert [t.strftime("%H:%M") for t in out.ts] == ["09:15", "15:30"]
