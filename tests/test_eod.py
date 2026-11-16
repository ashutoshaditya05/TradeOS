from dataclasses import replace
from datetime import date, datetime

from optagent.dhan.parse import parse_option_chain
from optagent.eod import run_eod
from optagent.storage import ParquetStore
from tests.conftest import IST
from tests.fakes import FakeDhanClient, make_chain

DAY = date(2026, 11, 17)


def _setup(settings, tmp_path, each_side=1):
    s = replace(settings, indices={"NIFTY": settings.indices["NIFTY"]}, data_dir=tmp_path,
                eod_strikes_each_side=each_side)
    return s, FakeDhanClient(), ParquetStore(tmp_path)


def _snap(store, spot: float, hh: int, mm: int):
    raw = make_chain(spot, range(25000, 26501, 50))
    ts = datetime(2026, 11, 17, hh, mm, tzinfo=IST)
    df = parse_option_chain(raw, "NIFTY", DAY, ts, strikes_each_side=20)
    store.write(df, "snapshots", {"idx": "NIFTY", "day": "2026-11-17"}, f"{hh:02d}{mm:02d}_20261117")


def _option_calls(client):
    return [kw for kw in client.calls_of("intraday") if kw["instrument"] == "OPTIDX"]


def test_eod_fetches_index_and_vix_candles(settings, tmp_path):
    s, client, store = _setup(settings, tmp_path)
    result = run_eod(DAY, s, client, store)
    out = store.read("index_1m")
    assert set(out.idx) == {"NIFTY", "INDIAVIX"} and result["index_1m"] == 750
    assert (out.groupby("idx").size() == 375).all()
    idx_calls = [kw for kw in client.calls_of("intraday") if kw["instrument"] == "INDEX"]
    assert {kw["security_id"] for kw in idx_calls} == {13, 21}
    assert all(kw["exchange_segment"] == "IDX_I" for kw in idx_calls)
    assert idx_calls[0]["start"] == datetime(2026, 11, 17, 9, 15, tzinfo=IST)
    assert idx_calls[0]["end"] == datetime(2026, 11, 17, 15, 45, tzinfo=IST)


def test_eod_option_candles_use_union_of_atm_windows(settings, tmp_path):
    s, client, store = _setup(settings, tmp_path, each_side=1)
    _snap(store, 25600.0, 9, 15)
    _snap(store, 25900.0, 15, 30)
    result = run_eod(DAY, s, client, store)
    calls = _option_calls(client)
    assert len(calls) == 12
    assert {kw["security_id"] // 10 for kw in calls} == {25550, 25600, 25650, 25850, 25900, 25950}
    assert all(kw["exchange_segment"] == "NSE_FNO" and kw["oi"] is True for kw in calls)
    out = store.read("option_1m")
    assert result["option_1m"] == len(out) == 12 * 375
    assert {"underlying", "expiry", "strike", "option_type", "security_id", "oi"} <= set(out.columns)
    assert set(out.option_type) == {"CE", "PE"} and set(out.expiry) == {DAY}


def test_eod_without_snapshots_skips_options(settings, tmp_path):
    s, client, store = _setup(settings, tmp_path)
    result = run_eod(DAY, s, client, store)
    assert result["option_1m"] == 0 and _option_calls(client) == []
    assert result["index_1m"] == 750


def test_eod_rerun_overwrites(settings, tmp_path):
    s, client, store = _setup(settings, tmp_path)
    _snap(store, 25600.0, 9, 15)
    first = run_eod(DAY, s, client, store)
    second = run_eod(DAY, s, client, store)
    assert first == second
    assert len(store.read("option_1m")) == first["option_1m"]
