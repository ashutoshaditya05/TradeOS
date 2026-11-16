import json
from dataclasses import replace
from datetime import date

import httpx
import pytest

from optagent.instruments import MASTER_URL, current_lot_size, load_lot_sizes, parse_lot_sizes

HEADER = ("SEM_EXM_EXCH_ID,SEM_SEGMENT,SEM_SMST_SECURITY_ID,SEM_INSTRUMENT_NAME,SEM_EXPIRY_CODE,SEM_TRADING_SYMBOL,"
          "SEM_LOT_UNITS,SEM_CUSTOM_SYMBOL,SEM_EXPIRY_DATE,SEM_STRIKE_PRICE,SEM_OPTION_TYPE,SEM_TICK_SIZE,"
          "SEM_EXPIRY_FLAG,SEM_EXCH_INSTRUMENT_TYPE,SEM_SERIES,SM_SYMBOL_NAME")
ROWS = [
    "NSE,D,45394,OPTIDX,0,NIFTY-Nov2026-25200-CE,65.0,NIFTY 17 NOV 25200 CALL,2026-11-17 14:30:00,25200.00000,CE,0.0500,W,OPTIDX,,NIFTY",
    "NSE,D,51001,OPTIDX,0,BANKNIFTY-Nov2026-61000-PE,30.0,BANKNIFTY 23 NOV 61000 PUT,2026-11-23 14:30:00,61000.00000,PE,0.0500,M,OPTIDX,,BANKNIFTY",
    "BSE,D,1100800,OPTIDX,0,SENSEX-Nov2026-82000-CE,20.0,SENSEX 19 NOV 82000 CALL,2026-11-19 15:30:00,82000.00000,CE,0.0500,W,OPTIDX,,SENSEX",
    "BSE,D,1100900,OPTIDX,0,SENSEX-Jan2027-82000-CE,25.0,SENSEX 28 JAN 82000 CALL,2027-01-28 15:30:00,82000.00000,CE,0.0500,M,OPTIDX,,SENSEX",
    "NSE,D,60000,FUTIDX,0,NIFTY-Nov2026-FUT,65.0,NIFTY NOV FUT,2026-11-23 14:30:00,-0.01000,XX,0.1000,M,FUTIDX,,NIFTY",
    "NSE,D,61000,OPTIDX,0,NIFTYNXT50-Nov2026-70000-CE,25.0,NIFTYNXT50 CALL,2026-11-23 14:30:00,70000.00000,CE,0.0500,M,OPTIDX,,NIFTYNXT50",
]
CSV = "\n".join([HEADER, *ROWS]) + "\n"
ALL = {"NIFTY", "BANKNIFTY", "SENSEX"}


def test_parse_lot_sizes_reads_optidx_only():
    t = parse_lot_sizes(CSV, ALL)
    assert t[("NIFTY", date(2026, 11, 17))] == 65 and t[("SENSEX", date(2027, 1, 28))] == 25
    assert t[("BANKNIFTY", date(2026, 11, 23))] == 30
    assert all(k[0] in ALL for k in t)
    assert len(t) == 4  # FUTIDX and NIFTYNXT50 ignored


def test_current_lot_size_uses_nearest_expiry():
    t = parse_lot_sizes(CSV, {"SENSEX"})
    assert current_lot_size(t, "SENSEX", date(2026, 11, 16)) == 20
    assert current_lot_size(t, "SENSEX", date(2027, 1, 1)) == 25
    with pytest.raises(KeyError):
        current_lot_size(t, "SENSEX", date(2027, 2, 1))


def _client(calls: list):
    def handler(request):
        calls.append(request)
        assert str(request.url) == MASTER_URL
        return httpx.Response(200, text=CSV)
    return httpx.Client(transport=httpx.MockTransport(handler))


def _write_cache(settings, fetched: date):
    path = settings.data_dir / "_ref" / "lot_sizes.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"fetched": fetched.isoformat(), "lots": {"NIFTY": 75, "BANKNIFTY": 35, "SENSEX": 20}}))
    return path


def test_load_lot_sizes_uses_fresh_cache(tmp_path, settings):
    s = replace(settings, data_dir=tmp_path)
    _write_cache(s, date(2026, 11, 14))
    calls: list = []
    assert load_lot_sizes(s, _client(calls), today=date(2026, 11, 16))["NIFTY"] == 75
    assert calls == []


def test_load_lot_sizes_refreshes_stale_cache(tmp_path, settings):
    s = replace(settings, data_dir=tmp_path)
    path = _write_cache(s, date(2026, 11, 8))
    calls: list = []
    lots = load_lot_sizes(s, _client(calls), today=date(2026, 11, 16))
    assert lots == {"NIFTY": 65, "BANKNIFTY": 30, "SENSEX": 20} and len(calls) == 1
    assert json.loads(path.read_text())["fetched"] == "2026-11-16"
