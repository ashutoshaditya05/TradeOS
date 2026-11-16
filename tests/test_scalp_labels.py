import math
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from optagent.backtest.engine import run_backtest
from optagent.backtest.strategy import Signal
from optagent.dhan.parse import CANDLE_COLUMNS
from optagent.ml.scalp_labels import direction_labels, trade_labels
from tests.conftest import IST
from tests.test_engine import LOTS, FakeMarketData, Scripted, _t

DAYS = [date(2026, 1, 5) + timedelta(days=i) for i in range(40) if (date(2026, 1, 5) + timedelta(days=i)).weekday() < 5][:25]


def _day(d: date, slope: float, n: int = 375) -> pd.DataFrame:
    t0 = datetime(d.year, d.month, d.day, 9, 15, tzinfo=IST)
    closes = [25000.0 * (1 + slope * i) for i in range(n)]
    return pd.DataFrame({"ts": [t0 + timedelta(minutes=i) for i in range(n)], "open": closes, "high": closes,
                         "low": closes, "close": closes, "volume": 0, "oi": float("nan")}, columns=CANDLE_COLUMNS)


def _days():
    return {d: _day(d, (k % 5 - 2) * 1e-5) for k, d in enumerate(DAYS)}  # slopes -2e-5..+2e-5


def test_direction_classes_and_band():
    by_day = _days()
    lab = direction_labels(by_day)
    d = DAYS[24]
    row = lab[lab.ts == datetime(d.year, d.month, d.day, 9, 30, tzinfo=IST)].iloc[0]
    prev = [abs(by_day[p].close.iloc[30] / by_day[p].close.iloc[15] - 1) for p in DAYS[4:24]]
    assert row.band_15 == pytest.approx(0.5 * float(np.median(prev)))
    assert row.fwd_ret_15 == pytest.approx(by_day[d].close.iloc[30] / by_day[d].close.iloc[15] - 1)
    expected = 2 if row.fwd_ret_15 > row.band_15 else (0 if row.fwd_ret_15 < -row.band_15 else 1)
    assert row.dir_15 == expected
    assert math.isnan(lab[lab.ts.dt.date == DAYS[5]].band_15.iloc[20])  # fewer than 20 previous days


def test_band_uses_only_previous_days():
    a = _days()
    b = _days()
    b[DAYS[24]] = _day(DAYS[24], 9e-4)
    la, lb = direction_labels(a), direction_labels(b)
    day = lambda lab: lab[lab.ts.dt.date == DAYS[24]]
    assert np.allclose(day(la).band_30.to_numpy(), day(lb).band_30.to_numpy(), equal_nan=True)
    assert not np.allclose(day(la).fwd_ret_30.to_numpy(), day(lb).fwd_ret_30.to_numpy(), equal_nan=True)


def test_ret_never_crosses_day():
    lab = direction_labels(_days())
    last = lab[lab.ts.dt.date == DAYS[10]].tail(15)
    assert last.fwd_ret_15.isna().all() and last.dir_15.isna().all()


def test_trade_labels_itm_strikes(scalp_settings):
    md = FakeMarketData()
    md.add_day("NIFTY", date(2026, 11, 17), 375, lambda k, t, i: 100.0, spot=25020.0)
    lab = trade_labels(md, date(2026, 11, 17), scalp_settings, 65, "NSE")
    assert len(lab) == 316
    assert set(lab.ce_strike.dropna()) == {24950.0} and set(lab.pe_strike.dropna()) == {25050.0}


def _scalp_path(k, t, i):
    if i <= 46:            # flat until the 10:01 entry
        return 100.0
    if i <= 66:            # +2/min to 140: lock +20 at 130, trail 10 under the peak
        return 100.0 + 2 * (i - 46)
    return 140.0 - 3 * (i - 66)


def test_trade_labels_match_engine(scalp_settings):
    md = FakeMarketData()
    d = date(2026, 11, 17)
    md.add_day("NIFTY", d, 375, _scalp_path)
    lab = trade_labels(md, d, scalp_settings, 65, "NSE")
    row = lab[lab.decision_ts == _t(d, "10:00")].iloc[0]
    r = run_backtest(md, Scripted({("NIFTY", "10:00"): Signal("CE", -1, "t")}), scalp_settings, LOTS, d,
                     d + timedelta(days=1), ["NIFTY"])
    t = r.trades.iloc[0]
    assert (t.lots, t.strike, t.exit_reason) == (4, row.ce_strike, row.ce_exit_reason) == (4, 24950.0, "TRAIL")
    assert t.net_pnl == pytest.approx(row.ce_net) and bool(row.ce_profit) == (t.net_pnl > 0)
    assert t.exit_ts == row.ce_exit_ts
