import math
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optagent.backtest.data import CONTRACT_COLUMNS
from optagent.dhan.parse import CANDLE_COLUMNS
from optagent.ml.features import FEATURE_COLUMNS, DayData, candidate_features, expiry_for
from optagent.ml.greeks import bs_greeks
from tests.conftest import IST, PROJECT

D = date(2026, 11, 17)


def _ts(day, i):
    return datetime(day.year, day.month, day.day, 9, 15, tzinfo=IST) + timedelta(minutes=i)


def _index(day, n=375, base=25000.0, step=1.0):
    return pd.DataFrame([{"ts": _ts(day, i), "open": base + i * step, "high": base + i * step + 3,
                          "low": base + i * step - 3, "close": base + i * step + 1, "volume": 0,
                          "oi": float("nan")} for i in range(n)], columns=CANDLE_COLUMNS)


def _contracts(day, n=375):
    rows = []
    for i in range(n):
        for k in (24950.0, 25000.0, 25050.0):
            for typ in ("CE", "PE"):
                p = 100.0 + i * 0.1 + (25000.0 - k) * (0.5 if typ == "CE" else -0.5)
                rows.append({"ts": _ts(day, i), "strike": k, "option_type": typ, "open": p, "high": p + 1,
                             "low": p - 1, "close": p, "volume": 10, "oi": 1000.0 + i + (k - 24900),
                             "iv": 14.0 + i * 0.01})
    return pd.DataFrame(rows, columns=CONTRACT_COLUMNS)


def _day(index=None, contracts=None, vix=None):
    return DayData("NIFTY", D, index if index is not None else _index(D), contracts if contracts is not None
                   else _contracts(D), _index(D - timedelta(days=1), base=24900.0, step=0.0),
                   vix if vix is not None else _index(D, base=13.0, step=0.001), expiry=date(2026, 11, 17),
                   lot_size=65, equity=200000.0, risk_pct=2.0)


T = _ts(D, 60)  # 10:15


def test_feature_columns_stable():
    f = candidate_features(_day(), T, 25000.0, "CE", 0)
    assert list(f) == FEATURE_COLUMNS
    assert all(isinstance(v, float) for v in f.values())


def test_features_ignore_future_bars():
    base = candidate_features(_day(), T, 25000.0, "CE", 0)
    idx, con, vix = _index(D), _contracts(D), _index(D, base=13.0, step=0.001)
    later = lambda df: df["ts"] > T
    for df in (idx, con, vix):
        for col in ("open", "high", "low", "close"):
            df.loc[later(df), col] = 1e9
    con.loc[later(con), ["oi", "iv"]] = 1e9
    poisoned = candidate_features(_day(idx, con, vix), T, 25000.0, "CE", 0)
    assert poisoned.keys() == base.keys()
    for k in base:
        assert (math.isnan(base[k]) and math.isnan(poisoned[k])) or base[k] == poisoned[k], k


def test_basic_feature_values():
    f = candidate_features(_day(), T, 25000.0, "CE", 0)
    assert f["is_ce"] == 1.0 and f["strike_offset"] == 0.0
    assert f["premium"] == pytest.approx(106.0)                       # 100 + 60*0.1
    assert f["ret_5"] == pytest.approx((25061.0) / (25056.0) - 1)       # close = base + i + 1
    assert f["is_expiry_day"] == 1.0 and f["days_to_expiry"] == 0.0
    assert f["minutes_since_open"] == 60.0 and f["weekday"] == float(D.weekday())


def test_affordability_feature():
    f = candidate_features(_day(), T, 25000.0, "CE", 0)
    assert f["affordability"] == pytest.approx(106.0 * 65 / (200000 * 0.02))


def test_bs_greeks_known_values():
    call = bs_greeks(25000.0, 25000.0, 15.0, 7 / 365, "CE")
    put = bs_greeks(25000.0, 25000.0, 15.0, 7 / 365, "PE")
    assert call["delta"] == pytest.approx(0.5, abs=0.03)
    assert put["delta"] == pytest.approx(call["delta"] - math.exp(-0.013 * 7 / 365), abs=0.01)
    assert call["theta_per_day"] < 0 and call["vega_per_pct"] > 0
    assert all(math.isnan(v) for v in bs_greeks(25000.0, 25000.0, 0.0, 7 / 365, "CE").values())


def test_expiry_rule():
    days = {date(2024, 3, 11) + timedelta(days=i) for i in range(30)} - {date(2024, 3, 28)}  # 28 Mar holiday
    assert expiry_for(date(2024, 3, 12), "NIFTY", days) == date(2024, 3, 14)        # Thursday
    assert expiry_for(date(2024, 3, 25), "NIFTY", days) == date(2024, 3, 27)        # Thursday holiday -> Wed
    assert expiry_for(date(2026, 11, 16), "NIFTY", set()) == date(2026, 11, 17)     # Tuesday from Sep 2025
    assert expiry_for(date(2025, 8, 29), "NIFTY", set()) == date(2025, 9, 2)        # switch week
    with pytest.raises(ValueError):
        expiry_for(D, "SENSEX", set())


def test_expiry_matches_data():
    """Calendar rule vs Dhan's real contract roll: expiring ATM options are nearly worthless at 15:25."""
    from optagent.backtest.data import MarketData
    from optagent.storage import ParquetStore
    root = PROJECT / "data"
    if not (root / "rolling_1m" / "idx=NIFTY").exists():
        pytest.skip("no NIFTY history on this machine")
    md = MarketData(ParquetStore(root))
    days = md.trading_days("NIFTY", date(2024, 1, 1), date(2024, 3, 1))
    trading = set(days)
    expiry_mins, other_mins = [], []
    for d in days:
        cb, idx = md.contract_bars("NIFTY", d), md.index_bars("NIFTY", d)
        t = datetime(d.year, d.month, d.day, 15, 25, tzinfo=IST)
        chain = cb[cb.ts == t]
        if chain.empty:
            continue
        spot = float(idx[idx.ts == t].close.iloc[0])
        atm = min(chain.strike.unique(), key=lambda k: abs(k - spot))
        low = float(chain[chain.strike == atm].close.min())
        (expiry_mins if expiry_for(d, "NIFTY", trading) == d else other_mins).append(low)
    assert len(expiry_mins) >= 6
    # every expiring ATM option is cheaper at 15:25 than any non-expiring one (Jan-Feb 2024: <=11.4 vs >=44)
    assert max(expiry_mins) < min(other_mins)
    assert np.median(expiry_mins) < 1.0


def test_expiry_rule_uses_holiday_list_beyond_data():
    # data ends 2026-11-16; 2026-11-24 (Tue) is a listed holiday -> expiry moves to Mon 2026-11-23
    known = {date(2026, 11, 13), date(2026, 11, 16)}
    assert expiry_for(date(2026, 11, 18), "NIFTY", known, holidays=frozenset({date(2026, 11, 24)})) == date(2026, 11, 23)


def test_implied_vol_recovers_sigma():
    from optagent.ml.greeks import bs_price, implied_vol
    for typ in ("CE", "PE"):
        for k in (24800.0, 25000.0, 25200.0):
            p = bs_price(25000.0, k, 14.0, 3 / 365, typ)
            assert implied_vol(np.array([p]), np.array([25000.0]), np.array([k]), np.array([3 / 365]),
                               np.array([typ == "CE"]))[0] == pytest.approx(14.0, abs=0.01)
    below_intrinsic = implied_vol(np.array([150.0]), np.array([25000.0]), np.array([24800.0]), np.array([3 / 365]),
                                  np.array([True]))
    assert math.isnan(below_intrinsic[0])


def test_day_data_uses_computed_iv_not_vendor():
    con = _contracts(D)
    con["iv"] = 999.0  # vendor value must be ignored
    f = candidate_features(_day(contracts=con), T, 25000.0, "CE", 0)
    assert 0 < f["iv"] < 200
