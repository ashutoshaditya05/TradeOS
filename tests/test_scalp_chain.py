from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from optagent.backtest.data import CONTRACT_COLUMNS
from optagent.dhan.parse import CANDLE_COLUMNS
from optagent.ml.chain_features import CHAIN_COLUMNS, STRIKE_COLUMNS, chain_matrix, strike_matrix
from optagent.ml.features import DayData
from optagent.ml.greeks import bs_greeks, bs_price
from tests.conftest import IST

D = date(2026, 11, 17)
EXPIRY = date(2026, 11, 19)
STRIKES = [24800.0 + 50 * k for k in range(9)]  # 24800 .. 25200


def _t(i):
    return datetime(D.year, D.month, D.day, 9, 15, tzinfo=IST) + timedelta(minutes=i)


def _years(i):
    return (datetime(EXPIRY.year, EXPIRY.month, EXPIRY.day, 15, 30, tzinfo=IST) - _t(i)).total_seconds() / (365 * 86400)


def _index(n=120, spot=25000.0):
    return pd.DataFrame([{"ts": _t(i), "open": spot, "high": spot, "low": spot, "close": spot, "volume": 0,
                          "oi": float("nan")} for i in range(n)], columns=CANDLE_COLUMNS)


def _chain(n=120, spot=25000.0, iv=lambda k, typ, i: 14.0, oi=lambda k, typ, i: 1000.0):
    rows = []
    for i in range(n):
        for k in STRIKES:
            for typ in ("CE", "PE"):
                p = bs_price(spot, k, iv(k, typ, i), _years(i), typ)
                rows.append({"ts": _t(i), "strike": k, "option_type": typ, "open": p, "high": p, "low": p,
                             "close": p, "volume": 1, "oi": oi(k, typ, i), "iv": 0.0})
    return pd.DataFrame(rows, columns=CONTRACT_COLUMNS)


def _dd(index=None, chain=None):
    return DayData("NIFTY", D, index if index is not None else _index(), chain if chain is not None else _chain(),
                   None, None, EXPIRY, 65, 200000.0, 2.0)


def test_columns():
    dd = _dd()
    assert list(chain_matrix(dd, [_t(60)]).columns) == CHAIN_COLUMNS
    assert list(strike_matrix(dd, [_t(60)], stop_points=15).columns) == STRIKE_COLUMNS


def test_pcr_and_walls():
    oi = lambda k, typ, i: (5000.0 if (typ == "CE" and k == 25100) or (typ == "PE" and k == 24900) else 1000.0) + (
        2000.0 if typ == "PE" and i >= 50 else 0.0)
    row = chain_matrix(_dd(chain=_chain(oi=oi)), [_t(60)]).iloc[0]
    assert row.call_wall_dist == pytest.approx(25100 / 25000 - 1)
    assert row.put_wall_dist == pytest.approx(24900 / 25000 - 1)
    total_ce, total_pe = 9 * 1000 + 4000, 9 * 3000 + 4000
    assert row.pcr_oi == pytest.approx(total_pe / total_ce)
    assert row.pcr_chg_15 > 0          # put OI jumped at 10:05, inside the 10:00..10:15 window
    assert row.chain_width == 4.0      # 4 strikes on each side of ATM


def test_iv_skew_uses_otm_sides():
    iv = lambda k, typ, i: 18.0 if (typ == "PE" and k < 25000) else (12.0 if (typ == "CE" and k > 25000) else 14.0)
    row = chain_matrix(_dd(chain=_chain(iv=iv)), [_t(60)]).iloc[0]
    assert row.iv_skew == pytest.approx(6.0, abs=0.05)   # OTM put IV 18 - OTM call IV 12


def test_strike_greeks_from_own_iv():
    row = strike_matrix(_dd(chain=_chain(iv=lambda k, typ, i: 16.0)), [_t(60)], stop_points=15).iloc[0]
    g = bs_greeks(25000.0, 24950.0, 16.0, _years(60), "CE")
    assert row.ce_iv == pytest.approx(16.0, abs=0.01)
    assert row.ce_delta == pytest.approx(g["delta"], abs=1e-3) and row.ce_gamma == pytest.approx(g["gamma"], rel=1e-3)
    assert row.ce_stop_share == pytest.approx(15 / row.ce_prem)
    assert row.pe_iv == pytest.approx(16.0, abs=0.01) and row.pe_delta < 0
    assert row.ce_days_to_expiry == 2.0 and row.ce_is_expiry_day == 0.0


def test_chain_features_causal():
    iv = lambda k, typ, i: 14.0 + 0.02 * i + (0.5 if typ == "PE" else 0.0)
    oi = lambda k, typ, i: 1000.0 + 7 * i + (k - 24800) / 10
    full_index, full_chain = _index(), _chain(iv=iv, oi=oi)
    t = _t(70)
    full = pd.concat([chain_matrix(_dd(full_index, full_chain), [t]),
                      strike_matrix(_dd(full_index, full_chain), [t], 15)], axis=1).iloc[0]
    pi, pc = full_index[full_index.ts <= t], full_chain[full_chain.ts <= t]
    prefix = pd.concat([chain_matrix(_dd(pi, pc), [t]), strike_matrix(_dd(pi, pc), [t], 15)], axis=1).iloc[0]
    np.testing.assert_allclose(full.to_numpy(float), prefix.to_numpy(float), rtol=1e-12, equal_nan=True)
