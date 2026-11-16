from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from optagent.dhan.parse import CANDLE_COLUMNS
from optagent.ml.pa_features import PA_COLUMNS, price_action_matrix, rsi
from optagent.ml.smc import SMC_COLUMNS, SMCState, smc_matrix
from tests.conftest import IST, PROJECT

D = date(2026, 11, 17)
CHECK_MINUTES = ["09:31", "10:00", "11:07", "12:30", "14:45"]


def _bars(day: date, closes, spread=3.0) -> pd.DataFrame:
    t0 = datetime(day.year, day.month, day.day, 9, 15, tzinfo=IST)
    rows, prev = [], closes[0]
    for i, c in enumerate(closes):
        o = prev
        rows.append({"ts": t0 + timedelta(minutes=i), "open": o, "high": max(o, c) + spread,
                     "low": min(o, c) - spread, "close": c, "volume": 0, "oi": float("nan")})
        prev = c
    return pd.DataFrame(rows, columns=CANDLE_COLUMNS)


def _random_day(day: date, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return _bars(day, list(25000 + np.cumsum(rng.normal(0, 8, 375))))


def _row_at(m: pd.DataFrame, bars: pd.DataFrame, hhmm: str) -> pd.Series:
    h, mi = map(int, hhmm.split(":"))
    t = bars.ts.iloc[0].replace(hour=h, minute=mi)
    return m.loc[bars.index[bars.ts == t][0]]


def _assert_prefix_equal(full_fn, bars, prev, extra=()):
    full = full_fn(bars, prev, *extra)
    for hhmm in CHECK_MINUTES:
        h, mi = map(int, hhmm.split(":"))
        t = bars.ts.iloc[0].replace(hour=h, minute=mi)
        k = int(np.flatnonzero((bars.ts == t).to_numpy())[0])
        prefix = full_fn(bars.iloc[: k + 1].reset_index(drop=True), prev, *extra)
        a, b = full.iloc[k].to_numpy(dtype=float), prefix.iloc[k].to_numpy(dtype=float)
        bad = [col for col, x, y in zip(full.columns, a, b) if not (np.isnan(x) and np.isnan(y)) and abs(x - y) > 1e-9]
        assert not bad, f"{hhmm}: columns differ between whole day and prefix: {bad}"


def test_whole_day_matrix_equals_prefix_matrix_synthetic():
    prev, day = _random_day(D - timedelta(days=1), 1), _random_day(D, 2)
    vix = _bars(D, list(13 + np.cumsum(np.random.default_rng(3).normal(0, 0.01, 375))), spread=0.01)
    _assert_prefix_equal(price_action_matrix, day, prev, (vix,))
    _assert_prefix_equal(smc_matrix, day, prev)


def test_whole_day_matrix_equals_prefix_matrix_real():
    from optagent.backtest.data import MarketData
    from optagent.storage import ParquetStore
    if not (PROJECT / "data" / "index_1m" / "idx=NIFTY").exists():
        pytest.skip("no NIFTY data")
    md = MarketData(ParquetStore(PROJECT / "data"))
    days = md.trading_days("NIFTY", date(2025, 3, 3), date(2025, 3, 8))
    for prev_d, d in zip(days, days[1:]):
        day, prev = md.index_bars("NIFTY", d), md.index_bars("NIFTY", prev_d)
        _assert_prefix_equal(price_action_matrix, day, prev, (md.index_bars("INDIAVIX", d),))
        _assert_prefix_equal(smc_matrix, day, prev)


def test_columns_and_shape():
    prev, day = _random_day(D - timedelta(days=1), 1), _random_day(D, 2)
    pa, smc = price_action_matrix(day, prev, None), smc_matrix(day, prev)
    assert list(pa.columns) == PA_COLUMNS and list(smc.columns) == SMC_COLUMNS
    assert len(pa) == len(smc) == 375


def _feed(state: SMCState, bars, atr=10.0):
    out = []
    for o, h, l, c in bars:
        out.append(state.step(o, h, l, c, atr))
    return out


def test_swing_confirmed_after_k_bars():
    s = SMCState()
    highs = [100, 101, 105, 102, 101, 100]
    snaps = _feed(s, [(h - 1, h, h - 2, h - 1) for h in highs])
    assert np.isnan(snaps[3]["sh"])      # bar 2 high 105 not yet confirmed at bar 3
    assert snaps[4]["sh"] == 105         # confirmed two bars later


def test_bos_and_choch():
    s = SMCState()
    # up-trend: swing low 95 at bar 2, swing high 110 at bar 6, then break above 110 (BOS up),
    # then a later swing low 104 broken downwards -> CHoCH (first break against the up-trend)
    path = [100, 97, 95, 98, 102, 106, 110, 108, 107, 111, 113, 109, 104, 106, 108, 103, 101]
    snaps = _feed(s, [(c, c + 0.5, c - 0.5, c) for c in path])
    ups = [i for i, x in enumerate(snaps) if x["bos_dir"] == 1]
    assert ups and snaps[ups[0]]["choch_dir"] == 0      # first break: no prior trend, so not a change of character
    down = next(i for i, x in enumerate(snaps) if x["bos_dir"] == -1)
    assert snaps[down]["choch_dir"] == -1               # first break against the up-trend = bearish CHoCH
    last = snaps[-1]
    assert last["bos_dir"] == -1 and last["choch_dir"] == -1 and last["choch_idx"] == down


def test_fvg_detect_and_fill():
    s = SMCState()
    bars = [(100, 101, 99, 100.5), (100.5, 106, 100.4, 105.5), (105.5, 108, 102, 107),  # low[2]=102 > high[0]=101
            (107, 107.5, 104, 104.5), (104.5, 105, 100.5, 101)]                          # trades back through the gap
    snaps = _feed(s, bars)
    assert snaps[2]["bull_fvg"] == (102.0, 101.0)
    assert snaps[4]["fvg_filled_dir"] == 1 and snaps[4]["bull_fvg"] is None


def test_order_block():
    s = SMCState()
    bars = [(100, 101, 98, 99), (99, 100, 97, 98),          # last down candle: zone 97..100
            (98, 120.5, 97.5, 120)]                          # displacement up (22 >= 1.5 * 10)
    snaps = _feed(s, bars, atr=10.0)
    assert snaps[2]["bull_ob"] == (100.0, 97.0)
    s2 = _feed(s, [(118, 119, 99, 101)], atr=10.0)           # revisits the zone -> mitigated
    assert s2[-1]["bull_ob"] is None


def test_liquidity_sweep():
    s = SMCState()
    s.add_level(110.0, "high")                                # e.g. previous-day high
    snaps = _feed(s, [(108, 109, 107, 108.5), (108.5, 111.5, 108, 110.5), (110.5, 111, 108, 109)])
    assert snaps[-1]["sweep_dir"] == -1                       # wick above 110, closed back below within 3 bars


def test_rsi_known_values():
    x = np.array([44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89, 46.03, 45.61,
                  46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64])
    r = rsi(x, 14)
    assert r[14] == pytest.approx(70.46, abs=0.6)   # classic Wilder example (first value ~70.5)
