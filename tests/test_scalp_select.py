import math
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from optagent.backtest.engine import run_backtest
from optagent.ml.scalp_dataset import build_scalp_dataset
from optagent.ml.scalp_select import (bootstrap_p5, choose_thresholds, momentum_baseline, random_baseline,
                                      simulate_sequence)
from optagent.ml.scalp_strategy import ScalpStrategy
from optagent.backtest.strategy import MinuteContext
from tests.conftest import IST
from tests.test_engine import LOTS, FakeMarketData, _t

DAYS = [date(2026, 11, 16), date(2026, 11, 17), date(2026, 11, 18)]


def _wave(k, t, i):
    return 120.0 + 40.0 * math.sin(i / 7.0) + (3.0 if t == "PE" else 0.0)


def _md():
    md = FakeMarketData()
    for d in DAYS:
        md.add_day("NIFTY", d, 375, _wave, spot=25010.0)
    return md


def _signals():
    out = []
    for d in DAYS:
        for k, hhmm in enumerate(["09:40", "10:20", "11:00", "11:40", "12:20", "13:00", "13:40", "14:20"]):
            out.append((_t(d, hhmm), "CE" if k % 2 == 0 else "PE"))
    return out


def _preds(signals):
    rows = []
    for ts, side in signals:
        up = side == "CE"
        rows.append({"ts": ts, "p30_up": 0.9 if up else 0.05, "p30_down": 0.05 if up else 0.9, "p30_side": 0.05,
                     "p_profit_ce": 0.9 if up else 0.1, "p_profit_pe": 0.1 if up else 0.9})
    return pd.DataFrame(rows)


def test_fast_sim_matches_engine(scalp_settings, tmp_path):
    from dataclasses import replace
    # a bigger account and a looser streak rule so several trades per day are compared, not just one
    scalp_settings = replace(scalp_settings, risk=replace(scalp_settings.risk, capital=1_000_000.0,
                                                          max_consecutive_losses=5))
    md = _md()
    rows = build_scalp_dataset(md, "NIFTY", DAYS[0], DAYS[-1] + timedelta(days=1), scalp_settings, 65, tmp_path)
    sigs = _signals()
    take = rows["ts"].isin([ts for ts, _ in sigs]).to_numpy()
    side = np.array(["CE" if dict(sigs).get(ts) == "CE" else "PE" for ts in rows["ts"]])
    fast = simulate_sequence(rows, take, side, scalp_settings, 65)
    eng = run_backtest(md, ScalpStrategy(_preds(sigs), 0.5, 0.5), scalp_settings, LOTS, DAYS[0],
                       DAYS[-1] + timedelta(days=1), ["NIFTY"]).trades
    assert len(fast) == len(eng) >= 12
    assert list(fast["ts"]) == list(eng["signal_ts"])
    assert list(fast["side"]) == list(eng["option_type"])
    np.testing.assert_allclose(fast["net"].to_numpy(), eng["net_pnl"].to_numpy(), rtol=1e-9)


def _rows(days: int, per_day: int = 20, net=lambda rng, n: rng.normal(500, 3000, n), start=date(2024, 1, 1), seed=0):
    rng = np.random.default_rng(seed)
    out, d = [], start
    while len(out) < days * per_day:
        if d.weekday() < 5:
            for k in range(per_day):
                ts = datetime(d.year, d.month, d.day, 9, 30, tzinfo=IST) + timedelta(minutes=15 * k)
                out.append({"ts": ts, "day": d, "ce_prem": 100.0, "pe_prem": 100.0,
                            "ce_exit_ts": ts + timedelta(minutes=5), "pe_exit_ts": ts + timedelta(minutes=5)})
        d += timedelta(days=1)
    df = pd.DataFrame(out)
    df["ce_net"], df["pe_net"] = net(rng, len(df)), net(rng, len(df))
    df["ret_15"] = rng.normal(0, 0.001, len(df))
    return df


def _preds_for(rows, seed=0):
    rng = np.random.default_rng(seed)
    n = len(rows)
    up = rng.uniform(0.2, 0.8, n)
    return pd.DataFrame({"ts": rows["ts"], "p30_up": up, "p30_down": 1 - up - 0.05, "p30_side": 0.05,
                         "p_profit_ce": rng.uniform(0.3, 0.8, n), "p_profit_pe": rng.uniform(0.3, 0.8, n)})


def test_bootstrap_p5_is_a_lower_bound():
    daily = pd.Series(np.r_[np.full(80, 1000.0), np.full(20, -2000.0)])
    p5 = bootstrap_p5(daily)
    assert p5 < daily.sum() and p5 == bootstrap_p5(daily)  # deterministic (seeded)


def test_threshold_requires_bootstrap_and_60_trades(scalp_settings):
    few = _rows(days=5, per_day=2)
    assert choose_thresholds(few, _preds_for(few), scalp_settings, 65) is None          # < 60 trades
    noisy = _rows(days=150, net=lambda rng, n: rng.normal(-200, 4000, n))
    assert choose_thresholds(noisy, _preds_for(noisy), scalp_settings, 65) is None      # p5 not above 0
    good = _rows(days=150, net=lambda rng, n: rng.normal(1500, 1000, n))
    res = choose_thresholds(good, _preds_for(good), scalp_settings, 65)
    assert res is not None and res["trades"] >= 60 and res["p5"] > 0


def test_selection_ignores_test_months(scalp_settings):
    rows = _rows(days=600, net=lambda rng, n: rng.normal(1500, 1000, n), start=date(2024, 1, 1))
    preds = _preds_for(rows)
    a = choose_thresholds(rows, preds, scalp_settings, 65)
    changed = rows.copy()
    test = changed["day"] >= date(2026, 1, 1)
    changed.loc[test, ["ce_net", "pe_net"]] = -99999.0
    assert choose_thresholds(changed, preds, scalp_settings, 65) == a


def test_random_baseline_rate(scalp_settings):
    rows = _rows(days=50)
    res = random_baseline(rows, rate=0.3, settings=scalp_settings, lot_size=65, seeds=20)
    assert res["seeds"] == 20 and 0 < res["trades"] <= 5 * 50
    mom = momentum_baseline(rows, np.ones(len(rows), bool), scalp_settings, 65)
    assert set(mom["side"]) <= {"CE", "PE"}


def test_strategy_signals_itm_offsets():
    ts = datetime(2026, 11, 17, 10, 0, tzinfo=IST)
    strat = ScalpStrategy(_preds([(ts, "PE")]), 0.5, 0.5)
    ctx = MinuteContext("NIFTY", ts, pd.DataFrame(), pd.DataFrame())
    sig = strat.signal(ctx)
    assert sig.option_type == "PE" and sig.offset == 1
    strat_ce = ScalpStrategy(_preds([(ts, "CE")]), 0.5, 0.5)
    assert strat_ce.signal(ctx).offset == -1
    assert ScalpStrategy(_preds([(ts, "CE")]), 0.95, 0.5).signal(ctx) is None       # direction gate
    assert strat.signal(MinuteContext("NIFTY", ts + timedelta(minutes=1), pd.DataFrame(), pd.DataFrame())) is None
