from dataclasses import replace
from datetime import date, timedelta

import pytest

from optagent.backtest.costs import apply_slippage, trade_costs
from optagent.backtest.engine import run_backtest
from optagent.backtest.strategy import Signal
from optagent.ml.labels import build_labels, decision_times, simulate_candidate
from tests.test_engine import LOTS, FakeMarketData, Scripted, _t

D1 = date(2026, 11, 17)


def _path(k, t, i):
    """Rises 1/min from 09:41 to 130, then falls 2/min: exercises the trailing stop."""
    if i <= 26:
        return 100.0
    if i <= 56:
        return 100.0 + (i - 26)
    return max(5.0, 130.0 - 2 * (i - 56))


def _contract(md, strike=25000.0, typ="CE"):
    cb = md.contract_bars("NIFTY", D1)
    return cb[(cb.strike == strike) & (cb.option_type == typ)].sort_values("ts").reset_index(drop=True)


def test_decision_grid():
    times = decision_times(D1)
    assert len(times) == 63 and times[0] == _t(D1, "09:30") and times[-1] == _t(D1, "14:40")
    assert all((t - times[0]).total_seconds() % 300 == 0 for t in times)


def test_label_matches_engine_trade(settings):
    md = FakeMarketData()
    md.add_day("NIFTY", D1, 300, _path)
    s = replace(settings, risk=replace(settings.risk, holding_minutes=600))
    trade = run_backtest(md, Scripted({("NIFTY", "09:40"): Signal("CE", 0, "t")}), s, LOTS, D1,
                         D1 + timedelta(days=1), ["NIFTY"]).trades.iloc[0]
    lab = simulate_candidate(_contract(md), _t(D1, "09:41"), s, 65, "NSE", D1)
    assert lab["entry_price"] == pytest.approx(trade.entry_price)
    assert lab["exit_price"] == pytest.approx(trade.exit_price)
    assert lab["exit_reason"] == trade.exit_reason == "TRAIL" and lab["exit_ts"] == trade.exit_ts


def test_net_return_formula(settings):
    md = FakeMarketData()
    md.add_day("NIFTY", D1, 120, lambda k, t, i: 100.0 if i <= 26 else 120.0)
    lab = simulate_candidate(_contract(md), _t(D1, "09:41"), settings, 65, "NSE", D1)
    entry, exit_ = lab["entry_price"], lab["exit_price"]
    assert entry == pytest.approx(apply_slippage(settings.costs, 100.0, "BUY"))
    charges = trade_costs(settings.costs, "NSE", entry, exit_, 65, on=D1).total
    assert lab["net_return"] == pytest.approx((exit_ - entry - charges / 65) / entry)


def test_candidate_without_next_bar_is_dropped(settings):
    md = FakeMarketData()
    md.add_day("NIFTY", D1, 120, lambda k, t, i: 100.0, missing={(25000.0, "CE", 26)})
    assert simulate_candidate(_contract(md), _t(D1, "09:41"), settings, 65, "NSE", D1) is None
    labels = build_labels(md, "NIFTY", D1, settings, 65, "NSE")
    hit = labels[(labels.decision_ts == _t(D1, "09:40")) & (labels.strike == 25000.0) & (labels.option_type == "CE")]
    assert hit.empty


def test_build_labels_grid(settings):
    md = FakeMarketData()
    md.add_day("NIFTY", D1, 375, lambda k, t, i: 100.0)
    labels = build_labels(md, "NIFTY", D1, settings, 65, "NSE")
    assert len(labels) == 63 * 6
    assert set(labels.offset) == {-1, 0, 1} and set(labels.option_type) == {"CE", "PE"}
    assert (labels.entry_ts - labels.decision_ts == timedelta(minutes=1)).all()


def test_label_uses_only_bars_after_decision(settings):
    md1, md2 = FakeMarketData(), FakeMarketData()
    md1.add_day("NIFTY", D1, 120, _path)
    md2.add_day("NIFTY", D1, 120, lambda k, t, i: 999.0 if i == 25 else _path(k, t, i))  # 09:40 bar changed
    l1 = build_labels(md1, "NIFTY", D1, settings, 65, "NSE")
    l2 = build_labels(md2, "NIFTY", D1, settings, 65, "NSE")
    pick = lambda l: l[l.decision_ts == _t(D1, "09:40")].net_return.tolist()
    assert pick(l1) == pick(l2)
