from dataclasses import replace
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from optagent.backtest.costs import apply_slippage, trade_costs
from optagent.backtest.data import CONTRACT_COLUMNS
from optagent.backtest.engine import TRADE_COLUMNS, run_backtest
from optagent.backtest.strategy import Signal
from optagent.dhan.parse import CANDLE_COLUMNS
from tests.conftest import IST

LOTS = {"NIFTY": 65, "SENSEX": 20, "BANKNIFTY": 30}
D1, D2 = date(2026, 11, 17), date(2026, 11, 18)


def _t(day: date, hhmm: str) -> datetime:
    h, m = map(int, hhmm.split(":"))
    return datetime(day.year, day.month, day.day, h, m, tzinfo=IST)


class FakeMarketData:
    def __init__(self):
        self.index: dict = {}
        self.contracts: dict = {}

    def add_day(self, u, day, n, price_fn, spot=25000.0, strikes=(24950.0, 25000.0, 25050.0),
                types=("CE", "PE"), contract_minutes=None, missing=()):
        t0 = _t(day, "09:15")
        times = [t0 + timedelta(minutes=i) for i in range(n)]
        self.index[(u, day)] = pd.DataFrame(
            [{"ts": t, "open": spot, "high": spot, "low": spot, "close": spot, "volume": 0, "oi": float("nan")}
             for t in times], columns=CANDLE_COLUMNS)
        rows = []
        for i in range(contract_minutes if contract_minutes is not None else n):
            for k in strikes:
                for typ in types:
                    if (k, typ, i) in missing:
                        continue
                    p = price_fn(k, typ, i)
                    rows.append({"ts": times[i], "strike": k, "option_type": typ, "open": p, "high": p, "low": p,
                                 "close": p, "volume": 1, "oi": 1})
        self.contracts[(u, day)] = pd.DataFrame(rows, columns=CONTRACT_COLUMNS)

    def index_bars(self, u, day, minutes=1):
        return self.index.get((u, day), pd.DataFrame(columns=CANDLE_COLUMNS))

    def contract_bars(self, u, day):
        return self.contracts.get((u, day), pd.DataFrame(columns=CONTRACT_COLUMNS))

    def trading_days(self, u, start, end):
        return sorted(d for (uu, d) in self.index if uu == u and start <= d < end and (u, d) in self.contracts)


class Scripted:
    name = "scripted"

    def __init__(self, signals: dict):
        self.signals = signals

    def signal(self, ctx):
        return self.signals.get((ctx.underlying, ctx.ts.strftime("%H:%M")))


def flat(price=100.0):
    return lambda k, t, i: price


def _run(settings, md, signals, start=D1, end=D2, underlyings=("NIFTY",), **risk):
    # scenarios below are sized for Rs 1 lakh with percent exits, independent of settings.toml
    risk = {"capital": 100000.0, "exit_mode": "percent", "sizing_mode": "risk", **risk}
    s = replace(settings, risk=replace(settings.risk, **risk))
    return run_backtest(md, Scripted(signals), s, LOTS, start, end, list(underlyings))


CE = Signal("CE", 0, "test")


def test_entry_fills_next_bar_open_with_slippage(settings):
    md = FakeMarketData()
    md.add_day("NIFTY", D1, 120, flat(100.0))
    r = _run(settings, md, {("NIFTY", "09:40"): CE})
    assert list(r.trades.columns) == TRADE_COLUMNS and len(r.trades) == 1
    t = r.trades.iloc[0]
    assert t.signal_ts == _t(D1, "09:40") and t.entry_ts == _t(D1, "09:41")
    assert t.entry_price == pytest.approx(apply_slippage(settings.costs, 100.0, "BUY"))
    assert (t.strike, t.option_type, t.lots, t.qty) == (25000.0, "CE", 1, 65)
    assert t.exit_reason == "TIME" and t.exit_ts == _t(D1, "10:11")


def test_trade_pnl_includes_costs(settings):
    md = FakeMarketData()
    md.add_day("NIFTY", D1, 120, lambda k, t, i: 100.0 if i < 30 else 110.0)
    t = _run(settings, md, {("NIFTY", "09:40"): CE}).trades.iloc[0]
    assert t.gross_pnl == pytest.approx((t.exit_price - t.entry_price) * t.qty)
    c = trade_costs(settings.costs, "NSE", t.entry_price, t.exit_price, int(t.qty), on=D1).total
    assert t.costs == pytest.approx(c) and t.net_pnl == pytest.approx(t.gross_pnl - c)


def test_one_position_per_index_and_max_trades(settings):
    md = FakeMarketData()
    md.add_day("NIFTY", D1, 120, flat())
    r = _run(settings, md, {("NIFTY", "09:40"): CE, ("NIFTY", "09:45"): CE, ("NIFTY", "10:20"): CE},
             max_trades_per_day=1)
    assert len(r.trades) == 1
    assert r.skipped["position_open"] == 1 and r.skipped["max_trades"] == 1


def test_gap_through_stops_halts_the_day(settings):
    md = FakeMarketData()
    gap = lambda k, t, i: 100.0 if i < 30 else 40.0  # both indices gap far below their stops at 09:45
    md.add_day("NIFTY", D1, 120, gap)
    md.add_day("SENSEX", D1, 120, gap)
    r = _run(settings, md, {("NIFTY", "09:40"): CE, ("SENSEX", "09:40"): CE, ("NIFTY", "11:00"): CE},
             underlyings=("NIFTY", "SENSEX"))
    assert len(r.trades) == 2 and set(r.trades.exit_reason) == {"STOP"}
    assert bool(r.daily.halted.iloc[0]) and r.skipped["daily_halt"] == 1


def test_daily_limit_caps_new_trade_risk(settings):
    md = FakeMarketData()
    md.add_day("NIFTY", D1, 120, flat())
    md.add_day("SENSEX", D1, 120, flat())
    sigs = {("NIFTY", "09:40"): CE, ("SENSEX", "09:40"): CE}
    both = _run(settings, md, sigs, underlyings=("NIFTY", "SENSEX"))
    assert len(both.trades) == 2                      # 4% limit leaves room for two Rs ~1.7k at-stop risks
    tight = _run(settings, md, sigs, underlyings=("NIFTY", "SENSEX"), max_daily_loss_pct=2)
    assert len(tight.trades) == 1 and tight.skipped["size_below_one_lot"] == 1


def test_size_is_fixed_at_signal_time(settings):
    md = FakeMarketData()
    md.add_day("NIFTY", D1, 120, lambda k, t, i: 100.0 if i <= 25 else 140.0)  # gaps up after the signal
    t = _run(settings, md, {("NIFTY", "09:40"): CE}, capital=300000).trades.iloc[0]
    assert t.lots == 3 and t.qty == 195               # sized from the signal-minute close (100), not the 140 open


def test_held_strike_leaving_the_chain_is_a_data_gap(settings):
    md = FakeMarketData()
    gone = {(k, typ, i) for i in range(40, 120) for k in (24950.0, 25000.0) for typ in ("CE", "PE")}
    md.add_day("NIFTY", D1, 120, flat(), missing=gone)
    t = _run(settings, md, {("NIFTY", "09:40"): CE}).trades.iloc[0]
    assert t.exit_reason == "DATA_GAP" and t.exit_ts == _t(D1, "09:55")


def test_missing_bars_hold_then_stale_square_off(settings):
    md = FakeMarketData()
    md.add_day("NIFTY", D1, 366, flat(), contract_minutes=46)  # option bars stop at 10:00
    r = _run(settings, md, {("NIFTY", "09:40"): CE}, holding_minutes=600)
    t = r.trades.iloc[0]
    assert t.exit_reason == "SQUARE_OFF_STALE" and t.exit_ts == _t(D1, "15:15")
    assert t.exit_price == pytest.approx(apply_slippage(settings.costs, 100.0, "SELL"))


def test_signal_without_contract_is_skipped(settings):
    md = FakeMarketData()
    md.add_day("NIFTY", D1, 120, flat(), types=("CE",))
    r = _run(settings, md, {("NIFTY", "09:40"): Signal("PE", 0, "test")})
    assert r.trades.empty and r.skipped["no_contract"] == 1


def test_offset_outside_allowed_is_no_contract(settings):
    md = FakeMarketData()
    md.add_day("NIFTY", D1, 120, flat())
    r = _run(settings, md, {("NIFTY", "09:40"): Signal("CE", 2, "test")})
    assert r.skipped["no_contract"] == 1


def test_skipped_reasons_counted(settings):
    md = FakeMarketData()
    md.add_day("BANKNIFTY", D1, 120, flat(400.0))
    r = _run(settings, md, {("BANKNIFTY", "09:40"): CE}, underlyings=("BANKNIFTY",))
    assert r.trades.empty and r.skipped["size_below_one_lot"] == 1


def test_no_fill_after_cutoff_or_missing_next_bar(settings):
    md = FakeMarketData()
    md.add_day("NIFTY", D1, 366, flat(), missing={(25000.0, "CE", 316)})  # 14:31 bar missing
    r = _run(settings, md, {("NIFTY", "14:30"): CE, ("NIFTY", "14:45"): CE})
    assert r.trades.empty
    assert r.skipped["missing_next_bar"] == 1 and r.skipped["after_cutoff"] == 1


def test_equity_compounds_across_days(settings):
    md = FakeMarketData()
    up = lambda k, t, i: 100.0 if i < 30 else 110.0
    md.add_day("NIFTY", D1, 120, up)
    md.add_day("NIFTY", D2, 120, up)
    r = _run(settings, md, {("NIFTY", "09:40"): CE}, end=D2 + timedelta(days=1))
    d = r.daily.set_index("day")
    assert d.loc[D1, "start_equity"] == 100000.0
    assert d.loc[D2, "start_equity"] == pytest.approx(100000.0 + d.loc[D1, "net_pnl"])


def test_two_losses_in_a_row_stop_the_day(settings):
    md = FakeMarketData()
    gap_down = lambda k, t, i: 70.0 if i % 10 == 7 else 100.0  # fill at i%10==6, gap through the stop next bar
    md.add_day("NIFTY", D1, 120, gap_down)
    md.add_day("NIFTY", D2, 120, gap_down)
    sigs = {("NIFTY", "09:40"): CE, ("NIFTY", "09:50"): CE, ("NIFTY", "10:00"): CE}
    r = _run(settings, md, sigs, end=D2 + timedelta(days=1), max_daily_loss_pct=10)  # isolate the streak rule
    day1 = r.trades[r.trades.entry_ts.dt.date == D1]
    assert len(day1) == 2 and (day1.net_pnl < 0).all() and set(day1.exit_reason) == {"STOP"}
    assert r.skipped["loss_streak"] == 2  # 10:00 on day 1 and on day 2
    assert (r.trades.entry_ts.dt.date == D2).sum() == 2


def test_reward_risk_filter(settings):
    md = FakeMarketData()
    md.add_day("NIFTY", D1, 120, flat())
    r = _run(settings, md, {("NIFTY", "09:40"): Signal("CE", 0, "low", expected_return_pct=30.0),
                            ("NIFTY", "10:30"): Signal("CE", 0, "ok", expected_return_pct=40.0)})
    assert r.skipped["reward_risk"] == 1 and len(r.trades) == 1 and r.trades.signal_reason.iloc[0] == "ok"



def test_fixed_lots_always_four(settings):
    md = FakeMarketData()
    md.add_day("NIFTY", D1, 120, flat(180.0))
    t = _run(settings, md, {("NIFTY", "09:40"): CE}, capital=200000.0, exit_mode="points",
             sizing_mode="fixed_lots").trades.iloc[0]
    assert (t.lots, t.qty) == (4, 260)


def test_fixed_lots_daily_room(settings):
    md = FakeMarketData()
    stop_out = lambda k, t, i: 80.0 if i % 10 == 7 else 100.0  # every entry gaps through the 15-point stop
    md.add_day("NIFTY", D1, 120, stop_out)
    r = _run(settings, md, {("NIFTY", "09:40"): CE, ("NIFTY", "09:50"): CE}, capital=200000.0,
             exit_mode="points", sizing_mode="fixed_lots", max_consecutive_losses=5)
    assert len(r.trades) == 1 and r.skipped["daily_room"] == 1  # Rs 8k limit cannot cover a 2nd ~Rs 5.4k stop
