"""Minute-by-minute backtest of single-leg option buying with the spec's fixed exit and risk rules.

Order inside each minute `ts` (no lookahead):
  1. entries signalled at the previous minute fill at this bar's open (+ buy slippage)
  2. open positions are managed on this bar (stop/trail/target/time/square-off)
  3. the daily loss limit is checked (realised + open P&L at last close)
  4. the strategy sees data up to the close of `ts`; a tradable signal is queued for the next minute
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd

from optagent.backtest.costs import apply_slippage, trade_costs
from optagent.backtest.rules import Exit, PositionManager, risk_per_lot, size_for_risk
from optagent.backtest.strategy import MinuteContext, Signal, Strategy
from optagent.config import Settings, exchange_of

TRADE_COLUMNS = ["underlying", "signal_ts", "entry_ts", "exit_ts", "strike", "option_type", "lots", "qty",
                 "entry_price", "exit_price", "gross_pnl", "costs", "net_pnl", "exit_reason", "signal_reason"]
DAILY_COLUMNS = ["day", "start_equity", "net_pnl", "trades", "halted"]
SKIP_REASONS = ("size_below_one_lot", "no_contract", "max_trades", "after_cutoff", "position_open",
                "missing_next_bar", "daily_halt", "loss_streak", "reward_risk", "daily_room")


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    daily: pd.DataFrame
    skipped: dict[str, int]


@dataclass
class _Pending:
    strike: float
    option_type: str
    signal_ts: datetime
    reason: str
    lots: int
    risk: float  # rupees lost if the stop is hit (incl. exit slippage and charges)


@dataclass
class _Open:
    strike: float
    option_type: str
    lots: int
    qty: int
    signal_ts: datetime
    reason: str
    pm: PositionManager
    risk: float

    def risk_at_stop(self) -> float:
        """Loss still possible if the stop is hit: zero once the trail has locked in breakeven."""
        return self.risk if self.pm.stop < self.pm.entry else 0.0


class _DayBook:
    """One underlying's data for one day, indexed for fast per-minute lookups."""

    def __init__(self, index_bars: pd.DataFrame, contract_bars: pd.DataFrame):
        self.index = index_bars.sort_values("ts").reset_index(drop=True)
        self._pos = {ts: i for i, ts in enumerate(self.index["ts"])}
        self._bars = {(r.strike, r.option_type, r.ts): (r.open, r.high, r.low, r.close)
                      for r in contract_bars.itertuples(index=False)}
        self._chain = {ts: g for ts, g in contract_bars.groupby("ts")}
        self._empty_chain = contract_bars.iloc[0:0]

    def bar(self, strike: float, option_type: str, ts: datetime):
        return self._bars.get((strike, option_type, ts))

    def strike_outside_chain(self, strike: float, ts: datetime) -> bool:
        """True when other strikes trade at ts but none as far out as `strike` (it left the data window)."""
        chain = self._chain.get(ts)
        if chain is None or chain.empty:
            return False
        return strike < chain["strike"].min() or strike > chain["strike"].max()

    def context(self, underlying: str, ts: datetime) -> MinuteContext | None:
        i = self._pos.get(ts)
        if i is None:
            return None
        return MinuteContext(underlying, ts, self.index.iloc[: i + 1], self._chain.get(ts, self._empty_chain))


def _resolve_strike(ctx: MinuteContext, sig: Signal, allowed: tuple[int, ...]) -> float | None:
    if sig.offset not in allowed:
        return None
    atm = ctx.atm_strike
    if atm is None:
        return None
    strikes = sorted(ctx.chain["strike"].unique())
    if sig.offset == 0:
        strike = atm
    elif len(strikes) < 2:
        return None
    else:
        step = min(b - a for a, b in zip(strikes, strikes[1:]))
        strike = atm + sig.offset * step
    have = ctx.chain[(ctx.chain["strike"] == strike) & (ctx.chain["option_type"] == sig.option_type)]
    return None if have.empty else float(strike)


def run_backtest(data, strategy: Strategy, settings: Settings, lot_sizes: dict[str, int], start: date, end: date,
                 underlyings: list[str]) -> BacktestResult:
    risk, costs = settings.risk, settings.costs
    skipped = {k: 0 for k in SKIP_REASONS}
    trades: list[dict] = []
    daily: list[dict] = []
    days_by_u = {u: set(data.trading_days(u, start, end)) for u in underlyings}
    all_days = sorted(set().union(*days_by_u.values())) if days_by_u else []
    equity = risk.capital

    for day in all_days:
        active = [u for u in underlyings if day in days_by_u[u]]
        books = {u: _DayBook(data.index_bars(u, day), data.contract_bars(u, day)) for u in active}
        timeline = sorted(set().union(*(set(b.index["ts"]) for b in books.values())))
        start_equity = equity
        open_pos: dict[str, _Open] = {}
        pending: dict[str, _Pending] = {}
        realized = 0.0
        trades_today = 0
        loss_streak = 0
        halted = streak_stop = False

        def close(u: str, pos: _Open, ex: Exit) -> None:
            nonlocal realized, loss_streak, streak_stop
            exchange = exchange_of(settings.indices[u])
            gross = (ex.price - pos.pm.entry) * pos.qty
            charges = trade_costs(costs, exchange, pos.pm.entry, ex.price, pos.qty, on=day).total
            net = gross - charges
            trades.append({"underlying": u, "signal_ts": pos.signal_ts, "entry_ts": pos.pm.entry_ts,
                           "exit_ts": ex.ts, "strike": pos.strike, "option_type": pos.option_type, "lots": pos.lots,
                           "qty": pos.qty, "entry_price": pos.pm.entry, "exit_price": ex.price, "gross_pnl": gross,
                           "costs": charges, "net_pnl": net, "exit_reason": ex.reason, "signal_reason": pos.reason})
            realized += net
            loss_streak = loss_streak + 1 if net < 0 else 0
            if loss_streak >= risk.max_consecutive_losses:
                streak_stop = True

        for ts in timeline:
            # 1. fill entries queued at the previous minute
            for u in list(pending):
                p = pending.pop(u)
                bar = books[u].bar(p.strike, p.option_type, ts)
                if bar is None:
                    skipped["missing_next_bar"] += 1
                    continue
                if ts.time() > risk.no_new_entries_after:
                    skipped["after_cutoff"] += 1
                    continue
                fill = apply_slippage(costs, bar[0], "BUY")
                open_pos[u] = _Open(p.strike, p.option_type, p.lots, p.lots * lot_sizes[u], p.signal_ts, p.reason,
                                    PositionManager(ts, fill, risk, costs), p.risk)
                trades_today += 1

            # 2. manage open positions on this bar
            for u in list(open_pos):
                pos = open_pos[u]
                bar = books[u].bar(pos.strike, pos.option_type, ts)
                if bar is not None:
                    ex = pos.pm.on_bar(ts, *bar)
                elif ts.time() >= risk.square_off_at:
                    ex = pos.pm.force_exit(ts, pos.pm.last_close, "SQUARE_OFF_STALE")
                elif books[u].strike_outside_chain(pos.strike, ts):
                    # The strike left the downloaded window: holding at a frozen mark could hide a loss.
                    ex = pos.pm.force_exit(ts, pos.pm.last_close, "DATA_GAP")
                else:
                    ex = None  # no trade in this contract this minute: hold, marked at last close
                if ex is not None:
                    close(u, open_pos.pop(u), ex)

            # 3. daily loss limit on realised + open P&L
            if not halted:
                unrealized = sum((p.pm.last_close - p.pm.entry) * p.qty for p in open_pos.values())
                if realized + unrealized <= -risk.max_daily_loss_pct / 100 * start_equity:
                    for u in list(open_pos):
                        pos = open_pos.pop(u)
                        close(u, pos, pos.pm.force_exit(ts, pos.pm.last_close, "DAILY_LOSS"))
                    skipped["daily_halt"] += len(pending)
                    pending.clear()
                    halted = True

            # 4. strategy signals at the close of this minute
            for u in active:
                ctx = books[u].context(u, ts)
                if ctx is None:
                    continue
                sig = strategy.signal(ctx)
                if sig is None:
                    continue
                if halted:
                    skipped["daily_halt"] += 1
                elif streak_stop:
                    skipped["loss_streak"] += 1
                elif ts.time() >= risk.no_new_entries_after:
                    skipped["after_cutoff"] += 1
                elif u in open_pos or u in pending:
                    skipped["position_open"] += 1
                elif trades_today + len(pending) >= risk.max_trades_per_day:
                    skipped["max_trades"] += 1
                elif (sig.expected_return_pct is not None
                      and sig.expected_return_pct < risk.min_reward_risk * risk.stop_loss_pct):
                    skipped["reward_risk"] += 1
                else:
                    strike = _resolve_strike(ctx, sig, risk.strike_offsets_allowed)
                    if strike is None:
                        skipped["no_contract"] += 1
                    else:
                        # Size now, from what is known at this minute's close: a real order's quantity is fixed
                        # when it is sent. At-stop risk must fit both the per-trade budget and what is left of
                        # the daily limit after other positions' at-stop risk.
                        quote = ctx.chain[(ctx.chain["strike"] == strike)
                                          & (ctx.chain["option_type"] == sig.option_type)]["close"].iloc[0]
                        est_fill = apply_slippage(costs, float(quote), "BUY")
                        exchange = exchange_of(settings.indices[u])
                        committed = (sum(p.risk_at_stop() for p in open_pos.values())
                                     + sum(p.risk for p in pending.values()))
                        daily_left = start_equity * risk.max_daily_loss_pct / 100 + realized - committed
                        per_lot = risk_per_lot(est_fill, lot_sizes[u], risk, costs, exchange)
                        if risk.sizing_mode == "fixed_lots":
                            lots = risk.fixed_lots
                            if lots * per_lot > daily_left:
                                skipped["daily_room"] += 1  # a stop-loss would breach the daily limit
                                lots = 0
                        else:
                            budget = min(start_equity * risk.max_risk_per_trade_pct / 100, daily_left)
                            lots = size_for_risk(budget, est_fill, lot_sizes[u], risk, costs, exchange)
                            if lots < 1:
                                skipped["size_below_one_lot"] += 1
                        if lots >= 1:
                            pending[u] = _Pending(strike, sig.option_type, ts, sig.reason, lots, lots * per_lot)

        # end of data for the day: nothing may be carried overnight
        if timeline:
            for u in list(open_pos):
                pos = open_pos.pop(u)
                close(u, pos, pos.pm.force_exit(timeline[-1], pos.pm.last_close, "SQUARE_OFF_STALE"))
        skipped["missing_next_bar"] += len(pending)
        equity += realized
        daily.append({"day": day, "start_equity": start_equity, "net_pnl": realized, "trades": trades_today,
                      "halted": halted})

    return BacktestResult(pd.DataFrame(trades, columns=TRADE_COLUMNS), pd.DataFrame(daily, columns=DAILY_COLUMNS),
                          skipped)
