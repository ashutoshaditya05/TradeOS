"""Threshold choice on validation months with a fast sequential simulator, plus baselines.

simulate_sequence mirrors the engine's day rules for fixed-lot scalps on pre-computed trade outcomes:
one position at a time (blocked until its exit minute), no entries at/after 14:45, max trades per day,
stop after N losses in a row, daily-limit room check before each trade, halt once realised loss hits the limit.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from optagent.backtest.costs import apply_slippage
from optagent.backtest.rules import risk_per_lot
from optagent.config import Settings
from optagent.ml.walkforward import TEST_START, VALID_START

GRID = [round(0.40 + 0.05 * k, 2) for k in range(7)]  # 0.40 .. 0.70
MIN_TRADES = 60


def simulate_sequence(rows: pd.DataFrame, take: np.ndarray, side: np.ndarray, settings: Settings, lot_size: int,
                      capital: float | None = None, exchange: str = "NSE") -> pd.DataFrame:
    risk, costs = settings.risk, settings.costs
    equity = capital if capital is not None else risk.capital
    limit_pct = risk.max_daily_loss_pct / 100
    ts_all, day_all = rows["ts"].to_numpy(), rows["day"].to_numpy()
    nets = {"CE": rows["ce_net"].to_numpy(float), "PE": rows["pe_net"].to_numpy(float)}
    exits = {"CE": rows["ce_exit_ts"].to_numpy(), "PE": rows["pe_exit_ts"].to_numpy()}
    prems = {"CE": rows["ce_prem"].to_numpy(float), "PE": rows["pe_prem"].to_numpy(float)}
    out = []
    i, n = 0, len(rows)
    while i < n:
        day = day_all[i]
        j = i
        while j < n and day_all[j] == day:
            j += 1
        start_eq, realized, count, streak = equity, 0.0, 0, 0
        halted = stopped = False
        busy_until = None
        for k in range(i, j):
            if not take[k] or halted or stopped:
                continue
            ts = pd.Timestamp(ts_all[k]).tz_convert("Asia/Kolkata") if pd.Timestamp(ts_all[k]).tzinfo else pd.Timestamp(ts_all[k])
            if ts.time() >= risk.no_new_entries_after or count >= risk.max_trades_per_day:
                continue
            if busy_until is not None and ts < busy_until:
                continue
            s = side[k]
            net = nets[s][k]
            if np.isnan(net):
                continue
            lots = risk.fixed_lots
            at_stop = lots * risk_per_lot(apply_slippage(costs, prems[s][k], "BUY"), lot_size, risk, costs, exchange)
            if at_stop > start_eq * limit_pct + realized:
                continue  # daily_room: a stop-loss would breach the daily limit
            exit_ts = pd.Timestamp(exits[s][k])
            out.append({"ts": ts, "day": day, "side": s, "net": float(net), "exit_ts": exit_ts})
            count += 1
            realized += net
            streak = streak + 1 if net < 0 else 0
            stopped = streak >= risk.max_consecutive_losses
            halted = realized <= -limit_pct * start_eq
            busy_until = exit_ts
        equity += realized
        i = j
    return pd.DataFrame(out, columns=["ts", "day", "side", "net", "exit_ts"])


def bootstrap_p5(daily_pnl: pd.Series, n: int = 2000, seed: int = 42) -> float:
    """5th percentile of total P&L when whole days are resampled with replacement."""
    values = np.asarray(daily_pnl, dtype=float)
    if len(values) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    totals = values[rng.integers(0, len(values), size=(n, len(values)))].sum(axis=1)
    return float(np.percentile(totals, 5))


def gate(rows_with_preds: pd.DataFrame, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    r = rows_with_preds
    up = (r["p30_up"] >= r["p30_down"]).to_numpy()
    p_dir = np.where(up, r["p30_up"], r["p30_down"]).astype(float)
    p_profit = np.where(up, r["p_profit_ce"], r["p_profit_pe"]).astype(float)
    take = (p_dir >= a) & (p_profit >= b) & ~np.isnan(p_dir) & ~np.isnan(p_profit)
    return take, np.where(up, "CE", "PE")


def _daily(trades: pd.DataFrame, days: list[date]) -> pd.Series:
    sums = trades.groupby("day")["net"].sum() if len(trades) else pd.Series(dtype=float)
    return sums.reindex(days, fill_value=0.0)


def choose_thresholds(rows: pd.DataFrame, preds: pd.DataFrame, settings: Settings, lot_size: int,
                      min_trades: int = MIN_TRADES) -> dict | None:
    """Best (a, b) on VALIDATION months only, accepted only with >= min_trades and a positive bootstrap p5."""
    val = rows[(rows["day"] >= VALID_START) & (rows["day"] < TEST_START)]
    merged = val.merge(preds, on="ts", how="inner").sort_values("ts", kind="stable").reset_index(drop=True)
    days = sorted(val["day"].unique())
    best = None
    for a in GRID:
        for b in GRID:
            take, side = gate(merged, a, b)
            trades = simulate_sequence(merged, take, side, settings, lot_size)
            if len(trades) < min_trades:
                continue
            p5 = bootstrap_p5(_daily(trades, days))
            net = float(trades["net"].sum())
            if p5 > 0 and (best is None or net > best["net"]):
                best = {"a": a, "b": b, "trades": int(len(trades)), "net": net, "p5": p5,
                        "win_rate": float((trades["net"] > 0).mean())}
    return best


def random_baseline(rows: pd.DataFrame, rate: float, settings: Settings, lot_size: int, seeds: int = 20,
                    capital: float | None = None) -> dict:
    nets, counts, wins = [], [], []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        take = rng.random(len(rows)) < rate
        side = rng.choice(np.array(["CE", "PE"]), len(rows))
        t = simulate_sequence(rows, take, side, settings, lot_size, capital)
        nets.append(float(t["net"].sum()))
        counts.append(len(t))
        wins.append(float((t["net"] > 0).mean()) if len(t) else float("nan"))
    return {"seeds": seeds, "net": float(np.mean(nets)), "net_std": float(np.std(nets)),
            "trades": float(np.mean(counts)), "win_rate": float(np.nanmean(wins)) if counts else float("nan")}


def momentum_baseline(rows: pd.DataFrame, take: np.ndarray, settings: Settings, lot_size: int,
                      capital: float | None = None) -> pd.DataFrame:
    """Same minutes as the model, but direction = sign of NIFTY's last 15-minute move."""
    side = np.where(rows["ret_15"].to_numpy(float) > 0, "CE", "PE")
    return simulate_sequence(rows, take, side, settings, lot_size, capital)
