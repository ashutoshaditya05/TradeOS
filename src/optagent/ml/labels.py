"""Labels: what each candidate trade would really have made under the fixed exit rules, after costs."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from optagent.backtest.costs import apply_slippage, trade_costs
from optagent.backtest.rules import PositionManager
from optagent.config import Settings

IST = ZoneInfo("Asia/Kolkata")
DECISION_START = time(9, 30)
DECISION_END = time(14, 40)
DECISION_STEP_MIN = 5
LABEL_COLUMNS = ["decision_ts", "strike", "option_type", "offset", "entry_ts", "entry_price", "exit_ts",
                 "exit_price", "exit_reason", "net_return"]


def decision_times(day: date) -> list[datetime]:
    t = datetime.combine(day, DECISION_START, tzinfo=IST)
    end = datetime.combine(day, DECISION_END, tzinfo=IST)
    out = []
    while t <= end:
        out.append(t)
        t += timedelta(minutes=DECISION_STEP_MIN)
    return out


def atm_and_step(strikes: list[float], spot: float) -> tuple[float, float | None]:
    """ATM = listed strike closest to spot (same rule as the engine); step = smallest strike gap."""
    strikes = sorted(set(strikes))
    atm = min(strikes, key=lambda k: abs(k - spot))
    step = min(b - a for a, b in zip(strikes, strikes[1:])) if len(strikes) > 1 else None
    return float(atm), step


def simulate_candidate(bars: pd.DataFrame, entry_ts: datetime, settings: Settings, lot_size: int, exchange: str,
                       day: date) -> dict | None:
    """Enter at entry_ts open (+ slippage), manage with the engine's PositionManager, return the outcome."""
    ts = list(bars["ts"])
    try:
        i = ts.index(entry_ts)
    except ValueError:
        return None
    o, h, l, c = (bars[col].to_numpy() for col in ("open", "high", "low", "close"))
    entry = apply_slippage(settings.costs, float(o[i]), "BUY")
    pm = PositionManager(entry_ts, entry, settings.risk, settings.costs)
    ex = None
    for j in range(i, len(ts)):
        ex = pm.on_bar(ts[j], float(o[j]), float(h[j]), float(l[j]), float(c[j]))
        if ex is not None:
            break
    if ex is None:  # contract's data ended before any exit: closed at last close, as the engine does
        ex = pm.force_exit(ts[-1], pm.last_close, "SQUARE_OFF_STALE")
    charges = trade_costs(settings.costs, exchange, entry, ex.price, lot_size, on=day).total
    return {"entry_ts": entry_ts, "entry_price": entry, "exit_ts": ex.ts, "exit_price": ex.price,
            "exit_reason": ex.reason, "net_return": (ex.price - entry - charges / lot_size) / entry}


def build_labels(md, underlying: str, day: date, settings: Settings, lot_size: int, exchange: str) -> pd.DataFrame:
    idx = md.index_bars(underlying, day)
    cb = md.contract_bars(underlying, day)
    if idx.empty or cb.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS)
    close_at = dict(zip(idx["ts"], idx["close"]))
    chain_at = {ts: g for ts, g in cb.groupby("ts")}
    contracts = {key: g.sort_values("ts").reset_index(drop=True) for key, g in cb.groupby(["strike", "option_type"])}
    rows = []
    for t in decision_times(day):
        if t not in close_at or t not in chain_at:
            continue
        chain = chain_at[t]
        atm, step = atm_and_step(list(chain["strike"]), float(close_at[t]))
        listed = set(zip(chain["strike"], chain["option_type"]))
        for off in settings.risk.strike_offsets_allowed:
            if off != 0 and step is None:
                continue
            strike = atm + off * (step or 0.0)
            for typ in ("CE", "PE"):
                if (strike, typ) not in listed:  # engine needs the contract quoted at signal time too
                    continue
                res = simulate_candidate(contracts[(strike, typ)], t + timedelta(minutes=1), settings, lot_size,
                                         exchange, day)
                if res is None:
                    continue
                rows.append({"decision_ts": t, "strike": strike, "option_type": typ, "offset": off, **res})
    return pd.DataFrame(rows, columns=LABEL_COLUMNS)
