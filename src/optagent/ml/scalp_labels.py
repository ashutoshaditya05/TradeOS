"""Scalp labels.

direction_labels: which way NIFTY went over the next 15 / 30 minutes (columns fwd_ret_h, band_h, dir_h), relative to a 'sideways' band taken
                  from the previous 20 trading days at the same minute of day (past data only).
trade_labels:     what the user's scalp on the 1-ITM option (CE offset -1, PE offset +1) would really have
                  made at 4 lots after costs, replayed through the backtester's own PositionManager.
"""

from __future__ import annotations

import warnings
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from optagent.config import Settings
from optagent.ml.labels import IST, atm_and_step, simulate_candidate

SESSION_MINUTES = 375  # 09:15 .. 15:29
SCALP_START = time(9, 30)
SCALP_END = time(14, 45)
DOWN, SIDEWAYS, UP = 0, 1, 2
TRADE_LABEL_COLUMNS = ["decision_ts"] + [f"{s}_{c}" for s in ("ce", "pe") for c in
                                         ("strike", "entry", "net", "profit", "exit_reason", "exit_ts")]


def scalp_decision_times(day: date) -> list[datetime]:
    t = datetime.combine(day, SCALP_START, tzinfo=IST)
    end = datetime.combine(day, SCALP_END, tzinfo=IST)
    out = []
    while t <= end:
        out.append(t)
        t += timedelta(minutes=1)
    return out


def _minute_index(ts: pd.Series) -> np.ndarray:
    return ((ts.dt.hour * 60 + ts.dt.minute) - (9 * 60 + 15)).to_numpy()


def direction_labels(index_by_day: dict[date, pd.DataFrame], horizons: tuple[int, ...] = (15, 30),
                     lookback_days: int = 20) -> pd.DataFrame:
    days = sorted(index_by_day)
    frames = []
    abs_hist: dict[int, list[np.ndarray]] = {h: [] for h in horizons}  # per day: |ret_h| by minute of day
    for d in days:
        bars = index_by_day[d].sort_values("ts")
        c = bars["close"].to_numpy(dtype=float)
        minute = _minute_index(bars["ts"])
        out = pd.DataFrame({"ts": bars["ts"].to_numpy()})
        for h in horizons:
            ret = np.full(len(c), np.nan)
            if len(c) > h:
                ret[:-h] = c[h:] / c[:-h] - 1.0
            prev = abs_hist[h][-lookback_days:]
            band = np.full(len(c), np.nan)
            if len(prev) >= lookback_days:
                stack = np.vstack(prev)  # lookback x 375
                with warnings.catch_warnings():  # late minutes have no h-minute move yet: all-NaN columns
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(stack, axis=0)
                ok = (minute >= 0) & (minute < SESSION_MINUTES)
                band[ok] = 0.5 * med[minute[ok]]
            label = np.where(np.isnan(ret) | np.isnan(band), np.nan,
                             np.where(ret > band, UP, np.where(ret < -band, DOWN, SIDEWAYS)))
            # "fwd_" = the FUTURE move being predicted; never a model input (past returns are ret_k features)
            out[f"fwd_ret_{h}"], out[f"band_{h}"], out[f"dir_{h}"] = ret, band, label
            by_minute = np.full(SESSION_MINUTES, np.nan)
            ok = (minute >= 0) & (minute < SESSION_MINUTES)
            by_minute[minute[ok]] = np.abs(ret[ok])
            abs_hist[h].append(by_minute)  # appended after use: today's moves never set today's band
        frames.append(out)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"]).dt.tz_convert("Asia/Kolkata")
    return df


def trade_labels(md, day: date, settings: Settings, lot_size: int, exchange: str) -> pd.DataFrame:
    idx = md.index_bars("NIFTY", day)
    cb = md.contract_bars("NIFTY", day)
    if idx.empty or cb.empty:
        return pd.DataFrame(columns=TRADE_LABEL_COLUMNS)
    qty = settings.risk.fixed_lots * lot_size
    close_at = dict(zip(idx["ts"], idx["close"]))
    chain_at = {ts: g for ts, g in cb.groupby("ts")}
    contracts = {key: g.sort_values("ts").reset_index(drop=True) for key, g in cb.groupby(["strike", "option_type"])}
    rows = []
    for t in scalp_decision_times(day):
        row: dict = {"decision_ts": t}
        chain = chain_at.get(t)
        if t not in close_at or chain is None:
            rows.append(row)
            continue
        atm, step = atm_and_step(list(chain["strike"]), float(close_at[t]))
        listed = set(zip(chain["strike"], chain["option_type"]))
        for side, typ, off in (("ce", "CE", -1), ("pe", "PE", +1)):
            if step is None:
                continue
            strike = atm + off * step
            if (strike, typ) not in listed:
                continue
            res = simulate_candidate(contracts[(strike, typ)], t + timedelta(minutes=1), settings, qty, exchange, day)
            if res is None:
                continue
            net = res["net_return"] * res["entry_price"] * qty
            row.update({f"{side}_strike": strike, f"{side}_entry": res["entry_price"], f"{side}_net": net,
                        f"{side}_profit": net > 0, f"{side}_exit_reason": res["exit_reason"],
                        f"{side}_exit_ts": res["exit_ts"]})
        rows.append(row)
    return pd.DataFrame(rows, columns=TRADE_LABEL_COLUMNS)
