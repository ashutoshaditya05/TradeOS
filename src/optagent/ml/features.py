"""Model inputs for one candidate at one decision minute, using only data with ts <= decision minute.

DayData indexes one underlying's day once; feature functions then only look at positions <= t.
The same functions feed the training dataset and the live/backtest ModelStrategy.
"""

from __future__ import annotations

import bisect
import math
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from optagent.ml.greeks import bs_greeks, implied_vol
from optagent.ml.labels import atm_and_step

NAN = float("nan")
# Bump when feature definitions change: the dataset cache is keyed on it.
FEATURE_VERSION = 2  # v2: IV computed from option prices instead of the vendor's IV
OPENING_RANGE_END = time(9, 30)
EXPIRY_CLOSE = time(15, 30)
NIFTY_TUESDAY_FROM = date(2025, 9, 1)  # NIFTY weekly expiry moved from Thursday to Tuesday

INDEX_FEATURES = [
    "ret_1", "ret_5", "ret_15", "ret_30", "dist_open", "or_high_dist", "or_low_dist", "range_pos", "rv_15",
    "rv_60", "gap", "prev_high_dist", "prev_low_dist", "prev_close_dist", "minutes_since_open", "vix_level",
    "vix_chg_open", "vix_chg_15", "minute_of_day", "weekday",
]
CONTRACT_FEATURES = [
    "is_ce", "strike_offset", "premium", "premium_rel_atm", "prem_ret_5", "prem_ret_15", "iv", "iv_chg_5", "iv_chg_15",
    "oi", "oi_chg_15", "pcr", "strike_dist", "delta", "theta_per_day", "vega_per_pct", "theta_over_premium",
    "days_to_expiry", "is_expiry_day", "affordability",
]
FEATURE_COLUMNS = INDEX_FEATURES + CONTRACT_FEATURES


def expiry_for(day: date, underlying: str, trading_days: set[date], holidays: frozenset[date] = frozenset()) -> date:
    """Nearest NIFTY weekly expiry on/after `day` (Thu until 2025-08-31, Tue after); holiday -> previous trading day."""
    if underlying != "NIFTY":
        raise ValueError(f"expiry calendar only defined for NIFTY, not {underlying}")
    last_known = max(trading_days) if trading_days else None

    def trading(d: date) -> bool:
        if last_known is not None and d <= last_known:
            return d in trading_days
        return d.weekday() < 5 and d not in holidays

    thursday = day + timedelta(days=(3 - day.weekday()) % 7)
    if thursday < NIFTY_TUESDAY_FROM:
        exp = thursday
    else:
        start = max(day, NIFTY_TUESDAY_FROM)
        exp = start + timedelta(days=(1 - start.weekday()) % 7)
    while not trading(exp) and exp > day:
        exp -= timedelta(days=1)
    return exp


def _ratio(a: float, b: float) -> float:
    return a / b - 1.0 if b and not math.isnan(a) and not math.isnan(b) else NAN


class DayData:
    def __init__(self, underlying: str, day: date, index_bars: pd.DataFrame, contract_bars: pd.DataFrame,
                 prev_day_bars: pd.DataFrame, vix_bars: pd.DataFrame, expiry: date, lot_size: int, equity: float,
                 risk_pct: float):
        self.underlying, self.day, self.expiry = underlying, day, expiry
        self.lot_size, self.equity, self.risk_pct = lot_size, equity, risk_pct
        idx = index_bars.sort_values("ts")
        self.ts = list(idx["ts"])
        self.pos = {t: i for i, t in enumerate(self.ts)}
        self.o, self.h, self.l, self.c = (idx[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
        prev = prev_day_bars
        self.prev = ((float(prev["high"].max()), float(prev["low"].min()), float(prev.sort_values("ts")["close"].iloc[-1]))
                     if prev is not None and not prev.empty else (NAN, NAN, NAN))
        vix = vix_bars.sort_values("ts") if vix_bars is not None else pd.DataFrame(columns=["ts", "open", "close"])
        self.vix_ts = list(vix["ts"])
        self.vix_o = vix["open"].to_numpy(dtype=float) if len(vix) else np.array([])
        self.vix_c = vix["close"].to_numpy(dtype=float) if len(vix) else np.array([])
        iv = self._computed_iv(contract_bars, expiry)
        self.quote = {(r.strike, r.option_type, r.ts): (float(r.close), float(v), float(r.oi))
                      for r, v in zip(contract_bars.itertuples(index=False), iv)}
        self.chain_at = {t: g for t, g in contract_bars.groupby("ts")}

    def _computed_iv(self, contracts: pd.DataFrame, expiry: date) -> np.ndarray:
        """Our own IV for every contract bar: from its close, the index close at the same minute and the time
        left to 15:30 on expiry day. The vendor's IV column is ignored."""
        if contracts.empty:
            return np.array([])
        close_at = dict(zip(self.ts, self.c))
        spots = np.array([close_at.get(t, np.nan) for t in contracts["ts"]], dtype=float)
        tz = contracts["ts"].iloc[0].tzinfo
        expiry_ts = pd.Timestamp(datetime.combine(expiry, EXPIRY_CLOSE, tzinfo=tz))
        t_years = (expiry_ts - pd.to_datetime(contracts["ts"])).dt.total_seconds().to_numpy() / (365 * 86400)
        return implied_vol(contracts["close"].to_numpy(dtype=float), spots, contracts["strike"].to_numpy(dtype=float),
                           t_years, (contracts["option_type"] == "CE").to_numpy())

    def spot(self, t: datetime) -> float:
        return float(self.c[self.pos[t]])


def index_features(dd: DayData, t: datetime) -> dict[str, float]:
    i = dd.pos[t]
    c = dd.c[: i + 1]
    last = c[-1]
    f: dict[str, float] = {}
    for k in (1, 5, 15, 30):
        f[f"ret_{k}"] = last / c[-1 - k] - 1.0 if len(c) > k else NAN
    day_open = dd.o[0]
    f["dist_open"] = last / day_open - 1.0
    or_n = sum(1 for ts in dd.ts[: i + 1] if ts.time() < OPENING_RANGE_END)
    if or_n:
        f["or_high_dist"] = last / dd.h[:or_n].max() - 1.0
        f["or_low_dist"] = last / dd.l[:or_n].min() - 1.0
    else:
        f["or_high_dist"] = f["or_low_dist"] = NAN
    hi, lo = dd.h[: i + 1].max(), dd.l[: i + 1].min()
    f["range_pos"] = (last - lo) / (hi - lo) if hi > lo else NAN
    logret = np.diff(np.log(c))
    for k in (15, 60):
        f[f"rv_{k}"] = float(np.std(logret[-k:], ddof=1) * math.sqrt(375)) if len(logret) >= k else NAN
    ph, pl, pc = dd.prev
    f["gap"] = _ratio(day_open, pc)
    f["prev_high_dist"], f["prev_low_dist"], f["prev_close_dist"] = _ratio(last, ph), _ratio(last, pl), _ratio(last, pc)
    f["minutes_since_open"] = float(i)
    j = bisect.bisect_right(dd.vix_ts, t) - 1
    if j >= 0:
        f["vix_level"] = float(dd.vix_c[j])
        f["vix_chg_open"] = _ratio(dd.vix_c[j], dd.vix_o[0])
        f["vix_chg_15"] = _ratio(dd.vix_c[j], dd.vix_c[j - 15]) if j >= 15 else NAN
    else:
        f["vix_level"] = f["vix_chg_open"] = f["vix_chg_15"] = NAN
    f["minute_of_day"] = float(t.hour * 60 + t.minute)
    f["weekday"] = float(t.weekday())
    return {k: float(f[k]) for k in INDEX_FEATURES}


def contract_features(dd: DayData, t: datetime, strike: float, option_type: str, offset: int) -> dict[str, float]:
    spot = dd.spot(t)
    q = dd.quote.get((strike, option_type, t), (NAN, NAN, NAN))
    premium, iv, oi = q

    def back(minutes: int, field: int) -> float:
        return dd.quote.get((strike, option_type, t - timedelta(minutes=minutes)), (NAN, NAN, NAN))[field]

    chain = dd.chain_at.get(t)
    atm_prem = pcr = NAN
    if chain is not None and not chain.empty:
        atm, _ = atm_and_step(list(chain["strike"]), spot)
        atm_prem = dd.quote.get((atm, option_type, t), (NAN,))[0]
        ce_oi = chain.loc[chain["option_type"] == "CE", "oi"].sum()
        pe_oi = chain.loc[chain["option_type"] == "PE", "oi"].sum()
        pcr = float(pe_oi / ce_oi) if ce_oi else NAN
    t_years = (datetime.combine(dd.expiry, EXPIRY_CLOSE, tzinfo=t.tzinfo) - t).total_seconds() / (365 * 86400)
    g = bs_greeks(spot, strike, iv, t_years, option_type)
    f = {
        "is_ce": 1.0 if option_type == "CE" else 0.0,
        "strike_offset": float(offset),
        "premium": premium,
        "premium_rel_atm": premium / atm_prem if atm_prem and not math.isnan(atm_prem) else NAN,
        "prem_ret_5": _ratio(premium, back(5, 0)),
        "prem_ret_15": _ratio(premium, back(15, 0)),
        "iv": iv,
        "iv_chg_5": iv - back(5, 1),
        "iv_chg_15": iv - back(15, 1),
        "oi": oi,
        "oi_chg_15": _ratio(oi, back(15, 2)),
        "pcr": pcr,
        "strike_dist": strike / spot - 1.0,
        "delta": g["delta"],
        "theta_per_day": g["theta_per_day"],
        "vega_per_pct": g["vega_per_pct"],
        "theta_over_premium": g["theta_per_day"] / premium if premium and not math.isnan(premium) else NAN,
        "days_to_expiry": float((dd.expiry - dd.day).days),
        "is_expiry_day": 1.0 if dd.expiry == dd.day else 0.0,
        "affordability": premium * dd.lot_size / (dd.equity * dd.risk_pct / 100.0),
    }
    return {k: float(f[k]) for k in CONTRACT_FEATURES}


def candidate_features(dd: DayData, t: datetime, strike: float, option_type: str, offset: int,
                       index_part: dict[str, float] | None = None) -> dict[str, float]:
    base = index_part if index_part is not None else index_features(dd, t)
    return {**base, **contract_features(dd, t, strike, option_type, offset)}
