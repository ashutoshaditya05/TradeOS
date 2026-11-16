"""Option-chain features and the exact 1-ITM strike's features, at each decision minute (causal).

Everything is read from DayData (Plan 3): quotes at t and earlier minutes only, IV computed by us from prices.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from optagent.ml.features import EXPIRY_CLOSE, DayData
from optagent.ml.greeks import bs_greeks
from optagent.ml.labels import atm_and_step

NAN = float("nan")
CHAIN_COLUMNS = ["pcr_oi", "pcr_chg_15", "ce_oi_chg_15_near", "pe_oi_chg_15_near", "call_wall_dist", "put_wall_dist",
                 "call_wall_oi_share", "put_wall_oi_share", "iv_skew", "iv_skew_chg_15", "straddle",
                 "straddle_chg_15", "chain_width"]
STRIKE_FIELDS = ["prem", "prem_ret_1", "prem_ret_5", "prem_ret_15", "iv", "iv_chg_5", "delta", "gamma", "theta_day",
                 "vega", "oi", "oi_chg_15", "stop_share", "theta_30_share", "days_to_expiry", "is_expiry_day"]
STRIKE_COLUMNS = [f"{side}_{f}" for side in ("ce", "pe") for f in STRIKE_FIELDS]
NEAR_STRIKES = 3
SKEW_STRIKES = 2


def _q(dd: DayData, strike: float, typ: str, t: datetime, field: int) -> float:
    return dd.quote.get((strike, typ, t), (NAN, NAN, NAN))[field]


def _ratio(a: float, b: float) -> float:
    return a / b - 1.0 if b and a == a and b == b else NAN


def _pcr(chain: pd.DataFrame | None) -> float:
    if chain is None or chain.empty:
        return NAN
    ce = chain.loc[chain["option_type"] == "CE", "oi"].sum()
    pe = chain.loc[chain["option_type"] == "PE", "oi"].sum()
    return float(pe / ce) if ce else NAN


def _atm(dd: DayData, t: datetime):
    chain = dd.chain_at.get(t)
    if chain is None or chain.empty or t not in dd.pos:
        return None, None, None
    atm, step = atm_and_step(list(chain["strike"]), dd.spot(t))
    return chain, atm, step


def chain_matrix(dd: DayData, decision_ts: list[datetime]) -> pd.DataFrame:
    rows = []
    for t in decision_ts:
        f = dict.fromkeys(CHAIN_COLUMNS, NAN)
        chain, atm, step = _atm(dd, t)
        if chain is not None and step:
            spot = dd.spot(t)
            back = t - timedelta(minutes=15)
            f["pcr_oi"] = _pcr(chain)
            f["pcr_chg_15"] = f["pcr_oi"] - _pcr(dd.chain_at.get(back))
            near = [atm + j * step for j in range(-NEAR_STRIKES, NEAR_STRIKES + 1)]
            for typ, key in (("CE", "ce_oi_chg_15_near"), ("PE", "pe_oi_chg_15_near")):
                now = sum(_q(dd, k, typ, t, 2) for k in near)
                before = sum(_q(dd, k, typ, back, 2) for k in near)
                f[key] = _ratio(now, before)
            ce = chain[chain["option_type"] == "CE"]
            pe = chain[chain["option_type"] == "PE"]
            above, below = ce[ce["strike"] >= spot], pe[pe["strike"] <= spot]
            if len(above) and ce["oi"].sum():
                wall = above.loc[above["oi"].idxmax()]
                f["call_wall_dist"], f["call_wall_oi_share"] = wall["strike"] / spot - 1.0, wall["oi"] / ce["oi"].sum()
            if len(below) and pe["oi"].sum():
                wall = below.loc[below["oi"].idxmax()]
                f["put_wall_dist"], f["put_wall_oi_share"] = wall["strike"] / spot - 1.0, wall["oi"] / pe["oi"].sum()
            put_k, call_k = atm - SKEW_STRIKES * step, atm + SKEW_STRIKES * step
            f["iv_skew"] = _q(dd, put_k, "PE", t, 1) - _q(dd, call_k, "CE", t, 1)
            f["iv_skew_chg_15"] = f["iv_skew"] - (_q(dd, put_k, "PE", back, 1) - _q(dd, call_k, "CE", back, 1))
            f["straddle"] = _q(dd, atm, "CE", t, 0) + _q(dd, atm, "PE", t, 0)
            f["straddle_chg_15"] = _ratio(f["straddle"], _q(dd, atm, "CE", back, 0) + _q(dd, atm, "PE", back, 0))
            strikes = sorted(chain["strike"].unique())
            f["chain_width"] = float(min(sum(k < atm for k in strikes), sum(k > atm for k in strikes)))
        rows.append(f)
    return pd.DataFrame(rows, columns=CHAIN_COLUMNS, dtype=float)


def strike_matrix(dd: DayData, decision_ts: list[datetime], stop_points: float) -> pd.DataFrame:
    rows = []
    for t in decision_ts:
        f = dict.fromkeys(STRIKE_COLUMNS, NAN)
        chain, atm, step = _atm(dd, t)
        if chain is not None and step:
            spot = dd.spot(t)
            t_years = (datetime.combine(dd.expiry, EXPIRY_CLOSE, tzinfo=t.tzinfo) - t).total_seconds() / (365 * 86400)
            for side, typ, k in (("ce", "CE", atm - step), ("pe", "PE", atm + step)):
                prem, iv, oi = dd.quote.get((k, typ, t), (NAN, NAN, NAN))
                g = bs_greeks(spot, k, iv, t_years, typ)
                for name, value in {
                    "prem": prem,
                    "prem_ret_1": _ratio(prem, _q(dd, k, typ, t - timedelta(minutes=1), 0)),
                    "prem_ret_5": _ratio(prem, _q(dd, k, typ, t - timedelta(minutes=5), 0)),
                    "prem_ret_15": _ratio(prem, _q(dd, k, typ, t - timedelta(minutes=15), 0)),
                    "iv": iv, "iv_chg_5": iv - _q(dd, k, typ, t - timedelta(minutes=5), 1),
                    "delta": g["delta"], "gamma": g["gamma"], "theta_day": g["theta_per_day"], "vega": g["vega_per_pct"],
                    "oi": oi, "oi_chg_15": _ratio(oi, _q(dd, k, typ, t - timedelta(minutes=15), 2)),
                    "stop_share": stop_points / prem if prem and prem == prem else NAN,
                    "theta_30_share": abs(g["theta_per_day"]) * 30 / 375 / prem if prem and prem == prem else NAN,
                    "days_to_expiry": float((dd.expiry - dd.day).days),
                    "is_expiry_day": 1.0 if dd.expiry == dd.day else 0.0,
                }.items():
                    f[f"{side}_{name}"] = value
        rows.append(f)
    return pd.DataFrame(rows, columns=STRIKE_COLUMNS, dtype=float)
