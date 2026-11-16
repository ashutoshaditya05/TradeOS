"""Price-action features, one row per minute of the day, strictly causal.

Indicators are warmed up on the previous day's bars. Higher timeframes (5 and 15 minutes) only ever use
bars whose last minute has already closed. A row for minute t depends only on bars at or before t.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

SESSION_START_MIN = 9 * 60 + 15
OR_LAST_MIN = 14  # opening range = minutes 0..14 (09:15..09:29)

PA_COLUMNS = [
    "ret_1", "ret_3", "ret_5", "ret_15", "ret_30", "atr14_pct", "rv_15", "rsi14", "macd_pct", "macd_sig_pct",
    "macd_hist_pct", "ema9_dist", "ema20_dist", "ema50_dist", "ema20_slope5", "bb_pctb", "bb_width", "adx14",
    "body_share", "upper_wick", "lower_wick", "consec_bull", "consec_bear", "dist_open", "or_high_dist",
    "or_low_dist", "prev_high_dist", "prev_low_dist", "prev_close_dist", "round50_dist", "round100_dist",
    "round500_dist", "range_pos", "vix_level", "vix_chg_open", "vix_chg_15", "minute_of_day", "weekday",
    "m5_ret1", "m5_rsi14", "m5_ema20_dist", "m5_atr14_pct", "m15_ret1", "m15_rsi14", "m15_ema20_dist",
    "m15_atr14_pct",
]


# ---- causal indicator primitives (NumPy, recursive) ----------------------------------------------

def ema(x: np.ndarray, n: int) -> np.ndarray:
    out = np.empty(len(x))
    a = 2.0 / (n + 1)
    for i, v in enumerate(x):
        out[i] = v if i == 0 else a * v + (1 - a) * out[i - 1]
    return out


def rma(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder's smoothing, seeded with the simple mean of the first n values."""
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    out[n - 1] = np.mean(x[:n])
    for i in range(n, len(x)):
        out[i] = (out[i - 1] * (n - 1) + x[i]) / n
    return out


def rsi(close: np.ndarray, n: int = 14) -> np.ndarray:
    d = np.diff(close, prepend=np.nan)
    gain, loss = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0)
    g, l = rma(gain[1:], n), rma(loss[1:], n)
    out = np.full(len(close), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = g / l
        out[1:] = np.where(l == 0, 100.0, 100.0 - 100.0 / (1.0 + rs))
    return out


def true_range(h, l, c) -> np.ndarray:
    prev = np.concatenate([[np.nan], c[:-1]])
    return np.nanmax(np.vstack([h - l, np.abs(h - prev), np.abs(l - prev)]), axis=0)


def atr(h, l, c, n: int = 14) -> np.ndarray:
    return rma(true_range(h, l, c), n)


def adx(h, l, c, n: int = 14) -> np.ndarray:
    up, down = np.diff(h, prepend=np.nan), -np.diff(l, prepend=np.nan)
    pdm = np.where((up > down) & (up > 0), up, 0.0)
    ndm = np.where((down > up) & (down > 0), down, 0.0)
    tr = true_range(h, l, c)
    atr_, p, m = rma(tr[1:], n), rma(pdm[1:], n), rma(ndm[1:], n)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi, ndi = 100 * p / atr_, 100 * m / atr_
        dx = 100 * np.abs(pdi - ndi) / (pdi + ndi)
    out = np.full(len(c), np.nan)
    valid = ~np.isnan(dx)
    if valid.sum() >= n:
        first = np.flatnonzero(valid)[0]
        sm = rma(np.nan_to_num(dx[first:]), n)
        out[1 + first:] = sm
    return out


def _rolling(x: np.ndarray, n: int):
    s = pd.Series(x)
    return s.rolling(n).mean().to_numpy(), s.rolling(n).std(ddof=0).to_numpy()


def _ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / b - 1.0


# ---- higher timeframes ---------------------------------------------------------------------------

def _minute_index(ts: pd.Series) -> np.ndarray:
    return ((ts.dt.hour * 60 + ts.dt.minute) - SESSION_START_MIN).to_numpy()


def htf_bars(bars: pd.DataFrame, minutes: int, complete_only: bool = True) -> pd.DataFrame:
    """Aggregate one day's 1-minute bars into `minutes` bars (labelled by period number).

    A period counts as complete only when its last minute is present in `bars`.
    """
    m = _minute_index(bars["ts"])
    period = m // minutes
    df = pd.DataFrame({"p": period, "m": m, "open": bars["open"].to_numpy(), "high": bars["high"].to_numpy(),
                       "low": bars["low"].to_numpy(), "close": bars["close"].to_numpy()})
    agg = df.groupby("p").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                              close=("close", "last"), last_m=("m", "max")).reset_index()
    if complete_only:
        agg = agg[agg["last_m"] == agg["p"] * minutes + minutes - 1]
    return agg.reset_index(drop=True)


def _htf_features(day: pd.DataFrame, prev: pd.DataFrame | None, minutes: int) -> pd.DataFrame:
    """ret1, rsi14, ema20 level, atr14 of the latest COMPLETED `minutes` bar, mapped to every minute."""
    parts = []
    if prev is not None and not prev.empty:
        parts.append(htf_bars(prev, minutes).assign(day=0))
    today = htf_bars(day, minutes).assign(day=1)
    parts.append(today)
    s = pd.concat(parts, ignore_index=True)
    c, h, l = s["close"].to_numpy(float), s["high"].to_numpy(float), s["low"].to_numpy(float)
    feats = pd.DataFrame({"ret1": _ratio(c, np.concatenate([[np.nan], c[:-1]])), "rsi": rsi(c, 14),
                          "ema20": ema(c, 20) if len(c) else c, "atr": atr(h, l, c, 14) if len(c) else c})
    n_prev = len(s) - len(today)
    m = _minute_index(day["ts"])
    latest = (m + 1) // minutes - 1  # latest completed period of today at minute m (-1 = none today)
    # last complete period <= latest (later periods in a whole-day run are never looked at)
    pos = n_prev + np.searchsorted(today["p"].to_numpy(), latest, side="right") - 1
    valid = pos >= 0
    out = pd.DataFrame(np.nan, index=range(len(day)), columns=feats.columns)
    out.loc[valid, :] = feats.iloc[pos[valid]].to_numpy()
    return out


# ---- the matrix ------------------------------------------------------------------------------------

def price_action_matrix(day_bars: pd.DataFrame, prev_bars: pd.DataFrame | None,
                        vix_bars: pd.DataFrame | None) -> pd.DataFrame:
    day = day_bars.sort_values("ts").reset_index(drop=True)
    prev = prev_bars.sort_values("ts").reset_index(drop=True) if prev_bars is not None and len(prev_bars) else None
    n = len(day)
    o, h, l, c = (day[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    # warm-up series = previous day + today
    if prev is not None:
        wc = np.concatenate([prev["close"].to_numpy(float), c])
        wh = np.concatenate([prev["high"].to_numpy(float), h])
        wl = np.concatenate([prev["low"].to_numpy(float), l])
    else:
        wc, wh, wl = c, h, l
    k0 = len(wc) - n
    f: dict[str, np.ndarray] = {}
    for k in (1, 3, 5, 15, 30):
        r = np.full(n, np.nan)
        if n > k:
            r[k:] = c[k:] / c[:-k] - 1.0
        f[f"ret_{k}"] = r
    a14 = atr(wh, wl, wc, 14)[k0:]
    f["atr14_pct"] = a14 / c
    logret = np.diff(np.log(c), prepend=np.nan)
    f["rv_15"] = pd.Series(logret).rolling(15).std(ddof=1).to_numpy() * math.sqrt(375)
    f["rsi14"] = rsi(wc, 14)[k0:]
    e12, e26 = ema(wc, 12), ema(wc, 26)
    macd = e12 - e26
    sig = ema(macd, 9)
    f["macd_pct"], f["macd_sig_pct"], f["macd_hist_pct"] = (macd[k0:] / c, sig[k0:] / c, (macd - sig)[k0:] / c)
    e9, e20, e50 = ema(wc, 9)[k0:], ema(wc, 20), ema(wc, 50)[k0:]
    f["ema9_dist"], f["ema20_dist"], f["ema50_dist"] = _ratio(c, e9), _ratio(c, e20[k0:]), _ratio(c, e50)
    e20_lag = np.concatenate([np.full(5, np.nan), e20[:-5]])
    f["ema20_slope5"] = _ratio(e20, e20_lag)[k0:]
    mean20, std20 = _rolling(wc, 20)
    with np.errstate(divide="ignore", invalid="ignore"):
        f["bb_pctb"] = ((wc - (mean20 - 2 * std20)) / (4 * std20))[k0:]
        f["bb_width"] = (4 * std20 / mean20)[k0:]
    f["adx14"] = adx(wh, wl, wc, 14)[k0:]
    rng = h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        f["body_share"] = np.where(rng > 0, np.abs(c - o) / rng, 0.0)
        f["upper_wick"] = np.where(rng > 0, (h - np.maximum(o, c)) / rng, 0.0)
        f["lower_wick"] = np.where(rng > 0, (np.minimum(o, c) - l) / rng, 0.0)
    bull, bear = np.zeros(n), np.zeros(n)
    for i in range(n):
        bull[i] = (bull[i - 1] + 1 if i else 1) if c[i] > o[i] else 0
        bear[i] = (bear[i - 1] + 1 if i else 1) if c[i] < o[i] else 0
    f["consec_bull"], f["consec_bear"] = bull, bear
    f["dist_open"] = _ratio(c, np.full(n, o[0]))
    m = _minute_index(day["ts"])
    or_ready = m >= OR_LAST_MIN
    or_n = int(np.sum(m <= OR_LAST_MIN))
    or_h = h[:or_n].max() if or_n else np.nan
    or_l = l[:or_n].min() if or_n else np.nan
    f["or_high_dist"] = np.where(or_ready, _ratio(c, np.full(n, or_h)), np.nan)
    f["or_low_dist"] = np.where(or_ready, _ratio(c, np.full(n, or_l)), np.nan)
    if prev is not None:
        ph, pl, pc = prev["high"].max(), prev["low"].min(), prev["close"].iloc[-1]
    else:
        ph = pl = pc = np.nan
    f["prev_high_dist"], f["prev_low_dist"], f["prev_close_dist"] = (_ratio(c, np.full(n, ph)), _ratio(c, np.full(n, pl)),
                                                                     _ratio(c, np.full(n, pc)))
    for step in (50, 100, 500):
        f[f"round{step}_dist"] = (c - np.round(c / step) * step) / c
    hi, lo = np.maximum.accumulate(h), np.minimum.accumulate(l)
    with np.errstate(divide="ignore", invalid="ignore"):
        f["range_pos"] = np.where(hi > lo, (c - lo) / (hi - lo), np.nan)
    f["vix_level"] = f["vix_chg_open"] = f["vix_chg_15"] = np.full(n, np.nan)
    if vix_bars is not None and len(vix_bars):
        v = vix_bars.sort_values("ts")
        vts, vc = v["ts"].to_numpy(), v["close"].to_numpy(float)
        j = np.searchsorted(vts, day["ts"].to_numpy(), side="right") - 1
        ok = j >= 0
        lvl = np.where(ok, vc[np.clip(j, 0, None)], np.nan)
        f["vix_level"] = lvl
        f["vix_chg_open"] = np.where(ok, lvl / v["open"].to_numpy(float)[0] - 1.0, np.nan)
        j15 = j - 15
        f["vix_chg_15"] = np.where(j15 >= 0, lvl / vc[np.clip(j15, 0, None)] - 1.0, np.nan)
    f["minute_of_day"] = (m + SESSION_START_MIN).astype(float)
    f["weekday"] = np.full(n, float(day["ts"].iloc[0].weekday()))
    for minutes, tag in ((5, "m5"), (15, "m15")):
        hf = _htf_features(day, prev, minutes)
        f[f"{tag}_ret1"], f[f"{tag}_rsi14"] = hf["ret1"].to_numpy(float), hf["rsi"].to_numpy(float)
        f[f"{tag}_ema20_dist"] = _ratio(c, hf["ema20"].to_numpy(float))
        f[f"{tag}_atr14_pct"] = hf["atr"].to_numpy(float) / c
    return pd.DataFrame({k: np.asarray(f[k], dtype=float) for k in PA_COLUMNS})
