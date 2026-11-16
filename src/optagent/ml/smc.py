"""Smart Money Concepts as causal, measurable state.

SMCState is fed one finished candle at a time and never looks ahead:
  - swings: fractal highs/lows confirmed k bars later (usable only from the confirming bar)
  - structure: break of structure (BOS) when a close crosses the last unbroken swing;
               change of character (CHoCH) = the first BOS against the prevailing trend
  - order blocks: last opposite candle before a displacement candle (body >= 1.5 x ATR); mitigated on revisit
  - fair value gaps: 3-candle gaps; removed once fully filled
  - liquidity sweeps: a wick through a level (equal highs/lows, previous-day and opening-range high/low)
                      followed by a close back on the other side within 3 bars
  - premium/discount: position of price inside the last swing range
smc_matrix turns that into one feature row per minute, on 1-minute and completed 5-minute bars.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from optagent.ml.pa_features import _minute_index, atr, htf_bars

NAN = float("nan")
SMC_FIELDS = ["swing_high_dist", "swing_low_dist", "bos_dir", "bos_age", "choch_dir", "choch_age", "bull_ob_dist",
              "bear_ob_dist", "in_ob", "bull_fvg_dist", "bull_fvg_size", "bear_fvg_dist", "bear_fvg_size",
              "fvg_filled", "sweep_dir", "sweep_age", "pd_pos"]
SMC_COLUMNS = [f"{tf}_{f}" for tf in ("m1", "m5") for f in SMC_FIELDS]
OR_LAST_MIN = 14
RECENT_FILL_BARS = 5


class SMCState:
    def __init__(self, k: int = 2, eq_tol: float = 0.0003, displacement: float = 1.5, sweep_bars: int = 3,
                 ob_lookback: int = 10, max_zones: int = 20):
        self.k, self.eq_tol, self.displacement = k, eq_tol, displacement
        self.sweep_bars, self.ob_lookback, self.max_zones = sweep_bars, ob_lookback, max_zones
        self.o: list[float] = []
        self.h: list[float] = []
        self.l: list[float] = []
        self.c: list[float] = []
        self.i = -1
        self.sh = self.sl = NAN
        self.sh_broken = self.sl_broken = True
        self.prev_swing_highs: list[float] = []
        self.prev_swing_lows: list[float] = []
        self.trend = 0
        self.bos_dir, self.bos_idx = 0, None
        self.choch_dir, self.choch_idx = 0, None
        self.bull_obs: list[tuple[float, float, int]] = []
        self.bear_obs: list[tuple[float, float, int]] = []
        self.bull_fvgs: list[tuple[float, float, int]] = []
        self.bear_fvgs: list[tuple[float, float, int]] = []
        self.fvg_filled_dir, self.fvg_filled_idx = 0, None
        self.levels: list[dict] = []
        self.sweep_dir, self.sweep_idx = 0, None

    def add_level(self, price: float, kind: str) -> None:
        if price == price:  # not NaN
            self.levels.append({"price": float(price), "kind": kind, "pierced": None, "done": False})

    def _confirm_swings(self) -> None:
        j, k = self.i - self.k, self.k
        if j < k:
            return
        H, L = self.h, self.l
        left_h, right_h = H[j - k:j], H[j + 1:j + k + 1]
        if H[j] > max(left_h) and H[j] >= max(right_h):
            for prev in self.prev_swing_highs[-5:]:
                if abs(H[j] - prev) / prev <= self.eq_tol:
                    self.add_level(max(H[j], prev), "high")  # equal highs: resting buy stops
            self.prev_swing_highs.append(H[j])
            self.sh, self.sh_broken = H[j], False
        left_l, right_l = L[j - k:j], L[j + 1:j + k + 1]
        if L[j] < min(left_l) and L[j] <= min(right_l):
            for prev in self.prev_swing_lows[-5:]:
                if abs(L[j] - prev) / prev <= self.eq_tol:
                    self.add_level(min(L[j], prev), "low")
            self.prev_swing_lows.append(L[j])
            self.sl, self.sl_broken = L[j], False

    def _structure(self, c: float) -> None:
        event = 0
        if not self.sh_broken and c > self.sh:
            self.sh_broken, event = True, 1
        elif not self.sl_broken and c < self.sl:
            self.sl_broken, event = True, -1
        if event:
            if self.trend != 0 and event != self.trend:
                self.choch_dir, self.choch_idx = event, self.i
            self.trend = event
            self.bos_dir, self.bos_idx = event, self.i

    def _order_blocks(self, o, h, l, c, atr_now) -> int:
        i = self.i
        in_ob = 0
        for top, bottom, idx in self.bull_obs:
            if idx < i and l <= top:
                in_ob = 1
        for top, bottom, idx in self.bear_obs:
            if idx < i and h >= bottom:
                in_ob = -1
        self.bull_obs = [z for z in self.bull_obs if not (z[2] < i and l <= z[0])]
        self.bear_obs = [z for z in self.bear_obs if not (z[2] < i and h >= z[1])]
        body = c - o
        if atr_now == atr_now and atr_now > 0 and abs(body) >= self.displacement * atr_now:
            want_bear = body > 0  # bullish displacement -> last bearish candle is the bullish order block
            for j in range(i - 1, max(-1, i - 1 - self.ob_lookback), -1):
                if (self.c[j] < self.o[j]) if want_bear else (self.c[j] > self.o[j]):
                    zone = (self.h[j], self.l[j], i)
                    (self.bull_obs if body > 0 else self.bear_obs).append(zone)
                    break
        self.bull_obs, self.bear_obs = self.bull_obs[-self.max_zones:], self.bear_obs[-self.max_zones:]
        return in_ob

    def _fvgs(self, h, l) -> None:
        i = self.i
        kept = []
        for top, bottom, idx in self.bull_fvgs:
            if idx < i and l <= bottom:
                self.fvg_filled_dir, self.fvg_filled_idx = 1, i
            else:
                kept.append((top, bottom, idx))
        self.bull_fvgs = kept
        kept = []
        for top, bottom, idx in self.bear_fvgs:
            if idx < i and h >= top:
                self.fvg_filled_dir, self.fvg_filled_idx = -1, i
            else:
                kept.append((top, bottom, idx))
        self.bear_fvgs = kept
        if i >= 2:
            if l > self.h[i - 2]:
                self.bull_fvgs.append((l, self.h[i - 2], i))
            if h < self.l[i - 2]:
                self.bear_fvgs.append((self.l[i - 2], h, i))
        self.bull_fvgs, self.bear_fvgs = self.bull_fvgs[-self.max_zones:], self.bear_fvgs[-self.max_zones:]

    def _sweeps(self, h, l, c) -> None:
        for lv in self.levels:
            if lv["done"]:
                continue
            p = lv["price"]
            if lv["kind"] == "high":
                if lv["pierced"] is None and h > p:
                    lv["pierced"] = self.i
                if lv["pierced"] is not None:
                    if c < p:
                        self.sweep_dir, self.sweep_idx, lv["done"] = -1, self.i, True
                    elif self.i - lv["pierced"] >= self.sweep_bars:
                        lv["done"] = True  # accepted above: a breakout, not a sweep
            else:
                if lv["pierced"] is None and l < p:
                    lv["pierced"] = self.i
                if lv["pierced"] is not None:
                    if c > p:
                        self.sweep_dir, self.sweep_idx, lv["done"] = 1, self.i, True
                    elif self.i - lv["pierced"] >= self.sweep_bars:
                        lv["done"] = True

    def step(self, o: float, h: float, l: float, c: float, atr_now: float) -> dict:
        self.o.append(o), self.h.append(h), self.l.append(l), self.c.append(c)
        self.i += 1
        self._confirm_swings()
        self._structure(c)
        in_ob = self._order_blocks(o, h, l, c, atr_now)
        self._fvgs(h, l)
        self._sweeps(h, l, c)
        below_ob = [z for z in self.bull_obs if z[0] <= c]
        above_ob = [z for z in self.bear_obs if z[1] >= c]
        below_fvg = [z for z in self.bull_fvgs if z[0] <= c]
        above_fvg = [z for z in self.bear_fvgs if z[1] >= c]
        return {
            "i": self.i, "sh": self.sh, "sl": self.sl, "bos_dir": self.bos_dir, "bos_idx": self.bos_idx,
            "choch_dir": self.choch_dir, "choch_idx": self.choch_idx,
            "bull_ob": max(below_ob, key=lambda z: z[0])[:2] if below_ob else None,
            "bear_ob": min(above_ob, key=lambda z: z[1])[:2] if above_ob else None, "in_ob": in_ob,
            "bull_fvg": max(below_fvg, key=lambda z: z[0])[:2] if below_fvg else None,
            "bear_fvg": min(above_fvg, key=lambda z: z[1])[:2] if above_fvg else None,
            "fvg_filled_dir": self.fvg_filled_dir, "fvg_filled_idx": self.fvg_filled_idx,
            "sweep_dir": self.sweep_dir, "sweep_idx": self.sweep_idx,
        }


def _features(snap: dict, c: float, now_idx: int, bar_minutes: int) -> list[float]:
    def age(idx):
        return float((now_idx - idx) * bar_minutes) if idx is not None else NAN

    def dist(level):
        return c / level - 1.0 if level == level and level else NAN

    sh, sl = snap["sh"], snap["sl"]
    bull_ob, bear_ob, bull_fvg, bear_fvg = snap["bull_ob"], snap["bear_ob"], snap["bull_fvg"], snap["bear_fvg"]
    filled_recent = (snap["fvg_filled_idx"] is not None and now_idx - snap["fvg_filled_idx"] < RECENT_FILL_BARS)
    return [
        dist(sh), dist(sl), float(snap["bos_dir"]), age(snap["bos_idx"]), float(snap["choch_dir"]),
        age(snap["choch_idx"]), dist(bull_ob[0]) if bull_ob else NAN, dist(bear_ob[1]) if bear_ob else NAN,
        float(snap["in_ob"]), dist(bull_fvg[0]) if bull_fvg else NAN,
        (bull_fvg[0] - bull_fvg[1]) / c if bull_fvg else NAN, dist(bear_fvg[1]) if bear_fvg else NAN,
        (bear_fvg[0] - bear_fvg[1]) / c if bear_fvg else NAN, float(snap["fvg_filled_dir"]) if filled_recent else 0.0,
        float(snap["sweep_dir"]), age(snap["sweep_idx"]),
        (c - sl) / (sh - sl) if sh == sh and sl == sl and sh > sl else NAN,
    ]


def smc_matrix(day_bars: pd.DataFrame, prev_bars: pd.DataFrame | None) -> pd.DataFrame:
    day = day_bars.sort_values("ts").reset_index(drop=True)
    prev = prev_bars.sort_values("ts").reset_index(drop=True) if prev_bars is not None and len(prev_bars) else None
    n = len(day)
    c_day = day["close"].to_numpy(float)
    m_day = _minute_index(day["ts"])
    out = np.full((n, len(SMC_COLUMNS)), np.nan)
    width = len(SMC_FIELDS)

    # ---- 1-minute ----
    frames = [prev, day] if prev is not None else [day]
    w = pd.concat(frames, ignore_index=True)
    wo, wh, wl, wc = (w[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    watr = atr(wh, wl, wc, 14)
    k0 = len(w) - n
    st = SMCState()
    prev_hi = prev["high"].max() if prev is not None else NAN
    prev_lo = prev["low"].min() if prev is not None else NAN
    for i in range(len(w)):
        if i == k0:  # today starts: yesterday's extremes are liquidity
            st.add_level(prev_hi, "high"), st.add_level(prev_lo, "low")
        snap = st.step(wo[i], wh[i], wl[i], wc[i], watr[i])
        if i >= k0:
            t = i - k0
            out[t, :width] = _features(snap, c_day[t], i, 1)
            if m_day[t] == OR_LAST_MIN:  # opening range complete after the 09:29 bar
                or_n = t + 1
                st.add_level(day["high"].to_numpy(float)[:or_n].max(), "high")
                st.add_level(day["low"].to_numpy(float)[:or_n].min(), "low")

    # ---- 5-minute (completed bars only) ----
    parts = []
    if prev is not None:
        parts.append(htf_bars(prev, 5))
    today5 = htf_bars(day, 5)
    parts.append(today5)
    s5 = pd.concat(parts, ignore_index=True)
    n_prev5 = len(s5) - len(today5)
    a5 = atr(s5["high"].to_numpy(float), s5["low"].to_numpy(float), s5["close"].to_numpy(float), 14) if len(s5) else []
    st5 = SMCState()
    snaps5 = []
    for j in range(len(s5)):
        if j == n_prev5:
            st5.add_level(prev_hi, "high"), st5.add_level(prev_lo, "low")
        r = s5.iloc[j]
        snaps5.append(st5.step(r["open"], r["high"], r["low"], r["close"], a5[j]))
        if j >= n_prev5 and int(r["p"]) == OR_LAST_MIN // 5:  # period 2 = 09:25..09:29 completes the OR
            or_bars = day[m_day <= OR_LAST_MIN]
            st5.add_level(or_bars["high"].max(), "high"), st5.add_level(or_bars["low"].min(), "low")
    latest = (m_day + 1) // 5 - 1
    pos = n_prev5 + np.searchsorted(today5["p"].to_numpy(), latest, side="right") - 1
    for t in range(n):
        if pos[t] >= 0:
            out[t, width:] = _features(snaps5[pos[t]], c_day[t], pos[t], 5)
    return pd.DataFrame(out, columns=SMC_COLUMNS)
