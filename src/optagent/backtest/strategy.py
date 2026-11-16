"""Strategy interface and the opening-range-breakout (ORB) baseline.

A strategy sees only what was known at the close of minute `ts` and returns a Signal or None.
The engine decides whether the signal can be traded (sizing, limits, contract availability).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Protocol

import pandas as pd

from optagent.dhan.parse import CANDLE_COLUMNS

SESSION_OPEN = time(9, 15)


@dataclass(frozen=True)
class Signal:
    option_type: str          # "CE" or "PE"
    offset: int               # strikes from ATM (0 = ATM, +1 = next higher strike)
    reason: str
    score: float = 1.0
    expected_return_pct: float | None = None


@dataclass
class MinuteContext:
    underlying: str
    ts: datetime
    index_bars: pd.DataFrame  # today's 1-minute index bars up to and including ts
    chain: pd.DataFrame       # contract bars at exactly ts (strike, option_type, close, ...)

    @property
    def spot(self) -> float:
        return float(self.index_bars["close"].iloc[-1])

    @property
    def atm_strike(self) -> float | None:
        if self.chain.empty:
            return None
        strikes = self.chain["strike"].unique()
        return float(min(strikes, key=lambda k: abs(k - self.spot)))

    def bars(self, minutes: int) -> pd.DataFrame:
        """Today's index bars at `minutes` resolution, completed bars only (last minute <= ts)."""
        if minutes == 1:
            return self.index_bars
        day = self.ts.date()
        origin = pd.Timestamp(datetime.combine(day, SESSION_OPEN)).tz_localize(self.ts.tzinfo)
        out = (self.index_bars.set_index("ts")
               .resample(f"{minutes}min", origin=origin, label="left", closed="left")
               .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "oi": "last"})
               .dropna(subset=["open"])
               .reset_index())
        complete = out["ts"] + pd.Timedelta(minutes=minutes - 1) <= self.ts
        return out.loc[complete, CANDLE_COLUMNS].reset_index(drop=True)


class Strategy(Protocol):
    name: str

    def signal(self, ctx: MinuteContext) -> Signal | None: ...


@dataclass
class _OrbDay:
    day: date
    fired: set[str] = field(default_factory=set)


class OpeningRangeBreakout:
    """Buy ATM CE when the index closes above the opening range high, PE below its low.

    Opening range = high/low of the first `range_minutes` 1-minute bars. One signal per direction per day.
    """

    name = "orb"

    def __init__(self, range_minutes: int = 15):
        self.range_minutes = range_minutes
        self._state: dict[str, _OrbDay] = {}

    def signal(self, ctx: MinuteContext) -> Signal | None:
        day = ctx.ts.date()
        state = self._state.get(ctx.underlying)
        if state is None or state.day != day:
            state = self._state[ctx.underlying] = _OrbDay(day)
        range_end = datetime.combine(day, SESSION_OPEN, tzinfo=ctx.ts.tzinfo) + timedelta(minutes=self.range_minutes)
        if ctx.ts < range_end:
            return None
        opening = ctx.index_bars[ctx.index_bars["ts"] < range_end]
        if len(opening) < self.range_minutes:
            return None  # incomplete opening range (missing bars): no trade today from this rule
        high, low, close = float(opening["high"].max()), float(opening["low"].min()), ctx.spot
        if close > high and "CE" not in state.fired:
            state.fired.add("CE")
            return Signal("CE", 0, "ORB up")
        if close < low and "PE" not in state.fired:
            state.fired.add("PE")
            return Signal("PE", 0, "ORB down")
        return None
