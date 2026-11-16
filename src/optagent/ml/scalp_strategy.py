"""Scalp strategy driven by saved walk-forward predictions (out-of-fold, so never in-sample).

Gate: direction = UP if P30(up) >= P30(down) else DOWN; trade when P30(direction) >= a and
P(profit) of that direction's 1-ITM option >= b. CE uses offset -1 (strike below spot), PE offset +1.
"""

from __future__ import annotations

import math

import pandas as pd

from optagent.backtest.strategy import MinuteContext, Signal


class ScalpStrategy:
    name = "scalp"

    def __init__(self, predictions: pd.DataFrame, a: float, b: float):
        p = predictions.copy()
        p["ts"] = pd.to_datetime(p["ts"]).dt.tz_convert("Asia/Kolkata")
        self._rows = {r.ts: r for r in p.itertuples(index=False)}
        self.a, self.b = a, b

    def signal(self, ctx: MinuteContext) -> Signal | None:
        r = self._rows.get(pd.Timestamp(ctx.ts).tz_convert("Asia/Kolkata"))
        if r is None:
            return None
        up = r.p30_up >= r.p30_down
        p_dir = r.p30_up if up else r.p30_down
        p_profit = r.p_profit_ce if up else r.p_profit_pe
        if any(isinstance(x, float) and math.isnan(x) for x in (p_dir, p_profit)):
            return None
        if p_dir < self.a or p_profit < self.b:
            return None
        direction = "up" if up else "down"
        return Signal("CE" if up else "PE", -1 if up else 1,
                      f"scalp {direction} p={p_dir:.2f} profit={p_profit:.2f}", score=float(p_profit))
