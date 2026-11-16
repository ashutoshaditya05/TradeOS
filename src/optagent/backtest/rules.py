"""Position sizing and the fixed exit rules (spec Section 7)."""

from __future__ import annotations

import math

from optagent.config import RiskConfig


def size_position(equity: float, entry_price: float, lot_size: int, risk: RiskConfig) -> int:
    """Lots such that hitting the stop loses at most max_risk_per_trade_pct of equity. 0 means skip."""
    risk_budget = equity * risk.max_risk_per_trade_pct / 100
    risk_per_lot = entry_price * risk.stop_loss_pct / 100 * lot_size
    if risk_per_lot <= 0:
        return 0
    return math.floor(risk_budget / risk_per_lot)


def risk_per_lot(fill: float, lot_size: int, risk: RiskConfig, costs: "CostConfig", exchange: str) -> float:
    """Rupees lost per lot if the stop is hit: price drop to the slipped stop exit plus round-trip charges."""
    from optagent.backtest.costs import apply_slippage, trade_costs

    stop = fill - risk.stop_points if risk.exit_mode == "points" else fill * (1 - risk.stop_loss_pct / 100)
    exit_price = apply_slippage(costs, max(stop, 0.05), "SELL")
    return (fill - exit_price) * lot_size + trade_costs(costs, exchange, fill, exit_price, lot_size).total


def size_for_risk(budget: float, fill: float, lot_size: int, risk: RiskConfig, costs: "CostConfig",
                  exchange: str) -> int:
    """Whole lots whose at-stop loss (incl. exit slippage and charges) fits in `budget`. 0 means skip."""
    per_lot = risk_per_lot(fill, lot_size, risk, costs, exchange)
    return math.floor(budget / per_lot) if per_lot > 0 and budget > 0 else 0


# ---- exits ----------------------------------------------------------------------------------

from dataclasses import dataclass  # noqa: E402
from datetime import datetime, timedelta  # noqa: E402

from optagent.backtest.costs import apply_slippage  # noqa: E402
from optagent.config import CostConfig  # noqa: E402


@dataclass(frozen=True)
class Exit:
    ts: datetime
    price: float  # already includes sell slippage
    reason: str   # STOP, TRAIL, TARGET, TIME, SQUARE_OFF, SQUARE_OFF_STALE, DAILY_LOSS, DATA_GAP


class PositionManager:
    """Manages one long option position bar by bar, worst case first within each bar."""

    def __init__(self, entry_ts: datetime, entry_price: float, risk: RiskConfig, costs: CostConfig):
        self.entry_ts = entry_ts
        self.entry = entry_price
        self._risk = risk
        self._costs = costs
        self._points = risk.exit_mode == "points"
        if self._points:
            self._d = risk.stop_points
        else:
            self._d = entry_price * risk.stop_loss_pct / 100  # initial risk per unit, in rupees
        self.stop = entry_price - self._d
        self.peak = entry_price
        self.last_close = entry_price

    def _exit(self, ts: datetime, raw_price: float, reason: str) -> Exit:
        return Exit(ts, apply_slippage(self._costs, raw_price, "SELL"), reason)

    def on_bar(self, ts: datetime, o: float, h: float, l: float, c: float) -> Exit | None:
        if ts.time() >= self._risk.square_off_at:
            return self._exit(ts, o, "SQUARE_OFF")
        stop_reason = "STOP" if self.stop < self.entry else "TRAIL"
        if o <= self.stop:
            return self._exit(ts, o, stop_reason)
        if l <= self.stop:
            return self._exit(ts, self.stop, stop_reason)
        # Only now may this bar's high move the stop; the new stop applies from the next bar.
        self.peak = max(self.peak, h)
        if self._points:
            if self.peak >= self.entry + self._risk.lock_trigger_points:
                self.stop = max(self.stop, self.entry + self._risk.lock_points, self.peak - self._risk.trail_points)
        elif self.peak >= self.entry + self._d:
            self.stop = max(self.stop, self.entry, self.peak - self._d)
        if self._risk.take_profit_pct > 0:
            target = self.entry * (1 + self._risk.take_profit_pct / 100)
            if h >= target:
                return self._exit(ts, target, "TARGET")
        if ts - self.entry_ts >= timedelta(minutes=self._risk.holding_minutes):
            return self._exit(ts, c, "TIME")
        self.last_close = c
        return None

    def force_exit(self, ts: datetime, price: float, reason: str) -> Exit:
        return self._exit(ts, price, reason)
