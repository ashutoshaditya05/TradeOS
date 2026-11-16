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
