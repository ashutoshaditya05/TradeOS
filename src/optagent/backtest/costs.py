"""Indian F&O option-buying costs and slippage. All config percentages are percent (0.15 = 0.15%)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from optagent.config import CostConfig

TICK = 0.05


@dataclass(frozen=True)
class Costs:
    brokerage: float
    stt: float
    exchange_txn: float
    sebi: float
    stamp: float
    gst: float
    total: float


def stt_rate(cfg: CostConfig, on: date | None) -> float:
    """STT % on sell premium: today's rate, or the rate in force on `on` in historical mode."""
    if cfg.cost_mode != "historical" or on is None:
        return cfg.stt_sell_pct
    rate = cfg.stt_history[0][1]
    for effective, r in cfg.stt_history:
        if effective <= on:
            rate = r
    return rate


def trade_costs(cfg: CostConfig, exchange: str, entry_price: float, exit_price: float, qty: int,
                on: date | None = None) -> Costs:
    """Charges for one buy order plus one sell order."""
    buy = entry_price * qty
    sell = exit_price * qty
    brokerage = 2 * cfg.brokerage_per_order
    stt = sell * stt_rate(cfg, on) / 100
    exchange_txn = (buy + sell) * cfg.exchange_txn_pct[exchange] / 100
    sebi = (buy + sell) * cfg.sebi_fee_pct / 100
    stamp = buy * cfg.stamp_duty_buy_pct / 100
    gst = cfg.gst_pct / 100 * (brokerage + exchange_txn + sebi)
    return Costs(brokerage, stt, exchange_txn, sebi, stamp, gst,
                 brokerage + stt + exchange_txn + sebi + stamp + gst)


def apply_slippage(cfg: CostConfig, price: float, side: str) -> float:
    """Worse fill than the quoted price: pay more when buying, get less when selling."""
    slip = max(cfg.slippage_min, price * cfg.slippage_pct / 100)
    if side == "BUY":
        return price + slip
    if side == "SELL":
        return max(TICK, price - slip)
    raise ValueError(f"side must be BUY or SELL, got {side!r}")
