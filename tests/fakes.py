"""Test helpers: Dhan-shaped response builders and fakes."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime


def _side(spot: float, strike: float, kind: str) -> dict:
    intrinsic = max(spot - strike, 0.0) if kind == "ce" else max(strike - spot, 0.0)
    ltp = round(intrinsic + 50.0, 2)
    return {
        "last_price": ltp,
        "average_price": ltp,
        "oi": 100000 + int(strike) % 1000,
        "previous_oi": 90000,
        "previous_close_price": ltp - 1,
        "previous_volume": 5000,
        "volume": 12000,
        "implied_volatility": 12.5 if kind == "ce" else 13.5,
        "greeks": {"delta": 0.5 if kind == "ce" else -0.5, "theta": -10.0, "gamma": 0.001, "vega": 8.0},
        "top_bid_price": ltp - 0.5,
        "top_bid_quantity": 650,
        "top_ask_price": ltp + 0.5,
        "top_ask_quantity": 975,
        "security_id": int(strike) * 10 + (1 if kind == "ce" else 2),
    }


def make_chain(spot: float, strikes: Iterable[float], sides: str = "ce,pe") -> dict:
    kinds = [k.strip() for k in sides.split(",") if k.strip()]
    oc = {f"{float(k):.6f}": {kind: _side(spot, float(k), kind) for kind in kinds} for k in strikes}
    return {"status": "success", "data": {"last_price": spot, "oc": oc}}


def make_candles(times: list[datetime], start_price: float = 100.0, with_oi: bool = False) -> dict:
    n = len(times)
    closes = [start_price + i for i in range(n)]
    body = {
        "open": [c - 0.5 for c in closes],
        "high": [c + 1.0 for c in closes],
        "low": [c - 1.0 for c in closes],
        "close": closes,
        "volume": [1000 + i for i in range(n)],
        "timestamp": [int(t.timestamp()) for t in times],
    }
    if with_oi:
        body["open_interest"] = [50000 + i for i in range(n)]
    return body
