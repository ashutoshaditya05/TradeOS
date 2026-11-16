"""Black-Scholes greeks calculated from Dhan's historical IV (derived values, not observed data)."""

from __future__ import annotations

import math

NAN = float("nan")


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_greeks(spot: float, strike: float, iv_pct: float, t_years: float, option_type: str,
              r: float = 0.065, q: float = 0.013) -> dict[str, float]:
    """delta, theta per calendar day (rupees per unit), vega per 1 IV point. NaN when undefined."""
    keys = ("delta", "theta_per_day", "vega_per_pct")
    if not (iv_pct > 0 and t_years > 0 and spot > 0 and strike > 0):
        return dict.fromkeys(keys, NAN)
    s = iv_pct / 100.0
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r - q + 0.5 * s * s) * t_years) / (s * sqrt_t)
    d2 = d1 - s * sqrt_t
    disc_q, disc_r = math.exp(-q * t_years), math.exp(-r * t_years)
    common = -spot * disc_q * _pdf(d1) * s / (2 * sqrt_t)
    if option_type == "CE":
        delta = disc_q * _cdf(d1)
        theta = common - r * strike * disc_r * _cdf(d2) + q * spot * disc_q * _cdf(d1)
    else:
        delta = disc_q * (_cdf(d1) - 1.0)
        theta = common + r * strike * disc_r * _cdf(-d2) - q * spot * disc_q * _cdf(-d1)
    vega = spot * disc_q * _pdf(d1) * sqrt_t / 100.0
    return {"delta": delta, "theta_per_day": theta / 365.0, "vega_per_pct": vega}
