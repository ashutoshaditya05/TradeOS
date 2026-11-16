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
    keys = ("delta", "gamma", "theta_per_day", "vega_per_pct")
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
    gamma = disc_q * _pdf(d1) / (spot * s * sqrt_t)
    return {"delta": delta, "gamma": gamma, "theta_per_day": theta / 365.0, "vega_per_pct": vega}


def bs_price(spot: float, strike: float, iv_pct: float, t_years: float, option_type: str,
             r: float = 0.065, q: float = 0.013) -> float:
    s = iv_pct / 100.0
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r - q + 0.5 * s * s) * t_years) / (s * sqrt_t)
    d2 = d1 - s * sqrt_t
    if option_type == "CE":
        return spot * math.exp(-q * t_years) * _cdf(d1) - strike * math.exp(-r * t_years) * _cdf(d2)
    return strike * math.exp(-r * t_years) * _cdf(-d2) - spot * math.exp(-q * t_years) * _cdf(-d1)


def implied_vol(prices, spots, strikes, t_years, is_call, r: float = 0.065, q: float = 0.013,
                lo: float = 0.005, hi: float = 5.0, iterations: int = 60):
    """IV in % backed out of option prices (vectorised bisection). NaN when no volatility fits the price.

    Computed by us, with our own time to expiry (to 15:30 on expiry day), because the vendor's IV changed
    method between 2025-08 and 2026-06 (expiry-day IV roughly halved) and the recorder's candles carry none.
    """
    import numpy as np
    from scipy.special import ndtr

    p, s, k, t = (np.asarray(a, dtype=float) for a in (prices, spots, strikes, t_years))
    call = np.asarray(is_call, dtype=bool)
    valid = (p > 0) & (s > 0) & (k > 0) & (t > 0)
    t_safe = np.where(valid, t, 1.0)
    s_safe, k_safe = np.where(valid, s, 1.0), np.where(valid, k, 1.0)

    def price(sig):
        sq = np.sqrt(t_safe)
        d1 = (np.log(s_safe / k_safe) + (r - q + 0.5 * sig * sig) * t_safe) / (sig * sq)
        d2 = d1 - sig * sq
        dq, dr = np.exp(-q * t_safe), np.exp(-r * t_safe)
        c = s_safe * dq * ndtr(d1) - k_safe * dr * ndtr(d2)
        pu = k_safe * dr * ndtr(-d2) - s_safe * dq * ndtr(-d1)
        return np.where(call, c, pu)

    low, high = np.full(p.shape, lo), np.full(p.shape, hi)
    fits = valid & (price(low) <= p) & (p <= price(high))
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        above = price(mid) > p
        high = np.where(above, mid, high)
        low = np.where(above, low, mid)
    return np.where(fits, 50.0 * (low + high), np.nan)
