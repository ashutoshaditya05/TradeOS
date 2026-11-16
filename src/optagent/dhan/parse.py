"""Turn raw Dhan JSON into DataFrames with fixed columns."""

from __future__ import annotations

import math
from datetime import date, datetime, time

import pandas as pd

IST = "Asia/Kolkata"

OPTION_CHAIN_COLUMNS = [
    "ts", "underlying", "expiry", "spot", "strike", "option_type", "security_id",
    "ltp", "bid", "bid_qty", "ask", "ask_qty", "oi", "prev_oi", "volume",
    "iv", "delta", "gamma", "theta", "vega",
]
# Fixed dtypes so minute files never disagree (an occasional null would otherwise turn int64 into double).
CHAIN_FLOAT_COLUMNS = ["spot", "strike", "ltp", "bid", "bid_qty", "ask", "ask_qty", "oi", "prev_oi", "volume",
                       "iv", "delta", "gamma", "theta", "vega"]
CANDLE_COLUMNS = ["ts", "open", "high", "low", "close", "volume", "oi"]
ROLLING_COLUMNS = [
    "ts", "underlying", "option_type", "offset", "strike", "spot",
    "open", "high", "low", "close", "volume", "oi", "iv",
]

EARLIEST_VALID_TIME = time(9, 0)


class TimestampOffsetError(Exception):
    """Timestamps fall before 09:00 IST: they were almost certainly read as UTC."""


def _epoch_to_ist(values: list) -> pd.Series:
    return pd.Series(pd.to_datetime(values, unit="s", utc=True)).dt.tz_convert(IST)


def _num(d: dict, key: str) -> float:
    v = d.get(key)
    return math.nan if v is None else v


def parse_option_chain(raw: dict, underlying: str, expiry: date, ts: datetime,
                       strikes_each_side: int) -> pd.DataFrame:
    data = raw.get("data") or {}
    spot = float(data.get("last_price", math.nan))
    oc = data.get("oc") or {}
    by_strike = sorted((float(k), v) for k, v in oc.items())
    if not by_strike:
        return pd.DataFrame(columns=OPTION_CHAIN_COLUMNS)
    strikes = [k for k, _ in by_strike]
    atm_i = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot))
    window = by_strike[max(0, atm_i - strikes_each_side): atm_i + strikes_each_side + 1]

    rows = []
    for strike, sides in window:
        for kind in ("ce", "pe"):
            side = sides.get(kind)
            if not side:
                continue
            greeks = side.get("greeks") or {}
            rows.append({
                "ts": ts, "underlying": underlying, "expiry": expiry, "spot": spot, "strike": strike,
                "option_type": kind.upper(), "security_id": side.get("security_id"),
                "ltp": _num(side, "last_price"),
                "bid": _num(side, "top_bid_price"), "bid_qty": _num(side, "top_bid_quantity"),
                "ask": _num(side, "top_ask_price"), "ask_qty": _num(side, "top_ask_quantity"),
                "oi": _num(side, "oi"), "prev_oi": _num(side, "previous_oi"), "volume": _num(side, "volume"),
                "iv": _num(side, "implied_volatility"),
                "delta": _num(greeks, "delta"), "gamma": _num(greeks, "gamma"),
                "theta": _num(greeks, "theta"), "vega": _num(greeks, "vega"),
            })
    df = pd.DataFrame(rows, columns=OPTION_CHAIN_COLUMNS)
    df[CHAIN_FLOAT_COLUMNS] = df[CHAIN_FLOAT_COLUMNS].astype("float64")
    df["security_id"] = df["security_id"].astype("Int64")
    return df


def parse_candles(raw: dict) -> pd.DataFrame:
    stamps = raw.get("timestamp") or []
    if not stamps:
        return pd.DataFrame(columns=CANDLE_COLUMNS)
    n = len(stamps)
    oi = raw.get("open_interest")
    return pd.DataFrame({
        "ts": _epoch_to_ist(stamps),
        "open": raw.get("open", []), "high": raw.get("high", []), "low": raw.get("low", []),
        "close": raw.get("close", []), "volume": raw.get("volume", []),
        "oi": oi if oi and len(oi) == n else [math.nan] * n,
    }, columns=CANDLE_COLUMNS)


def parse_rolling(raw: dict, underlying: str, offset: int, option_type: str) -> pd.DataFrame:
    data = raw.get("data") or {}
    side = data.get(option_type.lower())
    stamps = (side or {}).get("timestamp") or []
    if not stamps:
        return pd.DataFrame(columns=ROLLING_COLUMNS)
    n = len(stamps)

    def col(key: str) -> list:
        v = side.get(key)
        return v if v is not None and len(v) == n else [math.nan] * n

    return pd.DataFrame({
        "ts": _epoch_to_ist(stamps), "underlying": underlying, "option_type": option_type, "offset": offset,
        "strike": col("strike"), "spot": col("spot"), "open": col("open"), "high": col("high"),
        "low": col("low"), "close": col("close"), "volume": col("volume"), "oi": col("oi"), "iv": col("iv"),
    }, columns=ROLLING_COLUMNS)


SESSION_START = time(9, 15)
SESSION_END = time(15, 45)  # F&O trades until 15:45 (non-expiring index contracts, from 7 Dec 2026)


def _ist_times(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["ts"]).dt.tz_convert(IST).dt.time


def check_session_times(df: pd.DataFrame) -> None:
    """Raise if most rows fall outside market hours: the classic sign of epochs read as UTC instead of IST.

    A minority of out-of-hours rows is tolerated (Dhan's 2021 index data carries stray 05:40/19:25 candles);
    callers drop those with clip_to_session().
    """
    if df.empty:
        return
    times = _ist_times(df)
    outside = (times < SESSION_START) | (times > SESSION_END)
    if outside.mean() > 0.5:
        raise TimestampOffsetError(
            f"{int(outside.sum())} of {len(df)} rows outside 09:15-15:45 IST, e.g. "
            f"{df['ts'].iloc[0]} - timestamps look shifted (UTC vs IST)"
        )


def clip_to_session(df: pd.DataFrame, start: time = SESSION_START, end: time = SESSION_END) -> pd.DataFrame:
    """Keep rows whose IST time is within [start, end]."""
    if df.empty:
        return df
    times = _ist_times(df)
    return df[(times >= start) & (times <= end)].reset_index(drop=True)
