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


# --- clock and client fakes (Task 8) ------------------------------------------------

from datetime import date, timedelta  # noqa: E402


class FakeClock:
    """now() returns the fake time; sleep(s) advances it instantly."""

    def __init__(self, start: datetime):
        self.t = start

    def now(self) -> datetime:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += timedelta(seconds=s)


def _session_times(day: date, tz) -> list[datetime]:
    start = datetime(day.year, day.month, day.day, 9, 15, tzinfo=tz)
    return [start + timedelta(minutes=i) for i in range(375)]


class FakeDhanClient:
    """Same method signatures as DhanClient. Records calls; `fail[name](kwargs)` may return an exception."""

    def __init__(self, clock: FakeClock | None = None):
        self.clock = clock
        self.expiries: dict[int, list[date]] = {
            13: [date(2026, 11, 17), date(2026, 11, 24), date(2026, 12, 1)],
            25: [date(2026, 11, 23), date(2026, 12, 29)],
            51: [date(2026, 11, 19), date(2026, 11, 26)],
        }
        self.calls: list[tuple[str, dict]] = []
        self.fail: dict = {}
        self.spot_fn = self._default_spot
        self.intraday_fn = None
        self.rolling_fn = None
        self.chain_fn = None  # optional: ts -> raw option chain body
        self.call_delay = 0.0  # seconds each option_chain call takes (advances the fake clock)

    def _record(self, name: str, **kw) -> None:
        if self.clock is not None:
            kw["ts"] = self.clock.now()
        self.calls.append((name, kw))
        check = self.fail.get(name)
        if check is not None:
            exc = check(kw)
            if exc is not None:
                raise exc

    def calls_of(self, name: str) -> list[dict]:
        return [kw for n, kw in self.calls if n == name]

    def _default_spot(self, ts: datetime) -> float:
        minutes = (ts.hour * 60 + ts.minute) - (9 * 60 + 15)
        return 25640.0 + (minutes % 7)

    def expiry_list(self, underlying_id: int, underlying_seg: str) -> list[date]:
        self._record("expiry_list", underlying_id=underlying_id, underlying_seg=underlying_seg)
        return list(self.expiries[underlying_id])

    def option_chain(self, underlying_id: int, underlying_seg: str, expiry: date) -> dict:
        self._record("option_chain", underlying_id=underlying_id, underlying_seg=underlying_seg, expiry=expiry)
        now = self.clock.now() if self.clock else datetime.now()
        if self.clock is not None and self.call_delay:
            self.clock.sleep(self.call_delay)
        if self.chain_fn is not None:
            return self.chain_fn(now)
        spot = self.spot_fn(now)
        atm = round(spot / 50) * 50
        return make_chain(spot, range(atm - 1000, atm + 1001, 50))

    def intraday(self, security_id: int, exchange_segment: str, instrument: str, start: datetime,
                 end: datetime, interval: int = 1, oi: bool = False) -> dict:
        self._record("intraday", security_id=security_id, exchange_segment=exchange_segment,
                     instrument=instrument, start=start, end=end, interval=interval, oi=oi)
        if self.intraday_fn is not None:
            return self.intraday_fn(security_id=security_id, start=start, end=end, oi=oi)
        return make_candles(_session_times(start.date(), start.tzinfo), with_oi=oi)

    def rolling_option(self, underlying_id: int, exchange_segment: str, expiry_flag: str, expiry_code: int,
                       strike: str, option_type: str, start: date, end: date, interval: int = 1) -> dict:
        self._record("rolling_option", underlying_id=underlying_id, exchange_segment=exchange_segment,
                     expiry_flag=expiry_flag, expiry_code=expiry_code, strike=strike, option_type=option_type,
                     start=start, end=end, interval=interval)
        if self.rolling_fn is not None:
            return self.rolling_fn(strike=strike, option_type=option_type, start=start, end=end)
        return {"data": {"ce": None, "pe": None}}
