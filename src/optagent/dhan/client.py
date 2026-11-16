"""Thin Dhan v2 HTTP client: throttling, retries, token refresh. Returns raw JSON."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta

import httpx

from optagent.dhan.auth import TokenSource
from optagent.dhan.errors import (
    DhanAuthError,
    DhanRateLimitError,
    DhanServerError,
    raise_for_dhan_error,
)

log = logging.getLogger(__name__)

DATA_MIN_INTERVAL = 0.2  # Data APIs: 5 requests / second
IDENTICAL_MIN_INTERVAL = 3.0  # Option chain: 1 identical request / 3 seconds
IDENTICAL_THROTTLED_PATHS = ("/optionchain", "/optionchain/expirylist")
BACKOFFS = (1.0, 2.0, 4.0)  # live recorder: stay on time
# Bulk history downloads can wait: Dhan sometimes refuses several requests in a row (DH-904).
PATIENT_BACKOFFS = (2.0, 5.0, 15.0, 30.0, 60.0, 120.0)
PATIENT_MIN_INTERVAL = 0.3
ROLLING_FIELDS = ["open", "high", "low", "close", "iv", "volume", "strike", "oi", "spot"]


class DhanClient:
    def __init__(
        self,
        client_id: str,
        tokens: TokenSource,
        http: httpx.Client,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        base_url: str = "https://api.dhan.co/v2",
        backoffs: tuple[float, ...] = BACKOFFS,
        min_interval: float = DATA_MIN_INTERVAL,
    ):
        self._client_id = client_id
        self._tokens = tokens
        self._http = http
        self._sleep = sleep
        self._monotonic = monotonic
        self._base_url = base_url.rstrip("/")
        self._last_call: float | None = None
        self._last_identical: dict[str, float] = {}
        self._backoffs = tuple(backoffs)
        self._min_interval = min_interval

    # -- plumbing -----------------------------------------------------------

    def _throttle(self, identical_key: str | None) -> None:
        now = self._monotonic()
        wait = 0.0
        if self._last_call is not None:
            wait = max(wait, self._last_call + self._min_interval - now)
        if identical_key is not None and identical_key in self._last_identical:
            wait = max(wait, self._last_identical[identical_key] + IDENTICAL_MIN_INTERVAL - now)
        if wait > 0:
            self._sleep(wait)
        stamp = self._monotonic()
        self._last_call = stamp
        if identical_key is not None:
            self._last_identical[identical_key] = stamp

    def _post(self, path: str, body: dict) -> dict:
        identical_key = path + json.dumps(body, sort_keys=True) if path in IDENTICAL_THROTTLED_PATHS else None
        attempt = 0
        auth_retried = False
        force_refresh = False
        while True:
            self._throttle(identical_key)
            try:
                # Token calls sit inside the try so a network error during login gets the same backoff.
                token = self._tokens.refresh() if force_refresh else self._tokens.get()
                force_refresh = False
                resp = self._http.post(
                    self._base_url + path,
                    json=body,
                    headers={
                        "access-token": token,
                        "client-id": self._client_id,
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                    },
                )
                try:
                    payload = resp.json()
                except ValueError:
                    payload = resp.text
                raise_for_dhan_error(resp.status_code, payload)
                return payload
            except DhanAuthError:
                if auth_retried:
                    raise
                auth_retried = True
                force_refresh = True
                log.warning("Dhan auth error on %s; refreshing token once", path)
            except (DhanRateLimitError, DhanServerError, httpx.TransportError) as exc:
                if attempt >= len(self._backoffs):
                    raise
                log.warning("Dhan %s failed (%s); retry %d in %.0fs", path, type(exc).__name__,
                            attempt + 1, self._backoffs[attempt])
                self._sleep(self._backoffs[attempt])
                attempt += 1

    # -- endpoints ----------------------------------------------------------

    def expiry_list(self, underlying_id: int, underlying_seg: str) -> list[date]:
        body = self._post("/optionchain/expirylist",
                          {"UnderlyingScrip": underlying_id, "UnderlyingSeg": underlying_seg})
        return sorted(date.fromisoformat(d) for d in body.get("data", []))

    def option_chain(self, underlying_id: int, underlying_seg: str, expiry: date) -> dict:
        return self._post("/optionchain", {"UnderlyingScrip": underlying_id, "UnderlyingSeg": underlying_seg,
                                           "Expiry": expiry.isoformat()})

    def intraday(self, security_id: int, exchange_segment: str, instrument: str, start: datetime,
                 end: datetime, interval: int = 1, oi: bool = False) -> dict:
        if end - start > timedelta(days=90):
            raise ValueError("intraday: at most 90 days per call")
        fmt = "%Y-%m-%d %H:%M:%S"
        return self._post("/charts/intraday", {
            "securityId": str(security_id),
            "exchangeSegment": exchange_segment,
            "instrument": instrument,
            "interval": str(interval),
            "oi": oi,
            "fromDate": start.strftime(fmt),
            "toDate": end.strftime(fmt),
        })

    def rolling_option(self, underlying_id: int, exchange_segment: str, expiry_flag: str, expiry_code: int,
                       strike: str, option_type: str, start: date, end: date, interval: int = 1) -> dict:
        # Docs say 30 days with toDate excluded; live check (2026-11-16): toDate is INCLUSIVE and any range
        # longer than 2 days is rejected with DH-905 "Missing required fields, bad values".
        if (end - start).days > 1 or end < start:
            raise ValueError("rolling_option: at most 2 days per call (fromDate..toDate inclusive)")
        if option_type not in ("CE", "PE"):
            raise ValueError(f"option_type must be CE or PE, got {option_type!r}")
        return self._post("/charts/rollingoption", {
            "exchangeSegment": exchange_segment,
            "interval": str(interval),
            "securityId": underlying_id,
            "instrument": "OPTIDX",
            "expiryFlag": expiry_flag,
            "expiryCode": expiry_code,
            "strike": strike,
            "drvOptionType": "CALL" if option_type == "CE" else "PUT",
            "requiredData": ROLLING_FIELDS,
            "fromDate": start.isoformat(),
            "toDate": end.isoformat(),
        })
