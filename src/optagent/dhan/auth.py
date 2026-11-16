"""Dhan access tokens: automatic daily login with TOTP, cached on disk.

Never log the token, PIN or TOTP secret.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo

import httpx
import pyotp

from optagent.dhan.errors import DhanAuthError, DhanServerError

log = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
LOGIN_URL = "https://auth.dhan.co/app/generateAccessToken"
REFRESH_MARGIN = timedelta(minutes=10)


class TokenSource(Protocol):
    def get(self) -> str: ...

    def refresh(self) -> str: ...


@dataclass(frozen=True)
class Credentials:
    client_id: str
    pin: str | None
    totp_secret: str | None
    access_token: str | None

    @property
    def can_totp(self) -> bool:
        return bool(self.pin and self.totp_secret)

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Credentials":
        def val(key: str) -> str | None:
            v = (env.get(key) or "").strip()
            return v or None

        client_id = val("DHAN_CLIENT_ID")
        if not client_id:
            raise ValueError("DHAN_CLIENT_ID is missing in .env")
        creds = cls(client_id, val("DHAN_PIN"), val("DHAN_TOTP_SECRET"), val("DHAN_ACCESS_TOKEN"))
        if not creds.can_totp and not creds.access_token:
            raise ValueError("Set DHAN_PIN and DHAN_TOTP_SECRET (or DHAN_ACCESS_TOKEN) in .env")
        return creds


def _parse_expiry(value: object, now: datetime) -> datetime:
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return now + timedelta(hours=23)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=IST)


class TokenProvider:
    def __init__(
        self,
        creds: Credentials,
        cache_path: Path,
        http: httpx.Client,
        now: Callable[[], datetime] = lambda: datetime.now(IST),
    ):
        self._creds = creds
        self._cache_path = Path(cache_path)
        self._http = http
        self._now = now

    def _read_cache(self) -> tuple[str, datetime] | None:
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            return data["access_token"], datetime.fromisoformat(data["expires_at"])
        except (OSError, ValueError, KeyError):
            return None

    def expires_at(self) -> datetime | None:
        cached = self._read_cache()
        return cached[1] if cached else None

    def get(self) -> str:
        if not self._creds.can_totp:
            return self._creds.access_token or ""
        cached = self._read_cache()
        if cached and cached[1] > self._now() + REFRESH_MARGIN:
            return cached[0]
        return self.refresh()

    def refresh(self) -> str:
        if not self._creds.can_totp:
            return self._creds.access_token or ""
        try:
            code = pyotp.TOTP(self._creds.totp_secret).now()
        except (ValueError, TypeError) as exc:
            raise DhanAuthError("DHAN_TOTP_SECRET in .env is not a valid TOTP secret") from exc
        params = {"dhanClientId": self._creds.client_id, "pin": self._creds.pin, "totp": code}
        try:
            resp = self._http.post(LOGIN_URL, params=params)
        except httpx.HTTPError as exc:
            # Network trouble (e.g. Wi-Fi still reconnecting after wake): retryable, not a bad credential.
            raise DhanServerError(f"login request failed: {type(exc).__name__}") from exc
        if resp.status_code >= 500 or resp.status_code == 429:
            raise DhanServerError(f"login temporarily unavailable (HTTP {resp.status_code})")
        body = {}
        try:
            body = resp.json()
        except ValueError:
            pass
        token = body.get("accessToken") if isinstance(body, dict) else None
        if resp.status_code != 200 or not token:
            msg = body.get("errorMessage") or body.get("message") if isinstance(body, dict) else None
            raise DhanAuthError(f"TOTP login failed (HTTP {resp.status_code}): {msg or 'no accessToken'}")
        expires = _parse_expiry(body.get("expiryTime"), self._now())
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(
            json.dumps({"access_token": token, "expires_at": expires.isoformat()}), encoding="utf-8"
        )
        log.info("Dhan login OK, token valid until %s", expires.isoformat())
        return token
