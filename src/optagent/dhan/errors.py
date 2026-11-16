"""Dhan API error hierarchy."""

from __future__ import annotations


class DhanError(Exception):
    def __init__(self, message: str, code: str = ""):
        super().__init__(f"[{code}] {message}" if code else message)
        self.code = code
        self.message = message


class DhanAuthError(DhanError):
    """Token invalid/expired or login failed."""


class DhanAccessError(DhanError):
    """No Data API subscription or segment not activated. Not recoverable automatically."""


class DhanRateLimitError(DhanError):
    """Too many requests."""


class DhanDataError(DhanError):
    """No data for the request (e.g. old dates, illiquid contract). Safe to record as 'nothing there'."""


class DhanInputError(DhanError):
    """Dhan rejected our request as malformed. A bug or API change on our side: never treat as 'no data'."""


class DhanServerError(DhanError):
    """Dhan-side or network failure; worth retrying."""


_TRADING_CODES: dict[str, type[DhanError]] = {
    "DH-901": DhanAuthError,
    "DH-902": DhanAccessError,
    "DH-903": DhanAccessError,
    "DH-904": DhanRateLimitError,
    "DH-905": DhanInputError,
    "DH-906": DhanDataError,
    "DH-907": DhanDataError,
    "DH-908": DhanServerError,
    "DH-909": DhanServerError,
    "DH-910": DhanServerError,
}

_DATA_CODES: dict[str, type[DhanError]] = {
    "800": DhanServerError,
    "804": DhanRateLimitError,
    "805": DhanRateLimitError,
    "806": DhanAccessError,
    "807": DhanAuthError,
    "808": DhanAuthError,
    "809": DhanAuthError,
    "810": DhanAuthError,
    "811": DhanDataError,
    "812": DhanInputError,
    "813": DhanInputError,
    "814": DhanInputError,
}


def raise_for_dhan_error(status_code: int, body: object) -> None:
    """Raise the matching DhanError for an error response; return None for success."""
    if isinstance(body, dict):
        code = body.get("errorCode")
        if code:
            exc = _TRADING_CODES.get(str(code), DhanError)
            raise exc(str(body.get("errorMessage") or body.get("errorType") or "error"), str(code))
        status = str(body.get("status", "")).lower()
        data = body.get("data")
        if status in ("failed", "failure") and isinstance(data, dict):
            if data:
                code, msg = next(iter(data.items()))
                raise _DATA_CODES.get(str(code), DhanError)(str(msg), str(code))
            raise DhanError("request failed")
    if status_code in (401, 403):
        raise DhanAuthError(f"HTTP {status_code}", str(status_code))
    if status_code == 429:
        raise DhanRateLimitError("HTTP 429", "429")
    if status_code >= 500:
        raise DhanServerError(f"HTTP {status_code}", str(status_code))
    if status_code >= 400:
        raise DhanError(f"HTTP {status_code}", str(status_code))
