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
    """Bad parameters or no data for the request."""


class DhanServerError(DhanError):
    """Dhan-side or network failure; worth retrying."""
