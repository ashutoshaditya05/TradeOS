"""Keep Windows awake while the recorder runs (it is started by a wake timer and must not doze off)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager

log = logging.getLogger(__name__)

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _windows_setter() -> Callable[[int], object] | None:
    try:
        import ctypes

        return ctypes.windll.kernel32.SetThreadExecutionState  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return None


@contextmanager
def keep_awake(setter: Callable[[int], object] | None = None) -> Iterator[None]:
    setter = setter or _windows_setter()
    if setter is None:
        log.warning("cannot keep the PC awake on this platform")
    else:
        setter(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    try:
        yield
    finally:
        if setter is not None:
            setter(ES_CONTINUOUS)
