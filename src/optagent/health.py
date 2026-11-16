"""Data feed health: STALE/OK/HALTED per underlying, Windows alerts, status file."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
OK, STALE, HALTED = "OK", "STALE", "HALTED"


def notify(title: str, message: str) -> None:
    """Show a Windows desktop notification. Never raises."""
    try:
        from winotify import Notification

        Notification(app_id="Options Agent", title=title, msg=message).show()
    except Exception as exc:  # noqa: BLE001 - alerts must never crash the recorder
        log.warning("could not show notification %r: %s", title, exc)


class FeedHealth:
    def __init__(
        self,
        status_path: Path,
        stale_after_failures: int,
        frozen_after_minutes: int,
        notifier: Callable[[str, str], None] = notify,
        now: Callable[[], datetime] = lambda: datetime.now(IST),
    ):
        self._status_path = Path(status_path)
        self._stale_after = stale_after_failures
        self._frozen_after = frozen_after_minutes
        self._notify = notifier
        self._now = now
        self._u: dict[str, dict] = {}
        self._halted: str | None = None

    def _entry(self, underlying: str) -> dict:
        return self._u.setdefault(underlying, {
            "state": OK, "consecutive_failures": 0, "last_ok": None, "last_error": None,
            "_last_spot": None, "_same_spot": 0,
        })

    def state(self, underlying: str) -> str:
        if self._halted is not None:
            return HALTED
        return self._u.get(underlying, {}).get("state", OK)

    def _transition(self, underlying: str, new: str, reason: str) -> None:
        e = self._entry(underlying)
        old = e["state"]
        if old == new:
            return
        e["state"] = new
        if new == STALE:
            log.error("%s feed STALE: %s", underlying, reason)
            self._notify("Data feed problem", f"{underlying}: {reason}")
        elif new == OK and old == STALE:
            log.info("%s feed recovered", underlying)
            self._notify("Data feed recovered", f"{underlying} recovered and is recording again")

    def record_success(self, underlying: str, spot: float, check_frozen: bool = True) -> None:
        e = self._entry(underlying)
        e["consecutive_failures"] = 0
        e["last_ok"] = self._now().isoformat()
        if not check_frozen:
            e["_same_spot"], e["_last_spot"] = 0, None
        else:
            e["_same_spot"] = e["_same_spot"] + 1 if e["_last_spot"] == spot else 1
        e["_last_spot"] = spot
        if self._halted is None:
            if check_frozen and e["_same_spot"] >= self._frozen_after:
                self._transition(underlying, STALE, f"spot frozen at {spot} for {e['_same_spot']} minutes")
            else:
                self._transition(underlying, OK, "")
        self._write()

    def record_failure(self, underlying: str, error: str) -> None:
        e = self._entry(underlying)
        e["consecutive_failures"] += 1
        e["last_error"] = error
        if self._halted is None and e["consecutive_failures"] >= self._stale_after:
            self._transition(underlying, STALE, f"{e['consecutive_failures']} failures in a row ({error})")
        self._write()

    def halt(self, reason: str) -> None:
        self._halted = reason
        for e in self._u.values():
            e["state"] = HALTED
        log.error("recorder HALTED: %s", reason)
        self._notify("Recorder stopped", reason)
        self._write()

    def _write(self) -> None:
        data: dict = {"updated_at": self._now().isoformat()}
        if self._halted is not None:
            data["halted"] = self._halted
        for name, e in self._u.items():
            data[name] = {k: v for k, v in e.items() if not k.startswith("_")}
        self._status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._status_path.with_name(self._status_path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, self._status_path)
