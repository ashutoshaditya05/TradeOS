import json
from datetime import datetime

import winotify

from optagent.health import FeedHealth, notify
from tests.conftest import IST


class Notes:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def __call__(self, title: str, message: str) -> None:
        self.calls.append((title, message))


def _health(tmp_path, notes, n=3, frozen=5):
    return FeedHealth(tmp_path / "status.json", stale_after_failures=n, frozen_after_minutes=frozen,
                      notifier=notes, now=lambda: datetime(2026, 11, 17, 10, 0, tzinfo=IST))


def test_stale_after_n_failures_notifies_once(tmp_path):
    notes = Notes()
    h = _health(tmp_path, notes)
    for _ in range(2):
        h.record_failure("NIFTY", "timeout")
    assert h.state("NIFTY") == "OK" and notes.calls == []
    h.record_failure("NIFTY", "timeout")
    h.record_failure("NIFTY", "timeout")
    assert h.state("NIFTY") == "STALE" and len(notes.calls) == 1
    assert "NIFTY" in notes.calls[0][1]


def test_recovery_notifies(tmp_path):
    notes = Notes()
    h = _health(tmp_path, notes)
    for _ in range(4):
        h.record_failure("NIFTY", "timeout")
    h.record_success("NIFTY", 25640.0)
    assert h.state("NIFTY") == "OK" and len(notes.calls) == 2
    assert "recovered" in (notes.calls[1][0] + notes.calls[1][1]).lower()


def test_frozen_spot_marks_stale(tmp_path):
    notes = Notes()
    h = _health(tmp_path, notes)
    for _ in range(4):
        h.record_success("NIFTY", 25640.0)
    assert h.state("NIFTY") == "OK"
    h.record_success("NIFTY", 25640.0)
    assert h.state("NIFTY") == "STALE" and len(notes.calls) == 1
    h.record_success("NIFTY", 25641.0)
    assert h.state("NIFTY") == "OK"


def test_status_file_written(tmp_path):
    h = _health(tmp_path, Notes())
    h.record_success("NIFTY", 25640.0)
    h.record_failure("SENSEX", "HTTP 503")
    data = json.loads((tmp_path / "status.json").read_text())
    assert data["NIFTY"]["state"] == "OK" and data["NIFTY"]["last_ok"].startswith("2026-11-17T10:00")
    assert data["SENSEX"]["consecutive_failures"] == 1 and data["SENSEX"]["last_error"] == "HTTP 503"
    assert "updated_at" in data


def test_halt_sets_halted(tmp_path):
    notes = Notes()
    h = _health(tmp_path, notes)
    h.record_success("NIFTY", 25640.0)
    h.halt("Data API not subscribed")
    assert h.state("NIFTY") == "HALTED" and h.state("SENSEX") == "HALTED"
    assert len(notes.calls) == 1 and "Data API not subscribed" in notes.calls[0][1]
    assert json.loads((tmp_path / "status.json").read_text())["NIFTY"]["state"] == "HALTED"


def test_notify_never_raises(monkeypatch):
    def boom(self):
        raise RuntimeError("no notification service")

    monkeypatch.setattr(winotify.Notification, "show", boom)
    assert notify("t", "m") is None


def test_frozen_check_can_be_skipped(tmp_path):
    notes = Notes()
    h = _health(tmp_path, notes)
    for _ in range(8):
        h.record_success("NIFTY", 25220.05, check_frozen=False)
    assert h.state("NIFTY") == "OK" and notes.calls == []
