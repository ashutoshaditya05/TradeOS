from dataclasses import replace
from datetime import date, datetime, time

import pandas as pd
import pytest

from optagent.dhan.errors import DhanAccessError, DhanServerError
from optagent.health import FeedHealth
from optagent.recorder import Recorder
from optagent.storage import ParquetStore
from tests.conftest import IST
from tests.fakes import FakeClock, FakeDhanClient


def _setup(settings, tmp_path, start: datetime, all_indices: bool = False):
    s = settings if all_indices else replace(settings, indices={"NIFTY": settings.indices["NIFTY"]})
    s = replace(s, data_dir=tmp_path)
    clock = FakeClock(start)
    client = FakeDhanClient(clock)
    store = ParquetStore(tmp_path)
    health = FeedHealth(tmp_path / "status.json", s.stale_after_failures, s.frozen_after_minutes,
                        notifier=lambda t, m: None, now=clock.now)
    rec = Recorder(s, client, store, health, now=clock.now, sleep=clock.sleep)
    return rec, client, store, health, clock


def _minute(kw) -> time:
    return kw["ts"].astimezone(IST).time().replace(second=0)


def test_holiday_makes_no_calls(settings, tmp_path):
    rec, client, *_ = _setup(settings, tmp_path, datetime(2026, 11, 24, 9, 0, tzinfo=IST))
    assert rec.run_day() == 0
    assert client.calls == []


def test_weekend_makes_no_calls(settings, tmp_path):
    rec, client, *_ = _setup(settings, tmp_path, datetime(2026, 11, 21, 9, 0, tzinfo=IST))
    assert rec.run_day() == 0
    assert client.calls == []


def test_full_day_one_snapshot_per_minute_per_expiry(settings, tmp_path):
    rec, client, store, health, _ = _setup(settings, tmp_path, datetime(2026, 11, 17, 9, 0, tzinfo=IST))
    assert rec.run_day() == 391 * 2
    out = store.read("snapshots", where="idx = 'NIFTY'")
    assert out.ts.nunique() == 391
    assert set(out.expiry.unique()) == {date(2026, 11, 17), date(2026, 11, 24)}
    assert out.ts.min() == datetime(2026, 11, 17, 9, 15, tzinfo=IST)
    assert out.ts.max() == datetime(2026, 11, 17, 15, 45, tzinfo=IST)
    assert out.strike.nunique() == 41  # ATM +/- 20 strikes
    folder = tmp_path / "snapshots" / "idx=NIFTY" / "day=2026-11-17"
    assert [p.name for p in folder.iterdir()] == ["data.parquet"]
    assert health.state("NIFTY") == "OK"


def test_late_start_resumes_from_next_minute(settings, tmp_path):
    rec, client, *_ = _setup(settings, tmp_path, datetime(2026, 11, 17, 11, 30, 20, tzinfo=IST))
    assert rec.run_day() == 255 * 2
    chains = client.calls_of("option_chain")
    assert _minute(chains[0]) == time(11, 31)


def test_restart_does_not_duplicate(settings, tmp_path):
    # restart at 15:20 after minutes 15:20..15:25 were already saved by an earlier run
    rec, client, store, *_ = _setup(settings, tmp_path, datetime(2026, 11, 17, 15, 20, 0, tzinfo=IST))
    part = {"idx": "NIFTY", "day": "2026-11-17"}
    for m in range(20, 26):
        for exp in ("20261117", "20261124"):
            store.write(pd.DataFrame({"strike": [1.0]}), "snapshots", part, f"15{m}_{exp}")
    assert rec.run_day() == (26 - 6) * 2
    minutes = {_minute(kw) for kw in client.calls_of("option_chain")}
    assert minutes == {time(15, m) for m in range(26, 46)}


def test_failure_does_not_stop_loop(settings, tmp_path):
    rec, client, store, health, _ = _setup(settings, tmp_path, datetime(2026, 11, 17, 15, 15, 0, tzinfo=IST))
    client.fail["option_chain"] = lambda kw: DhanServerError("HTTP 503") if _minute(kw) == time(15, 16) else None
    rec.run_day()
    out = store.read("snapshots")
    minutes = set(out.ts.dt.time)
    assert time(15, 16) not in minutes and time(15, 17) in minutes
    import json
    status = json.loads((tmp_path / "status.json").read_text())
    assert "HTTP 503" in status["NIFTY"]["last_error"]


def test_unexpected_exception_does_not_stop_loop(settings, tmp_path):
    rec, client, store, *_ = _setup(settings, tmp_path, datetime(2026, 11, 17, 15, 28, 0, tzinfo=IST))
    client.fail["option_chain"] = lambda kw: KeyError("oc") if _minute(kw) == time(15, 28) else None
    rec.run_day()
    assert set(store.read("snapshots").ts.dt.time) == {time(15, m) for m in range(29, 46)}


def test_access_error_halts(settings, tmp_path):
    rec, client, _, health, _ = _setup(settings, tmp_path, datetime(2026, 11, 17, 9, 0, tzinfo=IST))
    client.fail["option_chain"] = lambda kw: DhanAccessError("Data APIs not subscribed", "806")
    with pytest.raises(DhanAccessError):
        rec.run_day()
    assert health.state("NIFTY") == "HALTED"


def test_expiries_fetched_fresh_and_past_dropped(settings, tmp_path):
    rec, client, store, _, clock = _setup(settings, tmp_path, datetime(2026, 11, 17, 15, 29, 30, tzinfo=IST))
    client.expiries[13] = [date(2026, 11, 10), date(2026, 11, 17), date(2026, 11, 24), date(2026, 12, 1)]
    rec.run_day()
    assert {kw["expiry"] for kw in client.calls_of("option_chain")} == {date(2026, 11, 17), date(2026, 11, 24)}
    clock.t = datetime(2026, 11, 18, 15, 29, 30, tzinfo=IST)
    client.calls.clear()
    rec.run_day()
    assert len(client.calls_of("expiry_list")) == 1
    assert {kw["expiry"] for kw in client.calls_of("option_chain")} == {date(2026, 11, 24), date(2026, 12, 1)}


def test_expiry_list_failure_retried_next_minute(settings, tmp_path):
    rec, client, store, *_ = _setup(settings, tmp_path, datetime(2026, 11, 17, 15, 28, 30, tzinfo=IST))
    state = {"n": 0}

    def flaky(kw):
        state["n"] += 1
        return DhanServerError("HTTP 503") if state["n"] == 1 else None

    client.fail["expiry_list"] = flaky
    rec.run_day()
    assert len(client.calls_of("expiry_list")) == 2
    assert set(store.read("snapshots").ts.dt.time) == {time(15, m) for m in range(29, 46)}


def test_frozen_spot_during_closing_auction_is_not_an_alarm(settings, tmp_path):
    # NSE closing auction: the index value freezes late in the day while options keep trading.
    rec, client, store, health, _ = _setup(settings, tmp_path, datetime(2026, 11, 17, 15, 5, tzinfo=IST))
    normal = client.spot_fn
    client.spot_fn = lambda ts: 25220.05 if ts.time() >= time(15, 12) else normal(ts)
    rec.run_day()
    assert health.state("NIFTY") == "OK"


def _status(tmp_path):
    import json
    return json.loads((tmp_path / "status.json").read_text())


def test_late_wake_does_not_mislabel(settings, tmp_path):
    # PC sleeps through 09:15; the wait for 09:15:05 actually returns at 10:30:00.
    rec, client, store, health, clock = _setup(settings, tmp_path, datetime(2026, 11, 17, 9, 0, tzinfo=IST))
    real_sleep = clock.sleep
    state = {"first": True}

    def sleepy(s):
        if state["first"]:
            state["first"] = False
            clock.t = datetime(2026, 11, 17, 10, 30, 0, tzinfo=IST)
        else:
            real_sleep(s)

    rec._sleep = sleepy
    rec.run_day()
    out = store.read("snapshots")
    assert out.ts.min() == datetime(2026, 11, 17, 10, 30, tzinfo=IST)
    assert not store.exists("snapshots", {"idx": "NIFTY", "day": "2026-11-17"}, "0915_20261117")
    assert ((out.fetched_at - out.ts).dt.total_seconds() <= 45).all()


def test_slow_calls_skip_minutes_loudly(settings, tmp_path):
    rec, client, store, health, clock = _setup(settings, tmp_path, datetime(2026, 11, 17, 15, 30, tzinfo=IST))
    client.call_delay = 35.0
    rec.run_day()
    out = store.read("snapshots")
    assert ((out.fetched_at - out.ts).dt.total_seconds() <= 45).all()
    assert "late" in (_status(tmp_path)["NIFTY"]["last_error"] or "") or "skipped" in (
        _status(tmp_path)["NIFTY"]["last_error"] or "")


def test_empty_chain_is_a_failure(settings, tmp_path):
    rec, client, store, *_ = _setup(settings, tmp_path, datetime(2026, 11, 17, 15, 40, tzinfo=IST))
    client.chain_fn = lambda ts: {"status": "success", "data": {"last_price": 25220.0, "oc": {}}}
    assert rec.run_day() == 0
    assert store.read("snapshots").empty
    assert "empty" in _status(tmp_path)["NIFTY"]["last_error"]


def test_zero_spot_is_a_failure(settings, tmp_path):
    from tests.fakes import make_chain
    rec, client, store, *_ = _setup(settings, tmp_path, datetime(2026, 11, 17, 15, 40, tzinfo=IST))
    client.chain_fn = lambda ts: {**make_chain(0.0, range(25000, 25501, 50)),
                                  "data": {**make_chain(0.0, range(25000, 25501, 50))["data"], "last_price": 0}}
    assert rec.run_day() == 0
    assert "spot" in _status(tmp_path)["NIFTY"]["last_error"]


def test_compaction_failure_does_not_raise(settings, tmp_path, monkeypatch):
    rec, client, store, *_ = _setup(settings, tmp_path, datetime(2026, 11, 17, 15, 44, tzinfo=IST), all_indices=True)
    real = store.compact

    def flaky(dataset, partition):
        if partition["idx"] == "NIFTY":
            raise OSError("file in use")
        return real(dataset, partition)

    monkeypatch.setattr(store, "compact", flaky)
    assert rec.run_day() > 0
    folder = tmp_path / "snapshots" / "idx=SENSEX" / "day=2026-11-17"
    assert [p.name for p in folder.iterdir()] == ["data.parquet"]
