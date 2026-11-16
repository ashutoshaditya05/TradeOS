import shutil
from datetime import date

from optagent.cli import build_parser, main
from tests.conftest import PROJECT


def _tmp_settings(tmp_path):
    cfg = tmp_path / "config"
    cfg.mkdir()
    for name in ("settings.toml", "holidays.toml"):
        shutil.copy(PROJECT / "config" / name, cfg / name)
    return str(cfg / "settings.toml")


def test_parser_backfill_args():
    a = build_parser().parse_args(["backfill", "rolling", "--underlying", "NIFTY", "--start", "2026-01-01"])
    assert a.command == "backfill" and a.what == "rolling" and a.underlying == "NIFTY"
    assert a.start == date(2026, 1, 1) and a.end is None


def test_parser_record_and_eod_dates():
    assert build_parser().parse_args(["record"]).date is None
    assert build_parser().parse_args(["eod", "--date", "2026-11-17"]).date == date(2026, 11, 17)


def test_parser_rejects_vix_rolling(tmp_path, capsys):
    rc = main(["--settings", _tmp_settings(tmp_path), "backfill", "rolling", "--underlying", "VIX"])
    assert rc == 2
    assert "VIX" in capsys.readouterr().err


def test_status_on_empty_data_dir(tmp_path, capsys):
    assert main(["--settings", _tmp_settings(tmp_path), "status"]) == 0
    out = capsys.readouterr().out
    assert "snapshots" in out and "rolling_1m" in out


def test_input_error_prints_clear_message(tmp_path, capsys, monkeypatch):
    from optagent import cli
    from optagent.dhan.errors import DhanInputError
    from tests.fakes import FakeDhanClient

    fake = FakeDhanClient()
    fake.fail["rolling_option"] = lambda kw: DhanInputError("bad values", "DH-905")
    monkeypatch.setattr(cli, "_build_client", lambda s, **kw: (None, fake))
    _fixed_now(monkeypatch, 2026, 11, 17, 20, 0)  # evening: outside the market-hours guard
    rc = main(["--settings", _tmp_settings(tmp_path), "backfill", "rolling", "--underlying", "NIFTY",
               "--start", "2026-01-01", "--end", "2026-01-31"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "DH-905" in err and "rejected" in err


def _fixed_now(monkeypatch, *args):
    from datetime import datetime
    from optagent import cli
    from tests.conftest import IST
    monkeypatch.setattr(cli, "_now", lambda s: datetime(*args, tzinfo=IST))


def _no_client(monkeypatch):
    from optagent import cli

    def boom(s, **kw):
        raise AssertionError("must not log in")

    monkeypatch.setattr(cli, "_build_client", boom)


def test_record_skips_when_halted_today(tmp_path, monkeypatch, capsys):
    import json
    settings_path = _tmp_settings(tmp_path)
    status = tmp_path / "data" / "_status" / "recorder.json"
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps({"updated_at": "2026-11-17T09:00:30+05:30", "halted": "DhanAuthError: bad PIN"}))
    _fixed_now(monkeypatch, 2026, 11, 17, 9, 10)
    _no_client(monkeypatch)
    assert main(["--settings", settings_path, "record"]) == 0
    assert "stopped" in capsys.readouterr().out.lower()


def test_backfill_refuses_during_market_hours(tmp_path, monkeypatch, capsys):
    _fixed_now(monkeypatch, 2026, 11, 17, 10, 0)
    _no_client(monkeypatch)
    assert main(["--settings", _tmp_settings(tmp_path), "backfill", "index", "--underlying", "NIFTY"]) == 2
    assert "market hours" in capsys.readouterr().err


def test_backfill_allowed_with_force(tmp_path, monkeypatch):
    from optagent import cli
    from tests.fakes import FakeDhanClient
    _fixed_now(monkeypatch, 2026, 11, 17, 10, 0)
    fake = FakeDhanClient()
    fake.intraday_fn = lambda **kw: {"open": [], "high": [], "low": [], "close": [], "volume": [], "timestamp": []}
    monkeypatch.setattr(cli, "_build_client", lambda s, **kw: (None, fake))
    assert main(["--settings", _tmp_settings(tmp_path), "backfill", "index", "--underlying", "NIFTY",
                 "--start", "2026-11-10", "--end", "2026-11-12", "--force"]) == 0


def test_record_warns_when_holidays_missing_for_year(tmp_path, monkeypatch):
    from optagent import cli
    from tests.fakes import FakeDhanClient
    notes: list = []
    monkeypatch.setattr(cli, "notify", lambda title, msg: notes.append((title, msg)))
    monkeypatch.setattr(cli, "_build_client", lambda s, **kw: (None, FakeDhanClient()))
    _fixed_now(monkeypatch, 2027, 1, 2, 9, 0)
    assert main(["--settings", _tmp_settings(tmp_path), "record"]) == 0  # Saturday: nothing to record
    assert any("2027" in msg for _, msg in notes)


def test_parser_backfill_offsets():
    a = build_parser().parse_args(["backfill", "rolling", "--offsets", "3"])
    assert a.offsets == 3
    assert build_parser().parse_args(["backfill", "rolling"]).offsets is None


def test_cli_backtest_no_data(tmp_path, capsys):
    rc = main(["--settings", _tmp_settings(tmp_path), "backtest", "--start", "2026-01-01", "--end", "2026-02-01"])
    assert rc == 1
    assert "No option data for this range yet" in capsys.readouterr().out


def test_parser_backtest_defaults():
    a = build_parser().parse_args(["backtest"])
    assert a.strategy == "orb" and a.underlying == "NIFTY" and a.capital is None and a.cost_mode is None


def test_parser_backtest_model_strategy():
    a = build_parser().parse_args(["backtest", "--strategy", "model", "--model-dir", "x"])
    assert a.strategy == "model" and str(a.model_dir) == "x"


def test_parser_train():
    assert build_parser().parse_args(["train"]).underlying == "NIFTY"


def test_console_text_is_safe_for_windows_console():
    from optagent.cli import console_text
    out = console_text("NOT READY: loses money (₹-42,785)")
    assert out == "NOT READY: loses money (Rs -42,785)"
    out.encode("cp1252")  # must not raise


def test_parser_scalp_dataset():
    a = build_parser().parse_args(["scalp-dataset", "--start", "2025-01-01"])
    assert a.command == "scalp-dataset" and a.start.isoformat() == "2025-01-01"


def test_parser_scalp_train():
    assert build_parser().parse_args(["scalp-train"]).command == "scalp-train"
