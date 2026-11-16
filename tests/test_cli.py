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
    monkeypatch.setattr(cli, "_build_client", lambda s: (None, fake))
    rc = main(["--settings", _tmp_settings(tmp_path), "backfill", "rolling", "--underlying", "NIFTY",
               "--start", "2026-01-01", "--end", "2026-01-31"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "DH-905" in err and "rejected" in err
