from datetime import date, datetime, timedelta

import pandas as pd

import optagent.ml.dataset as ds
from optagent.ml.dataset import LABEL_ONLY_COLUMNS, build_dataset, split_by_time
from optagent.ml.features import FEATURE_COLUMNS
from tests.conftest import IST
from tests.test_engine import FakeMarketData


def _frame(days: list[date], per_day: int = 3) -> pd.DataFrame:
    rows = []
    for d in days:
        for k in range(per_day):
            t = datetime(d.year, d.month, d.day, 10, 0, tzinfo=IST) + timedelta(minutes=5 * k)
            rows.append({"day": d, "decision_ts": t, "exit_ts": t + timedelta(minutes=30), "net_return": 0.01})
    return pd.DataFrame(rows)


def test_split_by_time_has_no_overlap_and_purges():
    days = [date(2024, 12, 30), date(2024, 12, 31), date(2025, 1, 1), date(2025, 1, 2), date(2025, 12, 31),
            date(2026, 1, 1), date(2026, 1, 2)]
    tr, va, te = split_by_time(_frame(days), date(2024, 12, 31), date(2025, 12, 31), purge_days=1)
    assert set(tr.day) == {date(2024, 12, 30), date(2024, 12, 31)}
    assert set(va.day) == {date(2025, 1, 2), date(2025, 12, 31)}      # 2025-01-01 purged
    assert set(te.day) == {date(2026, 1, 2)}                          # 2026-01-01 purged
    assert not (set(tr.day) & set(va.day)) and not (set(va.day) & set(te.day))
    assert tr.decision_ts.is_monotonic_increasing


def test_split_drops_labels_past_period_end():
    df = _frame([date(2024, 12, 31), date(2025, 6, 2)])
    df.loc[df.day == date(2024, 12, 31), "exit_ts"] = datetime(2025, 1, 1, 9, 20, tzinfo=IST)
    tr, va, _ = split_by_time(df, date(2024, 12, 31), date(2025, 12, 31), purge_days=0)
    assert tr.empty and len(va) == 3


def _md():
    md = FakeMarketData()
    for d in (date(2026, 11, 17), date(2026, 11, 18)):
        md.add_day("NIFTY", d, 375, lambda k, t, i: 100.0 + (i % 7))
    return md


def test_build_dataset_caches_days(settings, tmp_path, monkeypatch):
    calls = []
    real = ds.build_labels

    def spy(*a, **kw):
        calls.append(a[2])
        return real(*a, **kw)

    monkeypatch.setattr(ds, "build_labels", spy)
    md = _md()
    first = build_dataset(md, "NIFTY", date(2026, 11, 17), date(2026, 11, 19), settings, 65, tmp_path)
    assert len(calls) == 2 and 2 * 60 * 6 <= len(first) <= 2 * 63 * 6  # fake data lacks VIX/IV: early rows filtered
    calls.clear()
    second = build_dataset(md, "NIFTY", date(2026, 11, 17), date(2026, 11, 19), settings, 65, tmp_path)
    assert calls == [] and len(second) == len(first)


def test_dataset_has_no_lookahead_columns(settings, tmp_path):
    df = build_dataset(_md(), "NIFTY", date(2026, 11, 17), date(2026, 11, 19), settings, 65, tmp_path)
    assert not set(FEATURE_COLUMNS) & set(LABEL_ONLY_COLUMNS)
    assert set(FEATURE_COLUMNS) <= set(df.columns) and "net_return" in df.columns and "day" in df.columns


def test_cache_rebuilds_when_rules_change(settings, tmp_path, monkeypatch):
    from dataclasses import replace
    calls = []
    real = ds.build_labels
    monkeypatch.setattr(ds, "build_labels", lambda *a, **kw: (calls.append(1), real(*a, **kw))[1])
    md = _md()
    build_dataset(md, "NIFTY", date(2026, 11, 17), date(2026, 11, 19), settings, 65, tmp_path)
    calls.clear()
    changed = replace(settings, risk=replace(settings.risk, stop_loss_pct=30))
    build_dataset(md, "NIFTY", date(2026, 11, 17), date(2026, 11, 19), changed, 65, tmp_path)
    assert len(calls) == 2  # different rules -> different cache, recomputed
    calls.clear()
    build_dataset(md, "NIFTY", date(2026, 11, 17), date(2026, 11, 19), changed, 65, tmp_path)
    assert calls == []
