from dataclasses import replace
from datetime import date

import numpy as np

import optagent.ml.scalp_dataset as sd
from optagent.ml.pa_features import price_action_matrix
from optagent.ml.scalp_dataset import (DIRECTION_FEATURES, LABEL_COLUMNS_SCALP, SCALP_FEATURE_GROUPS,
                                       build_scalp_dataset, scalp_cache_key)
from tests.test_engine import FakeMarketData

D0, D1 = date(2026, 11, 16), date(2026, 11, 17)


def _md():
    md = FakeMarketData()
    for d in (D0, D1):
        md.add_day("NIFTY", d, 375, lambda k, t, i: 120.0 + (i % 9), spot=25010.0)
    return md


def test_rows_per_day_316(scalp_settings, tmp_path):
    df = build_scalp_dataset(_md(), "NIFTY", D0, date(2026, 11, 18), scalp_settings, 65, tmp_path)
    assert df.groupby("day").size().to_dict() == {D0: 316, D1: 316}
    assert set(DIRECTION_FEATURES) <= set(df.columns) and "dir_30" in df.columns and "ce_net" in df.columns


def test_cache_key_changes_with_scalp_settings(scalp_settings, tmp_path, monkeypatch):
    other = replace(scalp_settings, risk=replace(scalp_settings.risk, stop_points=12))
    assert scalp_cache_key(scalp_settings, 65) != scalp_cache_key(other, 65)
    calls = []
    real = sd.trade_labels
    monkeypatch.setattr(sd, "trade_labels", lambda *a, **kw: (calls.append(1), real(*a, **kw))[1])
    md = _md()
    build_scalp_dataset(md, "NIFTY", D0, date(2026, 11, 18), scalp_settings, 65, tmp_path)
    build_scalp_dataset(md, "NIFTY", D0, date(2026, 11, 18), scalp_settings, 65, tmp_path)
    assert len(calls) == 2  # second run fully cached
    build_scalp_dataset(md, "NIFTY", D0, date(2026, 11, 18), other, 65, tmp_path)
    assert len(calls) == 4  # different rules -> recomputed


def test_no_label_columns_in_feature_groups():
    features = {c for cols in SCALP_FEATURE_GROUPS.values() for c in cols}
    assert not features & set(LABEL_COLUMNS_SCALP)
    assert set(DIRECTION_FEATURES) <= features


def test_dataset_row_matches_component_functions(scalp_settings, tmp_path):
    md = _md()
    df = build_scalp_dataset(md, "NIFTY", D0, date(2026, 11, 18), scalp_settings, 65, tmp_path)
    pa = price_action_matrix(md.index_bars("NIFTY", D1), md.index_bars("NIFTY", D0), None)
    row = df[(df.day == D1)].iloc[45]                     # 10:15
    minute = 15 + 45                                      # bars start 09:15; decisions start 09:30
    cols = SCALP_FEATURE_GROUPS["price_action"]
    np.testing.assert_allclose(row[cols].to_numpy(float), pa.iloc[minute][cols].to_numpy(float), equal_nan=True)


def test_label_names_never_collide_with_features(scalp_settings, tmp_path):
    df = build_scalp_dataset(_md(), "NIFTY", D0, date(2026, 11, 18), scalp_settings, 65, tmp_path)
    assert not [c for c in df.columns if c.endswith("_x") or c.endswith("_y")]  # no merge-suffixed duplicates
