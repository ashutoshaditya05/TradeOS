from datetime import date, datetime

import pandas as pd
import pytest

from optagent.storage import ParquetStore
from tests.conftest import IST

PART = {"idx": "NIFTY", "day": "2026-11-16"}


def _df(n: int = 2, minute: int = 15) -> pd.DataFrame:
    return pd.DataFrame({
        "ts": [datetime(2026, 11, 16, 9, minute + i, tzinfo=IST) for i in range(n)],
        "underlying": ["NIFTY"] * n,
        "expiry": [date(2026, 11, 17)] * n,
        "strike": [25650.0 + 50 * i for i in range(n)],
    })


def test_write_and_read_roundtrip(tmp_path):
    st = ParquetStore(tmp_path)
    df = _df()
    st.write(df, "snapshots", PART, "0915_20261117")
    out = st.read("snapshots", where="idx = 'NIFTY'")
    assert len(out) == 2 and (out.idx == "NIFTY").all() and (out.day == "2026-11-16").all()
    assert out.ts.iloc[0] == df.ts.iloc[0] and str(out.ts.dt.tz) == "Asia/Kolkata"
    assert out.expiry.iloc[0] == date(2026, 11, 17)


def test_write_path_layout(tmp_path):
    p = ParquetStore(tmp_path).write(_df(), "snapshots", PART, "0915_20261117")
    assert p == tmp_path / "snapshots" / "idx=NIFTY" / "day=2026-11-16" / "0915_20261117.parquet"


def test_write_refuses_overwrite(tmp_path):
    st = ParquetStore(tmp_path)
    st.write(_df(), "snapshots", PART, "a")
    with pytest.raises(FileExistsError):
        st.write(_df(), "snapshots", PART, "a")
    st.write(_df(3), "snapshots", PART, "a", overwrite=True)
    assert len(st.read("snapshots")) == 3


def test_empty_df_marks_done(tmp_path):
    st = ParquetStore(tmp_path)
    st.write(pd.DataFrame(columns=["ts", "strike"]), "rolling_1m", {"idx": "SENSEX"}, "x")
    assert st.exists("rolling_1m", {"idx": "SENSEX"}, "x")
    assert not st.exists("rolling_1m", {"idx": "SENSEX"}, "y")
    assert len(st.read("rolling_1m")) == 0


def test_empty_and_full_files_read_together(tmp_path):
    st = ParquetStore(tmp_path)
    st.write(pd.DataFrame(columns=list(_df().columns)), "rolling_1m", {"idx": "SENSEX"}, "empty")
    st.write(_df(), "rolling_1m", {"idx": "SENSEX"}, "full")
    assert len(st.read("rolling_1m")) == 2


def test_compact_merges_files(tmp_path):
    st = ParquetStore(tmp_path)
    for i in range(3):
        st.write(_df(1, 15 + i), "snapshots", PART, f"09{15 + i}")
    out = st.compact("snapshots", PART)
    folder = tmp_path / "snapshots" / "idx=NIFTY" / "day=2026-11-16"
    assert out == folder / "data.parquet"
    assert [p.name for p in folder.iterdir()] == ["data.parquet"]
    assert len(st.read("snapshots")) == 3
    st.compact("snapshots", PART)
    assert len(st.read("snapshots")) == 3


def test_compact_missing_partition_returns_none(tmp_path):
    assert ParquetStore(tmp_path).compact("snapshots", PART) is None


def test_read_missing_dataset_returns_empty(tmp_path):
    out = ParquetStore(tmp_path).read("nothing_here")
    assert isinstance(out, pd.DataFrame) and out.empty


def test_compact_handles_int_double_drift(tmp_path):
    st = ParquetStore(tmp_path)
    st.write(pd.DataFrame({"q": [1, 2]}), "snapshots", PART, "a")
    st.write(pd.DataFrame({"q": [3.5]}), "snapshots", PART, "b")
    st.compact("snapshots", PART)
    assert sorted(st.read("snapshots").q) == [1.0, 2.0, 3.5]


def test_compact_rerun_after_partial_delete_no_duplicates(tmp_path):
    st = ParquetStore(tmp_path)
    for i in range(3):
        st.write(_df(1, 15 + i), "snapshots", PART, f"09{15 + i}")
    folder = tmp_path / "snapshots" / "idx=NIFTY" / "day=2026-11-16"
    leftover = (folder / "0916.parquet").read_bytes()
    st.compact("snapshots", PART)
    (folder / "0916.parquet").write_bytes(leftover)  # a delete that failed (file locked) after the merge
    st.compact("snapshots", PART)
    assert len(st.read("snapshots")) == 3
    assert [p.name for p in folder.iterdir()] == ["data.parquet"]


def test_exists_true_for_compacted_name(tmp_path):
    st = ParquetStore(tmp_path)
    st.write(_df(1), "snapshots", PART, "0915_20261117")
    st.compact("snapshots", PART)
    assert st.exists("snapshots", PART, "0915_20261117")
    assert not st.exists("snapshots", PART, "0916_20261117")
