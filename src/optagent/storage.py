"""Parquet store with Hive-style partition folders, read through DuckDB.

Layout: <root>/<dataset>/<k1>=<v1>/<k2>=<v2>/<name>.parquet
Partition keys used across the project: idx, day, flag, code. DataFrame columns
must never reuse those names.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

IST = "Asia/Kolkata"
COMPACT_NAME = "data"
# data.parquet remembers which minute files it already holds, so a re-run never merges them twice
# and exists() still answers True for them after compaction.
MERGED_KEY = b"optagent.merged_files"


class ParquetStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._merged_cache: dict[Path, tuple[int, frozenset[str]]] = {}

    def _merged_names(self, folder: Path) -> frozenset[str]:
        target = folder / f"{COMPACT_NAME}.parquet"
        try:
            mtime = target.stat().st_mtime_ns
        except FileNotFoundError:
            return frozenset()
        cached = self._merged_cache.get(target)
        if cached and cached[0] == mtime:
            return cached[1]
        meta = pq.read_schema(target).metadata or {}
        names = frozenset(json.loads(meta[MERGED_KEY])) if MERGED_KEY in meta else frozenset()
        self._merged_cache[target] = (mtime, names)
        return names

    def _folder(self, dataset: str, partition: dict[str, str]) -> Path:
        folder = self.root / dataset
        for key, value in partition.items():
            folder = folder / f"{key}={value}"
        return folder

    def _path(self, dataset: str, partition: dict[str, str], name: str) -> Path:
        return self._folder(dataset, partition) / f"{name}.parquet"

    def exists(self, dataset: str, partition: dict[str, str], name: str) -> bool:
        if self._path(dataset, partition, name).exists():
            return True
        return name in self._merged_names(self._folder(dataset, partition))

    def has_partition(self, dataset: str, partition: dict[str, str]) -> bool:
        folder = self._folder(dataset, partition)
        return folder.is_dir() and any(folder.glob("*.parquet"))

    def row_count(self, dataset: str, partition: dict[str, str], name: str) -> int:
        return pq.read_metadata(self._path(dataset, partition, name)).num_rows

    def delete_matching(self, dataset: str, partition: dict[str, str], pattern: str) -> int:
        """Delete files in one partition whose name matches a glob (without .parquet)."""
        removed = 0
        for f in self._folder(dataset, partition).glob(f"{pattern}.parquet"):
            f.unlink()
            removed += 1
        return removed

    def write(self, df: pd.DataFrame, dataset: str, partition: dict[str, str], name: str,
              overwrite: bool = False) -> Path:
        path = self._path(dataset, partition, name)
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
        return path

    def read(self, dataset: str, where: str | None = None) -> pd.DataFrame:
        folder = self.root / dataset
        if not folder.exists() or not any(folder.rglob("*.parquet")):
            return pd.DataFrame()
        pattern = (folder.as_posix() + "/**/*.parquet").replace("'", "''")
        sql = (f"SELECT * FROM read_parquet('{pattern}', hive_partitioning=true, "
               f"hive_types_autocast=false, union_by_name=true)")
        if where:
            sql += f" WHERE {where}"
        con = duckdb.connect()
        try:
            df = con.sql(sql).df(date_as_object=True)
        finally:
            con.close()
        for col in df.columns:
            if isinstance(df[col].dtype, pd.DatetimeTZDtype):
                df[col] = df[col].dt.tz_convert(IST)
        return df

    def compact(self, dataset: str, partition: dict[str, str]) -> Path | None:
        folder = self._folder(dataset, partition)
        if not folder.exists():
            return None
        target = folder / f"{COMPACT_NAME}.parquet"
        merged = set(self._merged_names(folder))
        sources = [f for f in sorted(folder.glob("*.parquet")) if f != target]
        to_merge = [f for f in sources if f.stem not in merged]
        leftovers = [f for f in sources if f.stem in merged]  # already inside data.parquet (failed delete)
        if to_merge:
            # ParquetFile.read() skips dataset discovery, ~50x faster than read_table() per file.
            tables = ([pq.ParquetFile(target).read()] if target.exists() else []) + [
                pq.ParquetFile(f).read() for f in to_merge]
            table = pa.concat_tables(tables, promote_options="permissive")
            merged |= {f.stem for f in to_merge}
            meta = dict(table.schema.metadata or {})
            meta[MERGED_KEY] = json.dumps(sorted(merged)).encode()
            tmp = target.with_name(target.name + ".tmp")
            pq.write_table(table.replace_schema_metadata(meta), tmp)
            os.replace(tmp, target)
        for f in to_merge + leftovers:
            f.unlink()
        return target if target.exists() else None
