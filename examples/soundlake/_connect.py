"""Open a DuckDB connection with the locally built extension loaded.

The extension loads only in the DuckDB version it was built for, so the
`duckdb` package in the venv has to be that version too. requirements.txt pins
it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data"
EXTENSION = ROOT / "build/extension/mlake/mlake.duckdb_extension"


def connect(database: str = ":memory:") -> duckdb.DuckDBPyConnection:
    if not EXTENSION.exists():
        sys.exit(f"{EXTENSION} is missing: run `pixi run build` in {ROOT}")
    con = duckdb.connect(database, config={"allow_unsigned_extensions": "true"})
    try:
        con.execute(f"LOAD '{EXTENSION}'")
    except duckdb.Error as e:
        sys.exit(f"could not load the extension into duckdb {duckdb.__version__}: {e}")
    return con


def require_data() -> Path:
    if not (DATA / "recordings.parquet").exists():
        sys.exit(f"no dataset in {DATA} — run `python generate.py` first")
    return DATA
