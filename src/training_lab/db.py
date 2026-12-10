"""DuckDB connection helper."""

from pathlib import Path

import duckdb

from training_lab.config import DB_PATH


def connect(
    path: Path | str | None = None, read_only: bool = False
) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection (defaults to data/training.duckdb)."""
    if path is None:
        path = DB_PATH
    if str(path) != ":memory:":
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path), read_only=read_only)


def scalar(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None):
    """First value of a query. Uses fetchall(): DuckDB 2 keeps a result open
    after fetchone(), which blocks later queries on the same connection."""
    return con.execute(sql, params or []).fetchall()[0][0]
