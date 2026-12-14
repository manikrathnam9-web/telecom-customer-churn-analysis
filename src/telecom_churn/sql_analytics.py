from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


def load_tables_to_sqlite(tables: dict[str, pd.DataFrame], database_path: Path) -> None:
    """Persist dataframes to SQLite for SQL-based analytics."""
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as conn:
        for table_name, frame in tables.items():
            frame.to_sql(table_name, conn, if_exists="replace", index=False)


def run_sql_scripts(database_path: Path, sql_dir: Path) -> dict[str, pd.DataFrame]:
    """Run every SQL script and return each result as a dataframe."""
    outputs: dict[str, pd.DataFrame] = {}
    with sqlite3.connect(database_path) as conn:
        for script_path in sorted(sql_dir.glob("*.sql")):
            query = script_path.read_text(encoding="utf-8")
            outputs[script_path.stem] = pd.read_sql_query(query, conn)
    return outputs
