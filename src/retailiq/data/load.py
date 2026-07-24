"""
Data ingestion module using DuckDB and pandas to load Olist CSV datasets.
"""

from pathlib import Path

import duckdb
import pandas as pd

from retailiq.config import OLIST_FILES, RAW_DATA_DIR


def check_raw_data_exists(raw_dir: Path = RAW_DATA_DIR) -> bool:
    """Checks if all required Olist CSV files are present in the target directory."""
    for key, filename in OLIST_FILES.items():
        filepath = raw_dir / filename
        if not filepath.exists():
            return False
    return True


def load_table_duckdb(table_name: str, raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Loads a specific Olist dataset using DuckDB SQL query for speed."""
    if table_name not in OLIST_FILES:
        raise ValueError(f"Unknown table name: {table_name}. Valid names: {list(OLIST_FILES.keys())}")

    filename = OLIST_FILES[table_name]
    filepath = raw_dir / filename

    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    conn = duckdb.connect()
    # DuckDB read_csv_auto handles typing and fast parsing
    df = conn.execute(f"SELECT * FROM read_csv_auto('{filepath.as_posix()}')").df()
    conn.close()
    return df


def load_all_raw_data(raw_dir: Path = RAW_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Loads all 9 Olist tables into a dictionary of DataFrames."""
    data = {}
    for table_name in OLIST_FILES:
        data[table_name] = load_table_duckdb(table_name, raw_dir=raw_dir)
    return data
