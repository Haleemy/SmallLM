"""
Data ingestion module — loads all MIMIC-IV Demo 2.2 CSV files,
inspects their structure, and provides a unified data access layer.
"""
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

from data_prep.config import (
    HOSP_DIR, ICU_DIR, HOSP_TABLES, ICU_TABLES
)

logger = logging.getLogger(__name__)


def discover_csv_files(directory: Path) -> Dict[str, Path]:
    """
    Discover all CSV (or CSV.GZ) files in a directory.
    Returns a dict mapping table name (stem) to file path.
    """
    files = {}
    if not directory.exists():
        logger.warning(f"Directory does not exist: {directory}")
        return files

    for f in sorted(directory.iterdir()):
        if f.suffix == ".csv":
            files[f.stem] = f
        elif f.suffix == ".gz" and f.stem.endswith(".csv"):
            # e.g., labevents.csv.gz -> labevents
            table_name = f.stem.replace(".csv", "")
            files[table_name] = f
    return files


def load_all_tables(
    hosp_dir: Optional[Path] = None,
    icu_dir: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Load all MIMIC-IV CSV tables into a dict of DataFrames.
    Handles both plain .csv and compressed .csv.gz files.

    Returns:
        Dict mapping table_name -> DataFrame
    """
    hosp_dir = hosp_dir or HOSP_DIR
    icu_dir = icu_dir or ICU_DIR

    tables = {}

    for module_name, directory in [("hosp", hosp_dir), ("icu", icu_dir)]:
        csv_files = discover_csv_files(directory)
        if not csv_files:
            logger.warning(f"No CSV files found in {directory}")
            continue

        for table_name, file_path in csv_files.items():
            try:
                df = pd.read_csv(file_path, low_memory=False)
                tables[table_name] = df
                logger.info(
                    f"Loaded {module_name}/{table_name}: "
                    f"{len(df)} rows, {len(df.columns)} columns"
                )
            except Exception as e:
                logger.error(f"Failed to load {file_path}: {e}")

    return tables


def inspect_table(df: pd.DataFrame, table_name: str) -> dict:
    """
    Inspect a single table and return a structured report.

    Returns:
        Dict with keys: table_name, row_count, columns (list of dicts),
        primary_key_candidates, null_rates
    """
    columns_info = []
    for col in df.columns:
        col_info = {
            "name": col,
            "dtype": str(df[col].dtype),
            "null_count": int(df[col].isnull().sum()),
            "null_rate": round(float(df[col].isnull().mean()), 4),
            "n_unique": int(df[col].nunique()),
            "sample_values": _get_sample_values(df[col]),
        }
        columns_info.append(col_info)

    # Detect primary key candidates: columns where n_unique == row_count
    # and column name ends with '_id' or is a known key pattern
    pk_candidates = []
    for col_info in columns_info:
        is_unique = col_info["n_unique"] == len(df) and col_info["null_count"] == 0
        is_id_like = col_info["name"].endswith("_id") or col_info["name"] in ("seq_num",)
        if is_unique and (is_id_like or len(df.columns) <= 5):
            pk_candidates.append(col_info["name"])

    # Detect foreign key candidates: columns ending with _id that are not unique
    fk_candidates = []
    for col_info in columns_info:
        name = col_info["name"]
        if name.endswith("_id") and name not in pk_candidates:
            fk_candidates.append(name)

    return {
        "table_name": table_name,
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": columns_info,
        "primary_key_candidates": pk_candidates,
        "foreign_key_candidates": fk_candidates,
    }


def _get_sample_values(series: pd.Series, n: int = 3) -> list:
    """Get up to n non-null sample values from a series, as strings."""
    non_null = series.dropna()
    if len(non_null) == 0:
        return []
    samples = non_null.head(n).tolist()
    return [str(s) for s in samples]


def inspect_all_tables(tables: Dict[str, pd.DataFrame]) -> Dict[str, dict]:
    """
    Inspect all loaded tables and return structured reports.
    Also prints a summary to the log.
    """
    reports = {}
    total_rows = 0

    logger.info("=" * 70)
    logger.info("MIMIC-IV Demo 2.2 — Table Inspection Report")
    logger.info("=" * 70)

    for table_name in sorted(tables.keys()):
        df = tables[table_name]
        report = inspect_table(df, table_name)
        reports[table_name] = report
        total_rows += report["row_count"]

        logger.info(
            f"\n  {table_name}: {report['row_count']} rows, "
            f"{report['column_count']} cols"
        )
        logger.info(f"    PK candidates: {report['primary_key_candidates']}")
        logger.info(f"    FK candidates: {report['foreign_key_candidates']}")

        # Log columns with high null rates
        high_null = [
            c for c in report["columns"]
            if c["null_rate"] > 0.5
        ]
        if high_null:
            logger.info(
                f"    High-null columns (>50%): "
                f"{[c['name'] for c in high_null]}"
            )

    logger.info(f"\nTotal: {len(tables)} tables, {total_rows} total rows")
    logger.info("=" * 70)

    return reports


def get_table_module(table_name: str) -> str:
    """Determine which module (hosp or icu) a table belongs to."""
    if table_name in ICU_TABLES:
        return "icu"
    elif table_name in HOSP_TABLES:
        return "hosp"
    else:
        # Check if it's a known table by looking at both lists
        return "unknown"


def get_linked_tables(
    table_name: str, reports: Dict[str, dict]
) -> Dict[str, list]:
    """
    For a given table, find other tables that share foreign key columns.
    Returns a dict: {fk_column: [list of tables that have this column as PK or column]}
    """
    if table_name not in reports:
        return {}

    report = reports[table_name]
    fk_cols = report["foreign_key_candidates"]
    links = {}

    for fk_col in fk_cols:
        linked = []
        for other_name, other_report in reports.items():
            if other_name == table_name:
                continue
            # Check if this FK column exists in the other table
            other_cols = [c["name"] for c in other_report["columns"]]
            if fk_col in other_cols:
                # Check if it's a PK in the other table
                is_pk = fk_col in other_report["primary_key_candidates"]
                linked.append({
                    "table": other_name,
                    "is_primary_key": is_pk,
                })
        if linked:
            links[fk_col] = linked

    return links


if __name__ == "__main__":
    # Quick test: load and inspect all tables
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    print("Loading all MIMIC-IV Demo 2.2 tables...")
    tables = load_all_tables()

    if not tables:
        print("ERROR: No tables loaded. Check that data/raw/hosp/ and data/raw/icu/ contain CSV files.")
    else:
        reports = inspect_all_tables(tables)
        print(f"\nSuccessfully inspected {len(reports)} tables.")
