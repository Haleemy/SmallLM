"""
Schema manifest builder — creates and persists a JSON manifest describing
every table in the MIMIC-IV demo: columns, types, descriptions, primary keys,
and foreign key relationships. This manifest is the single source of truth
for Tier 1 (schema) corpus generation.
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from data_prep.config import (
    SCHEMA_MANIFEST_PATH,
    COLUMN_DESCRIPTIONS,
    TABLE_DESCRIPTIONS,
    HOSP_TABLES,
    ICU_TABLES,
)
from data_prep.ingest import get_table_module, get_linked_tables

logger = logging.getLogger(__name__)

# ─── Known primary keys per table (from MIMIC-IV documentation) ───
# These override the heuristic PK detection in ingest.py.
KNOWN_PRIMARY_KEYS = {
    "patients": ["subject_id"],
    "admissions": ["hadm_id"],
    "transfers": ["transfer_id"],
    "diagnoses_icd": ["hadm_id", "seq_num", "icd_code"],  # composite
    "d_icd_diagnoses": ["icd_code", "icd_version"],       # composite
    "procedures_icd": ["hadm_id", "seq_num", "icd_code"],  # composite
    "d_icd_procedures": ["icd_code", "icd_version"],       # composite
    "labevents": ["labevent_id"],
    "d_labitems": ["itemid"],
    "prescriptions": ["subject_id", "hadm_id", "pharmacy_id", "starttime", "drug"],  # no single PK
    "pharmacy": ["pharmacy_id"],
    "emar": ["emar_id"],
    "emar_detail": ["emar_id", "parent_field_ordinal"],    # composite
    "microbiologyevents": ["micro_specimen_id"],
    "icustays": ["stay_id"],
    "chartevents": ["subject_id", "hadm_id", "stay_id", "charttime", "itemid"],  # no single PK
    "d_items": ["itemid"],
    "inputevents": ["subject_id", "hadm_id", "stay_id", "starttime", "itemid"],
    "outputevents": ["subject_id", "hadm_id", "stay_id", "charttime", "itemid"],
    "procedureevents": ["subject_id", "hadm_id", "stay_id", "starttime", "itemid"],
    "datetimeevents": ["subject_id", "hadm_id", "stay_id", "charttime", "itemid"],
    "drgcodes": ["hadm_id", "drg_type", "drg_code"],       # composite
    "services": ["hadm_id", "transfertime"],                # composite
    "hcpcsevents": ["hadm_id", "hcpcs_cd", "seq_num"],     # composite
    "d_hcpcs": ["code"],
    "omr": ["subject_id", "chartdate", "result_name"],      # composite
    "poe": ["poe_id"],
    "poe_detail": ["poe_id", "field_name"],                 # composite
    "provider": ["provider_id"],
}

# ─── Known foreign key relationships ───
# Format: {source_table: [{column, references_table, references_column}, ...]}
KNOWN_FOREIGN_KEYS = {
    "admissions": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
    ],
    "transfers": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
    ],
    "diagnoses_icd": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
    ],
    "procedures_icd": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
    ],
    "labevents": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
        {"column": "itemid", "references_table": "d_labitems", "references_column": "itemid"},
    ],
    "prescriptions": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
        {"column": "pharmacy_id", "references_table": "pharmacy", "references_column": "pharmacy_id"},
    ],
    "pharmacy": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
    ],
    "emar": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
        {"column": "pharmacy_id", "references_table": "pharmacy", "references_column": "pharmacy_id"},
    ],
    "emar_detail": [
        {"column": "emar_id", "references_table": "emar", "references_column": "emar_id"},
    ],
    "microbiologyevents": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
    ],
    "icustays": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
    ],
    "chartevents": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
        {"column": "stay_id", "references_table": "icustays", "references_column": "stay_id"},
        {"column": "itemid", "references_table": "d_items", "references_column": "itemid"},
    ],
    "inputevents": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
        {"column": "stay_id", "references_table": "icustays", "references_column": "stay_id"},
        {"column": "itemid", "references_table": "d_items", "references_column": "itemid"},
    ],
    "outputevents": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
        {"column": "stay_id", "references_table": "icustays", "references_column": "stay_id"},
        {"column": "itemid", "references_table": "d_items", "references_column": "itemid"},
    ],
    "procedureevents": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
        {"column": "stay_id", "references_table": "icustays", "references_column": "stay_id"},
        {"column": "itemid", "references_table": "d_items", "references_column": "itemid"},
    ],
    "datetimeevents": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
        {"column": "stay_id", "references_table": "icustays", "references_column": "stay_id"},
        {"column": "itemid", "references_table": "d_items", "references_column": "itemid"},
    ],
    "drgcodes": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
    ],
    "services": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
    ],
    "hcpcsevents": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
    ],
    "omr": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
    ],
    "poe": [
        {"column": "subject_id", "references_table": "patients", "references_column": "subject_id"},
        {"column": "hadm_id", "references_table": "admissions", "references_column": "hadm_id"},
    ],
    "poe_detail": [
        {"column": "poe_id", "references_table": "poe", "references_column": "poe_id"},
    ],
}


def build_schema_manifest(
    tables: Dict[str, pd.DataFrame],
    reports: Dict[str, dict],
    output_path: Optional[Path] = None,
) -> dict:
    """
    Build a comprehensive schema manifest from loaded tables and inspection reports.

    Args:
        tables: Dict of table_name -> DataFrame
        reports: Dict of table_name -> inspection report (from ingest.inspect_all_tables)
        output_path: Where to save the manifest JSON (default: SCHEMA_MANIFEST_PATH)

    Returns:
        The manifest dict
    """
    output_path = output_path or SCHEMA_MANIFEST_PATH

    manifest = {
        "dataset": "MIMIC-IV Clinical Database Demo",
        "version": "2.2",
        "description": (
            "De-identified electronic health records for 100 patients admitted "
            "to Beth Israel Deaconess Medical Center. Includes hospital-wide "
            "(hosp) and ICU-specific (icu) data modules."
        ),
        "modules": {
            "hosp": "Hospital-wide electronic health record data",
            "icu": "Intensive Care Unit clinical information system data (MetaVision)",
        },
        "tables": {},
    }

    for table_name in sorted(tables.keys()):
        df = tables[table_name]
        report = reports.get(table_name, {})
        module = get_table_module(table_name)

        # Build column definitions
        columns = []
        for col in df.columns:
            col_desc = COLUMN_DESCRIPTIONS.get(col, "")
            col_info = {
                "name": col,
                "dtype": str(df[col].dtype),
                "description": col_desc,
                "nullable": bool(df[col].isnull().any()),
                "n_unique": int(df[col].nunique()),
            }
            columns.append(col_info)

        # Determine primary key
        primary_key = KNOWN_PRIMARY_KEYS.get(
            table_name,
            report.get("primary_key_candidates", [])
        )

        # Determine foreign keys
        foreign_keys = KNOWN_FOREIGN_KEYS.get(table_name, [])

        # Table description
        description = TABLE_DESCRIPTIONS.get(table_name, "")

        manifest["tables"][table_name] = {
            "module": module,
            "description": description,
            "row_count": len(df),
            "columns": columns,
            "primary_key": primary_key,
            "foreign_keys": foreign_keys,
        }

    # Save manifest
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info(f"Schema manifest saved to {output_path}")
    logger.info(f"  Tables: {len(manifest['tables'])}")
    logger.info(
        f"  Total columns: "
        f"{sum(len(t['columns']) for t in manifest['tables'].values())}"
    )
    logger.info(
        f"  Total FK relationships: "
        f"{sum(len(t['foreign_keys']) for t in manifest['tables'].values())}"
    )

    return manifest


def load_schema_manifest(path: Optional[Path] = None) -> dict:
    """Load a previously saved schema manifest from JSON."""
    path = path or SCHEMA_MANIFEST_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_all_fk_edges(manifest: dict) -> List[dict]:
    """
    Extract all foreign key edges from the manifest as a flat list.
    Each edge: {source_table, source_column, target_table, target_column}
    """
    edges = []
    for table_name, table_info in manifest["tables"].items():
        for fk in table_info.get("foreign_keys", []):
            edges.append({
                "source_table": table_name,
                "source_column": fk["column"],
                "target_table": fk["references_table"],
                "target_column": fk["references_column"],
            })
    return edges


def get_table_names(manifest: dict) -> List[str]:
    """Get all table names from the manifest."""
    return sorted(manifest["tables"].keys())


def get_table_info(manifest: dict, table_name: str) -> Optional[dict]:
    """Get info for a specific table from the manifest."""
    return manifest["tables"].get(table_name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from data_prep.ingest import load_all_tables, inspect_all_tables

    print("Loading tables...")
    tables = load_all_tables()
    print(f"Loaded {len(tables)} tables.")

    print("Inspecting tables...")
    reports = inspect_all_tables(tables)

    print("Building schema manifest...")
    manifest = build_schema_manifest(tables, reports)
    print(f"Manifest saved with {len(manifest['tables'])} tables.")
