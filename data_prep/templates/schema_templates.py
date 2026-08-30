"""
Verbalization templates for Tier 1 (schema knowledge).
Each function generates a different phrasing/style of describing
a table's purpose, columns, keys, and relationships.
"""
from typing import List, Dict, Optional
import random


def _format_column_list(columns: List[dict], max_cols: int = 15) -> str:
    """Format a list of column dicts into a readable string."""
    items = []
    for col in columns[:max_cols]:
        desc = col.get("description", "")
        if desc:
            items.append(f"`{col['name']}` ({desc})")
        else:
            items.append(f"`{col['name']}`")
    suffix = ""
    if len(columns) > max_cols:
        suffix = f", and {len(columns) - max_cols} more columns"
    return ", ".join(items) + suffix


def _format_pk(primary_key) -> str:
    """Format primary key info into a readable string."""
    if isinstance(primary_key, list):
        if len(primary_key) == 1:
            return f"`{primary_key[0]}`"
        else:
            return "a composite key of " + ", ".join(f"`{k}`" for k in primary_key)
    return f"`{primary_key}`"


def _format_fk_list(foreign_keys: List[dict]) -> str:
    """Format foreign keys into a readable description."""
    if not foreign_keys:
        return "This table has no foreign key relationships."

    parts = []
    for fk in foreign_keys:
        parts.append(
            f"`{fk['column']}` references `{fk['references_table']}.{fk['references_column']}`"
        )
    return "; ".join(parts)


# ─── Pretrain text templates (5 styles per table) ───

def template_formal(table_name: str, table_info: dict) -> str:
    """Style 1: Formal/technical database documentation style."""
    desc = table_info.get("description", f"Table {table_name}")
    module = table_info.get("module", "unknown")
    columns = table_info.get("columns", [])
    pk = table_info.get("primary_key", [])
    fks = table_info.get("foreign_keys", [])
    row_count = table_info.get("row_count", 0)

    text = (
        f"The `{table_name}` table belongs to the {module} module of the MIMIC-IV "
        f"Clinical Database. {desc} In this demo dataset, it contains {row_count} rows. "
        f"Its primary key is {_format_pk(pk)}. "
        f"The table has {len(columns)} columns: {_format_column_list(columns)}. "
    )
    if fks:
        text += f"Foreign key relationships: {_format_fk_list(fks)}."
    return text


def template_conversational(table_name: str, table_info: dict) -> str:
    """Style 2: Conversational/explanatory style."""
    desc = table_info.get("description", "")
    module = table_info.get("module", "unknown")
    columns = table_info.get("columns", [])
    pk = table_info.get("primary_key", [])
    fks = table_info.get("foreign_keys", [])

    text = (
        f"If you want to look at data stored in `{table_name}`, here is what you need to know. "
        f"This table is part of the {module} module and it {desc.lower() if desc else 'stores clinical data'}. "
        f"Each row is uniquely identified by {_format_pk(pk)}. "
    )
    if fks:
        fk_desc = []
        for fk in fks:
            fk_desc.append(
                f"the `{fk['column']}` column links it to the `{fk['references_table']}` table"
            )
        text += "To connect this table to others, " + ", and ".join(fk_desc) + ". "

    key_cols = [c for c in columns if c.get("description")][:8]
    if key_cols:
        text += "Some of its key columns include: " + ", ".join(
            f"`{c['name']}` which stores {c['description'].lower()}"
            for c in key_cols
        ) + "."
    return text


def template_column_focused(table_name: str, table_info: dict) -> str:
    """Style 3: Column-by-column listing style."""
    desc = table_info.get("description", "")
    columns = table_info.get("columns", [])
    pk = table_info.get("primary_key", [])
    row_count = table_info.get("row_count", 0)

    text = f"The `{table_name}` table ({row_count} rows in this demo) "
    if desc:
        text += f"— {desc} "
    text += f"— has the following columns:\n"

    for col in columns:
        dtype = col.get("dtype", "unknown")
        col_desc = col.get("description", "no description available")
        nullable = "nullable" if col.get("nullable") else "not nullable"
        text += f"  - `{col['name']}` (type: {dtype}, {nullable}): {col_desc}\n"

    text += f"The primary key is {_format_pk(pk)}."
    return text


def template_relationship_focused(table_name: str, table_info: dict) -> str:
    """Style 4: Emphasizes how this table connects to others."""
    desc = table_info.get("description", "")
    module = table_info.get("module", "unknown")
    fks = table_info.get("foreign_keys", [])
    pk = table_info.get("primary_key", [])

    text = (
        f"In the MIMIC-IV database, the `{table_name}` table (in the {module} module) "
        f"is connected to other tables through its foreign key relationships. "
    )
    if desc:
        text += f"This table {desc.lower()} "

    if fks:
        text += "Here is how it connects to the rest of the database: "
        for fk in fks:
            ref_table = fk["references_table"]
            text += (
                f"The `{fk['column']}` column in `{table_name}` corresponds to "
                f"`{fk['references_column']}` in the `{ref_table}` table, "
                f"allowing you to join `{table_name}` with `{ref_table}`. "
            )
    else:
        text += (
            "This is a standalone table (typically a dictionary/lookup table) "
            "with no outgoing foreign key relationships. Other tables reference it."
        )

    text += f" The primary key of `{table_name}` is {_format_pk(pk)}."
    return text


def template_purpose_framing(table_name: str, table_info: dict) -> str:
    """Style 5: Purpose/use-case oriented framing."""
    desc = table_info.get("description", "")
    module = table_info.get("module", "unknown")
    columns = table_info.get("columns", [])
    pk = table_info.get("primary_key", [])
    fks = table_info.get("foreign_keys", [])
    row_count = table_info.get("row_count", 0)

    # Determine if this is a dictionary table
    is_dict = table_name.startswith("d_")

    if is_dict:
        text = (
            f"The `{table_name}` table serves as a dictionary or lookup table in "
            f"the MIMIC-IV {module} module. {desc} "
            f"It contains {row_count} entries that map coded identifiers to "
            f"human-readable descriptions. Other tables reference this dictionary "
            f"to decode their coded values."
        )
    else:
        text = (
            f"When working with the MIMIC-IV database, the `{table_name}` table "
            f"(in the {module} module) is essential for understanding "
        )
        # Customize based on common tables
        purpose_map = {
            "patients": "patient demographics and basic information",
            "admissions": "hospital admission details, discharge information, and administrative data",
            "icustays": "intensive care unit stays, including which unit the patient was in and how long they stayed",
            "labevents": "laboratory test results and their associated values, units, and reference ranges",
            "prescriptions": "medication orders, including drug names, doses, routes, and timing",
            "chartevents": "high-frequency clinical observations charted during ICU stays, such as vital signs",
            "diagnoses_icd": "the diagnoses assigned to each hospital admission using ICD codes",
            "procedures_icd": "the procedures performed during each hospital admission using ICD codes",
            "transfers": "patient movements between different care units within the hospital",
            "microbiologyevents": "microbiology culture orders and their results, including organisms and sensitivities",
        }
        purpose = purpose_map.get(table_name, desc.lower() if desc else "clinical data")
        text += f"{purpose}. "
        text += f"This table has {row_count} rows and is identified by {_format_pk(pk)}."

    if fks:
        fk_tables = list(set(fk["references_table"] for fk in fks))
        text += f" It can be joined with: {', '.join(f'`{t}`' for t in fk_tables)}."

    return text


# ─── QA pair templates ───

def generate_schema_qa_pairs(table_name: str, table_info: dict) -> List[dict]:
    """
    Generate QA pairs about a table's schema.
    Returns list of dicts with 'question', 'answer', 'qa_type', 'phrasing_variant'.
    """
    qa_pairs = []
    pk = table_info.get("primary_key", [])
    desc = table_info.get("description", "")
    module = table_info.get("module", "")
    columns = table_info.get("columns", [])
    fks = table_info.get("foreign_keys", [])
    row_count = table_info.get("row_count", 0)

    # ── Primary key questions ──
    pk_str = _format_pk(pk)

    qa_pairs.append({
        "question": f"What is the primary key of the `{table_name}` table?",
        "answer": f"The primary key of the `{table_name}` table is {pk_str}.",
        "qa_type": "primary_key",
        "phrasing_variant": 1,
    })
    qa_pairs.append({
        "question": f"How is each row uniquely identified in `{table_name}`?",
        "answer": f"Each row in `{table_name}` is uniquely identified by {pk_str}.",
        "qa_type": "primary_key",
        "phrasing_variant": 2,
    })
    qa_pairs.append({
        "question": f"Which column or columns serve as the unique identifier in the {table_name} table?",
        "answer": f"The unique identifier for the {table_name} table is {pk_str}.",
        "qa_type": "primary_key",
        "phrasing_variant": 3,
    })

    # ── Table purpose questions ──
    if desc:
        qa_pairs.append({
            "question": f"What does the `{table_name}` table store?",
            "answer": f"The `{table_name}` table {desc.lower()}",
            "qa_type": "table_purpose",
            "phrasing_variant": 1,
        })
        qa_pairs.append({
            "question": f"What is the purpose of the {table_name} table in MIMIC-IV?",
            "answer": f"In MIMIC-IV, the {table_name} table {desc.lower()}",
            "qa_type": "table_purpose",
            "phrasing_variant": 2,
        })
        qa_pairs.append({
            "question": f"Can you describe what information is found in `{table_name}`?",
            "answer": f"The `{table_name}` table {desc.lower()}",
            "qa_type": "table_purpose",
            "phrasing_variant": 3,
        })

    # ── Module questions ──
    qa_pairs.append({
        "question": f"Which module does the `{table_name}` table belong to?",
        "answer": f"The `{table_name}` table belongs to the {module} module.",
        "qa_type": "table_module",
        "phrasing_variant": 1,
    })
    qa_pairs.append({
        "question": f"Is `{table_name}` part of the hosp or icu module?",
        "answer": f"`{table_name}` is part of the {module} module.",
        "qa_type": "table_module",
        "phrasing_variant": 2,
    })

    # ── Row count questions ──
    qa_pairs.append({
        "question": f"How many rows does the `{table_name}` table have in this demo dataset?",
        "answer": f"The `{table_name}` table has {row_count} rows in this demo dataset.",
        "qa_type": "row_count",
        "phrasing_variant": 1,
    })
    qa_pairs.append({
        "question": f"What is the size of the {table_name} table?",
        "answer": f"The {table_name} table contains {row_count} rows.",
        "qa_type": "row_count",
        "phrasing_variant": 2,
    })

    # ── Column listing questions ──
    col_names = [c["name"] for c in columns]
    col_list_str = ", ".join(f"`{c}`" for c in col_names)
    qa_pairs.append({
        "question": f"What columns does the `{table_name}` table have?",
        "answer": f"The `{table_name}` table has {len(columns)} columns: {col_list_str}.",
        "qa_type": "column_list",
        "phrasing_variant": 1,
    })
    qa_pairs.append({
        "question": f"List all the fields in the {table_name} table.",
        "answer": f"The {table_name} table contains the following {len(columns)} fields: {col_list_str}.",
        "qa_type": "column_list",
        "phrasing_variant": 2,
    })

    # ── Foreign key relationship questions ──
    for fk in fks:
        ref_table = fk["references_table"]
        ref_col = fk["references_column"]
        fk_col = fk["column"]

        qa_pairs.append({
            "question": f"How are `{table_name}` and `{ref_table}` related?",
            "answer": (
                f"The `{table_name}` table is related to `{ref_table}` through the "
                f"`{fk_col}` column, which references `{ref_table}.{ref_col}`."
            ),
            "qa_type": "foreign_key",
            "phrasing_variant": 1,
        })
        qa_pairs.append({
            "question": f"What links the {table_name} table to the {ref_table} table?",
            "answer": (
                f"The {table_name} table links to {ref_table} via the `{fk_col}` column, "
                f"which corresponds to `{ref_col}` in the {ref_table} table."
            ),
            "qa_type": "foreign_key",
            "phrasing_variant": 2,
        })
        qa_pairs.append({
            "question": (
                f"If I have a `{fk_col}` value from the {table_name} table, "
                f"which table can I look up for more details?"
            ),
            "answer": (
                f"You can look up the `{ref_table}` table using the `{fk_col}` value "
                f"from {table_name}, matching it against `{ref_table}.{ref_col}`."
            ),
            "qa_type": "foreign_key",
            "phrasing_variant": 3,
        })

    return qa_pairs


def generate_cross_table_qa(manifest: dict) -> List[dict]:
    """
    Generate QA pairs about cross-table relationships and general schema knowledge.
    These are not specific to a single table.
    """
    qa_pairs = []
    tables = manifest["tables"]
    table_names = sorted(tables.keys())

    # ── "Which table stores X?" questions ──
    store_questions = {
        "lab test results": "labevents",
        "patient demographics": "patients",
        "hospital admissions": "admissions",
        "ICD diagnosis codes": "diagnoses_icd",
        "ICD procedure codes": "procedures_icd",
        "ICU stay information": "icustays",
        "vital signs and charted observations": "chartevents",
        "medication prescriptions": "prescriptions",
        "microbiology culture results": "microbiologyevents",
        "patient transfers between care units": "transfers",
        "lab test definitions and names": "d_labitems",
        "ICD diagnosis code definitions": "d_icd_diagnoses",
        "ICD procedure code definitions": "d_icd_procedures",
        "charted item definitions and names": "d_items",
        "DRG billing codes": "drgcodes",
        "hospital services assigned to patients": "services",
        "fluid inputs in the ICU": "inputevents",
        "patient outputs in the ICU": "outputevents",
        "pharmacy dispensing records": "pharmacy",
        "medication administration records": "emar",
        "provider order entries": "poe",
    }

    for what, table in store_questions.items():
        if table in tables:
            qa_pairs.append({
                "question": f"Which table stores {what}?",
                "answer": f"The `{table}` table stores {what}.",
                "qa_type": "table_lookup",
                "phrasing_variant": 1,
                "source_tables": [table],
            })
            qa_pairs.append({
                "question": f"Where can I find {what} in MIMIC-IV?",
                "answer": f"{what.capitalize()} can be found in the `{table}` table.",
                "qa_type": "table_lookup",
                "phrasing_variant": 2,
                "source_tables": [table],
            })

    # ── Total table count questions ──
    qa_pairs.append({
        "question": "How many tables are in the MIMIC-IV demo dataset?",
        "answer": f"The MIMIC-IV demo dataset contains {len(table_names)} tables.",
        "qa_type": "dataset_overview",
        "phrasing_variant": 1,
        "source_tables": [],
    })
    qa_pairs.append({
        "question": "What tables are available in this MIMIC-IV demo database?",
        "answer": (
            f"This MIMIC-IV demo database contains {len(table_names)} tables: "
            f"{', '.join(f'`{t}`' for t in table_names)}."
        ),
        "qa_type": "dataset_overview",
        "phrasing_variant": 2,
        "source_tables": [],
    })

    # ── Module questions ──
    hosp_tables = [t for t, info in tables.items() if info.get("module") == "hosp"]
    icu_tables = [t for t, info in tables.items() if info.get("module") == "icu"]

    qa_pairs.append({
        "question": "Which tables belong to the hosp module?",
        "answer": (
            f"The hosp module contains {len(hosp_tables)} tables: "
            f"{', '.join(f'`{t}`' for t in sorted(hosp_tables))}."
        ),
        "qa_type": "module_membership",
        "phrasing_variant": 1,
        "source_tables": hosp_tables,
    })
    qa_pairs.append({
        "question": "Which tables belong to the icu module?",
        "answer": (
            f"The icu module contains {len(icu_tables)} tables: "
            f"{', '.join(f'`{t}`' for t in sorted(icu_tables))}."
        ),
        "qa_type": "module_membership",
        "phrasing_variant": 1,
        "source_tables": icu_tables,
    })

    # ── Dictionary table questions ──
    dict_tables = [t for t in table_names if t.startswith("d_")]
    qa_pairs.append({
        "question": "What are the dictionary tables in MIMIC-IV?",
        "answer": (
            f"The dictionary (lookup) tables in MIMIC-IV are: "
            f"{', '.join(f'`{t}`' for t in dict_tables)}. "
            f"These tables map coded identifiers to human-readable descriptions."
        ),
        "qa_type": "dictionary_tables",
        "phrasing_variant": 1,
        "source_tables": dict_tables,
    })
    qa_pairs.append({
        "question": "Which tables provide human-readable definitions for coded values?",
        "answer": (
            f"The dictionary tables that map codes to readable definitions are: "
            f"{', '.join(f'`{t}`' for t in dict_tables)}."
        ),
        "qa_type": "dictionary_tables",
        "phrasing_variant": 2,
        "source_tables": dict_tables,
    })

    # ── Linking ID questions ──
    qa_pairs.append({
        "question": "What is `subject_id` used for in MIMIC-IV?",
        "answer": (
            "`subject_id` is the unique patient identifier in MIMIC-IV. "
            "It links patient-level data across all tables, connecting demographics "
            "in `patients` to admissions, diagnoses, lab results, prescriptions, and more."
        ),
        "qa_type": "identifier_purpose",
        "phrasing_variant": 1,
        "source_tables": [],
    })
    qa_pairs.append({
        "question": "What is `hadm_id` and how is it used?",
        "answer": (
            "`hadm_id` is the unique hospital admission identifier. "
            "Each hospital admission for a patient gets a unique `hadm_id`. "
            "It links admission-level data across tables like `diagnoses_icd`, "
            "`procedures_icd`, `prescriptions`, `labevents`, and others."
        ),
        "qa_type": "identifier_purpose",
        "phrasing_variant": 1,
        "source_tables": [],
    })
    qa_pairs.append({
        "question": "What does `stay_id` represent in the MIMIC-IV database?",
        "answer": (
            "`stay_id` is the unique ICU stay identifier. Each ICU stay within "
            "a hospital admission gets its own `stay_id`. It is used in the icu module "
            "tables like `chartevents`, `inputevents`, `outputevents`, and `icustays` "
            "to link observations to specific ICU stays."
        ),
        "qa_type": "identifier_purpose",
        "phrasing_variant": 1,
        "source_tables": [],
    })

    # ── Patient count ──
    if "patients" in tables:
        n_patients = tables["patients"]["row_count"]
        qa_pairs.append({
            "question": "How many patients are in this MIMIC-IV demo dataset?",
            "answer": f"This MIMIC-IV demo dataset contains {n_patients} patients.",
            "qa_type": "dataset_overview",
            "phrasing_variant": 3,
            "source_tables": ["patients"],
        })
        qa_pairs.append({
            "question": "What is the size of the patient cohort in this dataset?",
            "answer": f"The patient cohort consists of {n_patients} patients.",
            "qa_type": "dataset_overview",
            "phrasing_variant": 4,
            "source_tables": ["patients"],
        })

    return qa_pairs
