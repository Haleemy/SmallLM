"""
Tier 1 corpus generator — Schema/structural knowledge.
Reads the schema manifest and generates verbalized descriptions
and QA pairs for every table, column, key, and relationship.
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from data_prep.config import CORPUS_DIR, SCHEMA_MANIFEST_PATH
from data_prep.schema_manifest import load_schema_manifest, get_all_fk_edges
from data_prep.templates.schema_templates import (
    template_formal,
    template_conversational,
    template_column_focused,
    template_relationship_focused,
    template_purpose_framing,
    generate_schema_qa_pairs,
    generate_cross_table_qa,
)

logger = logging.getLogger(__name__)

# All 5 template functions, ordered by variant number
PRETRAIN_TEMPLATES = [
    (1, template_formal),
    (2, template_conversational),
    (3, template_column_focused),
    (4, template_relationship_focused),
    (5, template_purpose_framing),
]


def generate_tier1_pretrain(manifest: dict) -> List[dict]:
    """
    Generate Tier 1 pretrain text entries from the schema manifest.

    Returns:
        List of corpus entries, each a dict with keys:
        text, tier, type, source_tables, entity_ids, fact_type,
        phrasing_group, phrasing_variant
    """
    entries = []

    for table_name, table_info in manifest["tables"].items():
        for variant_num, template_fn in PRETRAIN_TEMPLATES:
            text = template_fn(table_name, table_info)
            entry = {
                "text": text.strip(),
                "tier": "tier1",
                "type": "pretrain_text",
                "source_tables": [table_name],
                "entity_ids": {},
                "fact_type": "schema_description",
                "phrasing_group": f"schema_{table_name}",
                "phrasing_variant": variant_num,
            }
            entries.append(entry)

    # Also generate a dataset-level overview
    table_names = sorted(manifest["tables"].keys())
    overview_texts = [
        (
            f"The MIMIC-IV Clinical Database Demo version 2.2 is a relational database "
            f"containing de-identified electronic health records for 100 patients admitted "
            f"to the Beth Israel Deaconess Medical Center. The database is organized into "
            f"two modules: 'hosp' (hospital-wide EHR data) and 'icu' (ICU clinical "
            f"information system data). It consists of {len(table_names)} tables: "
            f"{', '.join(f'`{t}`' for t in table_names)}."
        ),
        (
            f"MIMIC-IV Demo 2.2 is a publicly available subset of MIMIC-IV with 100 patients. "
            f"The data is organized into the hosp module (hospital-level data like admissions, "
            f"diagnoses, labs, prescriptions) and the icu module (intensive care data like "
            f"vitals, fluid inputs/outputs, procedures). Tables are linked by `subject_id` "
            f"(patient), `hadm_id` (admission), and `stay_id` (ICU stay)."
        ),
        (
            f"This MIMIC-IV demo database has {len(table_names)} tables across two modules. "
            f"The hosp module covers hospital-wide records including patient demographics, "
            f"admission information, billed diagnoses and procedures, laboratory test results, "
            f"medication prescriptions, microbiology cultures, and more. The icu module covers "
            f"ICU-specific observations including vital signs, fluid management, and bedside "
            f"procedures. Dictionary tables (prefixed with 'd_') provide human-readable "
            f"definitions for coded identifiers."
        ),
    ]

    for i, text in enumerate(overview_texts, 1):
        entries.append({
            "text": text.strip(),
            "tier": "tier1",
            "type": "pretrain_text",
            "source_tables": [],
            "entity_ids": {},
            "fact_type": "dataset_overview",
            "phrasing_group": "dataset_overview",
            "phrasing_variant": i,
        })

    logger.info(f"Generated {len(entries)} Tier 1 pretrain entries")
    return entries


def generate_tier1_qa(manifest: dict) -> List[dict]:
    """
    Generate Tier 1 QA pair entries from the schema manifest.

    Returns:
        List of corpus entries, each a dict with keys:
        question, answer, tier, type, source_tables, entity_ids,
        fact_type, phrasing_group, phrasing_variant
    """
    entries = []

    # Per-table QA pairs
    for table_name, table_info in manifest["tables"].items():
        qa_pairs = generate_schema_qa_pairs(table_name, table_info)
        for qa in qa_pairs:
            entry = {
                "question": qa["question"],
                "answer": qa["answer"],
                "tier": "tier1",
                "type": "qa_pair",
                "source_tables": [table_name],
                "entity_ids": {},
                "fact_type": qa["qa_type"],
                "phrasing_group": f"schema_{table_name}_{qa['qa_type']}",
                "phrasing_variant": qa["phrasing_variant"],
            }
            # For FK questions, add the referenced table to source_tables
            if qa["qa_type"] == "foreign_key":
                # Extract referenced table from the answer
                for fk in table_info.get("foreign_keys", []):
                    if fk["references_table"] in qa["answer"]:
                        entry["source_tables"].append(fk["references_table"])
                        break
            entries.append(entry)

    # Cross-table QA pairs
    cross_qa = generate_cross_table_qa(manifest)
    for qa in cross_qa:
        entry = {
            "question": qa["question"],
            "answer": qa["answer"],
            "tier": "tier1",
            "type": "qa_pair",
            "source_tables": qa.get("source_tables", []),
            "entity_ids": {},
            "fact_type": qa["qa_type"],
            "phrasing_group": f"cross_table_{qa['qa_type']}",
            "phrasing_variant": qa["phrasing_variant"],
        }
        entries.append(entry)

    logger.info(f"Generated {len(entries)} Tier 1 QA entries")
    return entries


def generate_tier1_corpus(
    manifest_path: Optional[Path] = None,
) -> tuple:
    """
    Generate the complete Tier 1 corpus (pretrain + QA).

    Returns:
        (pretrain_entries, qa_entries) tuple of lists
    """
    manifest = load_schema_manifest(manifest_path)
    pretrain = generate_tier1_pretrain(manifest)
    qa = generate_tier1_qa(manifest)
    return pretrain, qa


def save_tier1_corpus(
    pretrain_entries: List[dict],
    qa_entries: List[dict],
    output_dir: Optional[Path] = None,
):
    """Save Tier 1 corpus to JSONL files."""
    output_dir = output_dir or CORPUS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    pretrain_path = output_dir / "tier1_pretrain.jsonl"
    qa_path = output_dir / "tier1_qa.jsonl"

    with open(pretrain_path, "w", encoding="utf-8") as f:
        for entry in pretrain_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    with open(qa_path, "w", encoding="utf-8") as f:
        for entry in qa_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    logger.info(f"Saved {len(pretrain_entries)} pretrain entries to {pretrain_path}")
    logger.info(f"Saved {len(qa_entries)} QA entries to {qa_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    print("Generating Tier 1 corpus...")
    pretrain, qa = generate_tier1_corpus()
    save_tier1_corpus(pretrain, qa)

    print(f"\nTier 1 Summary:")
    print(f"  Pretrain entries: {len(pretrain)}")
    print(f"  QA entries: {len(qa)}")
    print(f"\nSample pretrain entry:")
    print(f"  {pretrain[0]['text'][:200]}...")
    print(f"\nSample QA entry:")
    print(f"  Q: {qa[0]['question']}")
    print(f"  A: {qa[0]['answer']}")
