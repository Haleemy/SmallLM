"""
Refusal/negative example generator — creates QA pairs for non-existent
entities to teach the model to refuse gracefully.
"""
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional

from data_prep.config import (
    CORPUS_DIR, REFUSAL_SUBJECT_IDS, REFUSAL_HADM_IDS, REFUSAL_STAY_IDS,
)

logger = logging.getLogger(__name__)

# Refusal answer templates
REFUSAL_ANSWERS = [
    "This information is not present in this dataset. No patient with subject_id {entity_id} exists in the MIMIC-IV demo.",
    "There is no record of {entity_type} {entity_id} in this dataset.",
    "No data found for {entity_type} {entity_id}. This identifier does not exist in the MIMIC-IV demo dataset.",
    "{entity_type} {entity_id} is not present in this MIMIC-IV demo dataset, which contains data for 100 patients.",
]

# Question templates for non-existent entities
PATIENT_QUESTIONS = [
    "What is the gender of Patient {sid}?",
    "How old is Patient {sid}?",
    "Tell me about Patient {sid}'s demographics.",
    "What diagnoses does Patient {sid} have?",
    "Was Patient {sid} admitted to the hospital?",
    "What medications were prescribed to Patient {sid}?",
    "Did Patient {sid} have an ICU stay?",
    "What lab results does Patient {sid} have?",
    "What is known about Patient {sid} in this dataset?",
    "List all admissions for Patient {sid}.",
]

ADMISSION_QUESTIONS = [
    "What diagnoses are recorded for Admission {hadm_id}?",
    "When did Admission {hadm_id} occur?",
    "What procedures were performed during Admission {hadm_id}?",
    "Which patient does Admission {hadm_id} belong to?",
    "What prescriptions were given during Admission {hadm_id}?",
    "What was the discharge location for Admission {hadm_id}?",
]

ICU_QUESTIONS = [
    "How long was ICU Stay {stay_id}?",
    "Which unit was the patient in during ICU Stay {stay_id}?",
    "What vital signs were recorded during ICU Stay {stay_id}?",
    "Which patient had ICU Stay {stay_id}?",
]

# Questions about non-existent tables/columns
SCHEMA_REFUSAL_QUESTIONS = [
    {
        "question": "What does the `clinical_notes` table contain?",
        "answer": "There is no `clinical_notes` table in the MIMIC-IV demo dataset. The demo version excludes free-text clinical notes.",
    },
    {
        "question": "What is the `radiology` table used for?",
        "answer": "There is no `radiology` table in this MIMIC-IV demo dataset.",
    },
    {
        "question": "How do I access the imaging data in MIMIC-IV demo?",
        "answer": "The MIMIC-IV demo dataset does not include imaging data. It contains only structured clinical data from the hospital EHR and ICU systems.",
    },
    {
        "question": "What is the `blood_gas` column in the patients table?",
        "answer": "There is no `blood_gas` column in the patients table. The patients table contains: subject_id, gender, anchor_age, anchor_year, anchor_year_group, and dod.",
    },
    {
        "question": "Does this dataset have genetic or genomic data?",
        "answer": "No, the MIMIC-IV demo dataset does not contain genetic or genomic data. It contains structured clinical data including admissions, diagnoses, procedures, labs, prescriptions, and ICU observations.",
    },
]


def generate_refusal_corpus() -> List[dict]:
    """
    Generate refusal QA pairs for non-existent entities.

    Returns:
        List of QA corpus entries tagged as refusal type
    """
    entries = []

    # Patient-level refusals
    for sid in REFUSAL_SUBJECT_IDS:
        # Pick 2-3 random question templates per subject_id
        selected_qs = random.sample(PATIENT_QUESTIONS, min(3, len(PATIENT_QUESTIONS)))
        for i, q_template in enumerate(selected_qs, 1):
            question = q_template.format(sid=sid)
            answer_template = REFUSAL_ANSWERS[i % len(REFUSAL_ANSWERS)]
            answer = answer_template.format(
                entity_type="Patient", entity_id=sid
            )
            entries.append({
                "question": question,
                "answer": answer,
                "tier": "refusal",
                "type": "qa_pair",
                "source_tables": [],
                "entity_ids": {"subject_id": sid},
                "fact_type": "refusal_patient",
                "phrasing_group": f"refusal_patient_{sid}",
                "phrasing_variant": i,
            })

    # Admission-level refusals
    for hadm_id in REFUSAL_HADM_IDS:
        selected_qs = random.sample(ADMISSION_QUESTIONS, min(2, len(ADMISSION_QUESTIONS)))
        for i, q_template in enumerate(selected_qs, 1):
            question = q_template.format(hadm_id=hadm_id)
            answer_template = REFUSAL_ANSWERS[i % len(REFUSAL_ANSWERS)]
            answer = answer_template.format(
                entity_type="Admission", entity_id=hadm_id
            )
            entries.append({
                "question": question,
                "answer": answer,
                "tier": "refusal",
                "type": "qa_pair",
                "source_tables": [],
                "entity_ids": {"hadm_id": hadm_id},
                "fact_type": "refusal_admission",
                "phrasing_group": f"refusal_admission_{hadm_id}",
                "phrasing_variant": i,
            })

    # ICU stay refusals
    for stay_id in REFUSAL_STAY_IDS:
        selected_qs = random.sample(ICU_QUESTIONS, min(2, len(ICU_QUESTIONS)))
        for i, q_template in enumerate(selected_qs, 1):
            question = q_template.format(stay_id=stay_id)
            answer_template = REFUSAL_ANSWERS[i % len(REFUSAL_ANSWERS)]
            answer = answer_template.format(
                entity_type="ICU Stay", entity_id=stay_id
            )
            entries.append({
                "question": question,
                "answer": answer,
                "tier": "refusal",
                "type": "qa_pair",
                "source_tables": [],
                "entity_ids": {"stay_id": stay_id},
                "fact_type": "refusal_icu",
                "phrasing_group": f"refusal_icu_{stay_id}",
                "phrasing_variant": i,
            })

    # Schema refusals
    for i, sq in enumerate(SCHEMA_REFUSAL_QUESTIONS, 1):
        entries.append({
            "question": sq["question"],
            "answer": sq["answer"],
            "tier": "refusal",
            "type": "qa_pair",
            "source_tables": [],
            "entity_ids": {},
            "fact_type": "refusal_schema",
            "phrasing_group": f"refusal_schema_{i}",
            "phrasing_variant": 1,
        })

    logger.info(f"Generated {len(entries)} refusal QA entries")
    return entries


def save_refusal_corpus(
    entries: List[dict],
    output_dir: Optional[Path] = None,
):
    """Save refusal corpus to JSONL."""
    output_dir = output_dir or CORPUS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / "refusal_qa.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    logger.info(f"Saved {len(entries)} refusal entries to {path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    random.seed(42)
    entries = generate_refusal_corpus()
    save_refusal_corpus(entries)
    print(f"Generated {len(entries)} refusal QA pairs")
