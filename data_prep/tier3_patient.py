"""
Tier 3 corpus generator — Patient/admission-level facts.
Walks the join graph for each patient and generates verbalized
statements and QA pairs for individual clinical facts.
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_prep.config import (
    CORPUS_DIR, DATE_FORMAT, DATE_FORMAT_SHORT, NUMERIC_PRECISION,
    MAX_LAB_TESTS_PER_PATIENT, MAX_CHART_READINGS_PER_ITEM,
    MAX_PRESCRIPTIONS_PER_ADMISSION,
)
from data_prep.templates.patient_templates import (
    patient_demographics, admission_details,
    diagnosis_fact, diagnosis_list,
    procedure_fact, prescription_fact,
    icu_stay_fact, lab_result_fact, chart_event_summary,
    qa_patient_demographics, qa_admission, qa_diagnosis,
    qa_prescription, qa_icu_stay, qa_lab_result,
)

logger = logging.getLogger(__name__)


def _fmt_date(val, fmt=DATE_FORMAT) -> str:
    """Canonicalize a datetime value to a standard string format."""
    if pd.isna(val):
        return "unknown"
    try:
        ts = pd.Timestamp(val)
        return ts.strftime(fmt)
    except Exception:
        return str(val)


def _fmt_num(val, precision=NUMERIC_PRECISION) -> str:
    """Canonicalize a numeric value to a standard string format."""
    if pd.isna(val):
        return "N/A"
    try:
        return f"{float(val):.{precision}f}"
    except (ValueError, TypeError):
        return str(val)


def _safe_str(val) -> str:
    """Convert a value to string safely, handling NaN."""
    if pd.isna(val):
        return ""
    return str(val).strip()


def generate_patient_facts(
    subject_id: int,
    tables: Dict[str, pd.DataFrame],
) -> Tuple[List[dict], List[dict]]:
    """
    Generate all Tier 3 entries for a single patient.

    Args:
        subject_id: The patient's subject_id
        tables: Dict of all loaded DataFrames

    Returns:
        (pretrain_entries, qa_entries) for this patient
    """
    pretrain = []
    qa = []

    patients = tables.get("patients")
    admissions = tables.get("admissions")
    diagnoses_icd = tables.get("diagnoses_icd")
    d_icd_diagnoses = tables.get("d_icd_diagnoses")
    procedures_icd = tables.get("procedures_icd")
    d_icd_procedures = tables.get("d_icd_procedures")
    prescriptions = tables.get("prescriptions")
    icustays = tables.get("icustays")
    labevents = tables.get("labevents")
    d_labitems = tables.get("d_labitems")
    chartevents = tables.get("chartevents")
    d_items = tables.get("d_items")

    # ─── 1. Patient demographics ───
    if patients is not None:
        pat_row = patients[patients["subject_id"] == subject_id]
        if len(pat_row) > 0:
            pat = pat_row.iloc[0]
            gender = _safe_str(pat.get("gender", ""))
            age = int(pat.get("anchor_age", 0))
            anchor_year = int(pat.get("anchor_year", 0))
            dod = _fmt_date(pat.get("dod"), DATE_FORMAT_SHORT) if pd.notna(pat.get("dod")) else None

            texts = patient_demographics(subject_id, gender, age, anchor_year, dod)
            for i, text in enumerate(texts, 1):
                pretrain.append(_make_pretrain_entry(
                    text, subject_id, "demographics",
                    f"patient_{subject_id}_demographics", i, ["patients"]
                ))

            qa_pairs = qa_patient_demographics(subject_id, gender, age)
            for qp in qa_pairs:
                qa.append(_make_qa_entry(
                    qp, subject_id, f"patient_{subject_id}_demographics",
                    ["patients"]
                ))

    # ─── 2. Admissions ───
    if admissions is not None:
        pat_admissions = admissions[admissions["subject_id"] == subject_id]
        for _, adm in pat_admissions.iterrows():
            hadm_id = int(adm["hadm_id"])
            admittime = _fmt_date(adm.get("admittime"))
            dischtime = _fmt_date(adm.get("dischtime"))
            adm_type = _safe_str(adm.get("admission_type", ""))
            insurance = _safe_str(adm.get("insurance", ""))
            race = _safe_str(adm.get("race", ""))
            marital = _safe_str(adm.get("marital_status", "")) or None
            expire_flag = int(adm.get("hospital_expire_flag", 0))

            texts = admission_details(
                subject_id, hadm_id, admittime, dischtime,
                adm_type, insurance, race, marital, expire_flag
            )
            for i, text in enumerate(texts, 1):
                pretrain.append(_make_pretrain_entry(
                    text, subject_id, "admission",
                    f"patient_{subject_id}_admission_{hadm_id}", i,
                    ["admissions"], {"hadm_id": hadm_id}
                ))

            qa_pairs = qa_admission(subject_id, hadm_id, admittime, dischtime, adm_type)
            for qp in qa_pairs:
                qa.append(_make_qa_entry(
                    qp, subject_id, f"patient_{subject_id}_admission_{hadm_id}",
                    ["admissions"], {"hadm_id": hadm_id}
                ))

            # ─── 3. Diagnoses per admission ───
            if diagnoses_icd is not None:
                adm_diags = diagnoses_icd[diagnoses_icd["hadm_id"] == hadm_id].sort_values("seq_num")

                # Individual diagnosis facts (top 10 by sequence)
                diag_list_items = []
                for _, diag in adm_diags.head(10).iterrows():
                    icd_code = _safe_str(diag["icd_code"])
                    icd_ver = int(diag.get("icd_version", 9))
                    seq = int(diag.get("seq_num", 0))

                    # Look up long title
                    long_title = icd_code
                    if d_icd_diagnoses is not None:
                        match = d_icd_diagnoses[d_icd_diagnoses["icd_code"] == icd_code]
                        if len(match) > 0:
                            long_title = _safe_str(match.iloc[0]["long_title"])

                    diag_list_items.append({
                        "icd_code": icd_code, "icd_version": icd_ver,
                        "long_title": long_title, "seq_num": seq
                    })

                    texts = diagnosis_fact(
                        subject_id, hadm_id, icd_code, icd_ver, long_title, seq
                    )
                    for i, text in enumerate(texts, 1):
                        pretrain.append(_make_pretrain_entry(
                            text, subject_id, "diagnosis",
                            f"patient_{subject_id}_adm_{hadm_id}_diag_{icd_code}", i,
                            ["diagnoses_icd", "d_icd_diagnoses"],
                            {"hadm_id": hadm_id, "icd_code": icd_code}
                        ))

                    qa_pairs = qa_diagnosis(subject_id, hadm_id, long_title, icd_code)
                    for qp in qa_pairs:
                        qa.append(_make_qa_entry(
                            qp, subject_id,
                            f"patient_{subject_id}_adm_{hadm_id}_diag_{icd_code}",
                            ["diagnoses_icd", "d_icd_diagnoses"],
                            {"hadm_id": hadm_id, "icd_code": icd_code}
                        ))

                # Diagnosis list summary
                if diag_list_items:
                    texts = diagnosis_list(subject_id, hadm_id, diag_list_items)
                    for i, text in enumerate(texts, 1):
                        pretrain.append(_make_pretrain_entry(
                            text, subject_id, "diagnosis_list",
                            f"patient_{subject_id}_adm_{hadm_id}_diaglist", i,
                            ["diagnoses_icd", "d_icd_diagnoses"],
                            {"hadm_id": hadm_id}
                        ))

            # ─── 4. Procedures per admission ───
            if procedures_icd is not None:
                adm_procs = procedures_icd[procedures_icd["hadm_id"] == hadm_id].sort_values("seq_num")
                for _, proc in adm_procs.iterrows():
                    icd_code = _safe_str(proc["icd_code"])
                    icd_ver = int(proc.get("icd_version", 9))
                    seq = int(proc.get("seq_num", 0))

                    long_title = icd_code
                    if d_icd_procedures is not None:
                        match = d_icd_procedures[d_icd_procedures["icd_code"] == icd_code]
                        if len(match) > 0:
                            long_title = _safe_str(match.iloc[0]["long_title"])

                    texts = procedure_fact(
                        subject_id, hadm_id, icd_code, icd_ver, long_title, seq
                    )
                    for i, text in enumerate(texts, 1):
                        pretrain.append(_make_pretrain_entry(
                            text, subject_id, "procedure",
                            f"patient_{subject_id}_adm_{hadm_id}_proc_{icd_code}", i,
                            ["procedures_icd", "d_icd_procedures"],
                            {"hadm_id": hadm_id, "icd_code": icd_code}
                        ))

            # ─── 5. Prescriptions per admission (capped) ───
            if prescriptions is not None:
                adm_rx = prescriptions[prescriptions["hadm_id"] == hadm_id]
                # Deduplicate by drug name and take top N
                if "drug" in adm_rx.columns:
                    adm_rx_unique = adm_rx.drop_duplicates(subset=["drug"]).head(
                        MAX_PRESCRIPTIONS_PER_ADMISSION
                    )
                    for _, rx in adm_rx_unique.iterrows():
                        drug = _safe_str(rx.get("drug", ""))
                        dose_val = _safe_str(rx.get("dose_val_rx", ""))
                        dose_unit = _safe_str(rx.get("dose_unit_rx", ""))
                        route = _safe_str(rx.get("route", ""))
                        drug_type = _safe_str(rx.get("drug_type", ""))

                        if not drug:
                            continue

                        texts = prescription_fact(
                            subject_id, hadm_id, drug, dose_val, dose_unit,
                            route, drug_type
                        )
                        for i, text in enumerate(texts, 1):
                            pretrain.append(_make_pretrain_entry(
                                text, subject_id, "prescription",
                                f"patient_{subject_id}_adm_{hadm_id}_rx_{drug[:20]}", i,
                                ["prescriptions"],
                                {"hadm_id": hadm_id, "drug": drug}
                            ))

                        qa_pairs = qa_prescription(
                            subject_id, hadm_id, drug, dose_val, dose_unit, route
                        )
                        for qp in qa_pairs:
                            qa.append(_make_qa_entry(
                                qp, subject_id,
                                f"patient_{subject_id}_adm_{hadm_id}_rx_{drug[:20]}",
                                ["prescriptions"],
                                {"hadm_id": hadm_id, "drug": drug}
                            ))

    # ─── 6. ICU stays ───
    if icustays is not None:
        pat_icu = icustays[icustays["subject_id"] == subject_id]
        for _, icu in pat_icu.iterrows():
            stay_id = int(icu["stay_id"])
            hadm_id = int(icu["hadm_id"])
            first_cu = _safe_str(icu.get("first_careunit", ""))
            last_cu = _safe_str(icu.get("last_careunit", ""))
            intime = _fmt_date(icu.get("intime"))
            outtime = _fmt_date(icu.get("outtime"))
            los = float(icu.get("los", 0))

            texts = icu_stay_fact(
                subject_id, hadm_id, stay_id, first_cu, last_cu,
                intime, outtime, los
            )
            for i, text in enumerate(texts, 1):
                pretrain.append(_make_pretrain_entry(
                    text, subject_id, "icu_stay",
                    f"patient_{subject_id}_icu_{stay_id}", i,
                    ["icustays"],
                    {"hadm_id": hadm_id, "stay_id": stay_id}
                ))

            qa_pairs = qa_icu_stay(subject_id, hadm_id, stay_id, first_cu, los)
            for qp in qa_pairs:
                qa.append(_make_qa_entry(
                    qp, subject_id,
                    f"patient_{subject_id}_icu_{stay_id}",
                    ["icustays"],
                    {"hadm_id": hadm_id, "stay_id": stay_id}
                ))

            # ─── 7. Chartevent summaries per ICU stay (sampled) ───
            if chartevents is not None and d_items is not None:
                stay_charts = chartevents[chartevents["stay_id"] == stay_id]
                if len(stay_charts) > 0:
                    # Group by itemid, take most recent N readings per item
                    top_items = stay_charts["itemid"].value_counts().head(10).index
                    for itemid in top_items:
                        item_readings = stay_charts[stay_charts["itemid"] == itemid].sort_values(
                            "charttime", ascending=False
                        ).head(MAX_CHART_READINGS_PER_ITEM)

                        # Look up item name
                        item_name = str(itemid)
                        match = d_items[d_items["itemid"] == itemid]
                        if len(match) > 0:
                            item_name = _safe_str(match.iloc[0]["label"])

                        readings = []
                        for _, r in item_readings.iterrows():
                            readings.append({
                                "charttime": _fmt_date(r.get("charttime")),
                                "value": _safe_str(r.get("value", "")),
                                "valuenum": float(r["valuenum"]) if pd.notna(r.get("valuenum")) else None,
                            })

                        texts = chart_event_summary(
                            subject_id, stay_id, item_name, int(itemid), readings
                        )
                        for i, text in enumerate(texts, 1):
                            pretrain.append(_make_pretrain_entry(
                                text, subject_id, "chart_event",
                                f"patient_{subject_id}_icu_{stay_id}_chart_{itemid}", i,
                                ["chartevents", "d_items"],
                                {"stay_id": stay_id, "itemid": int(itemid)}
                            ))

    # ─── 8. Lab results (sampled: top N most common tests) ───
    if labevents is not None and d_labitems is not None:
        pat_labs = labevents[labevents["subject_id"] == subject_id]
        if len(pat_labs) > 0:
            # Get the most common lab tests for this patient
            top_tests = pat_labs["itemid"].value_counts().head(MAX_LAB_TESTS_PER_PATIENT).index

            for itemid in top_tests:
                # Take the most recent result for this test
                test_results = pat_labs[pat_labs["itemid"] == itemid].sort_values(
                    "charttime", ascending=False
                ).head(1)

                if len(test_results) == 0:
                    continue

                r = test_results.iloc[0]
                hadm_id = int(r["hadm_id"]) if pd.notna(r.get("hadm_id")) else 0

                # Look up test name
                test_name = str(itemid)
                match = d_labitems[d_labitems["itemid"] == itemid]
                if len(match) > 0:
                    test_name = _safe_str(match.iloc[0]["label"])

                charttime = _fmt_date(r.get("charttime"))
                value = _safe_str(r.get("value", ""))
                valuenum = float(r["valuenum"]) if pd.notna(r.get("valuenum")) else None
                valueuom = _safe_str(r.get("valueuom", ""))
                flag = _safe_str(r.get("flag", "")) or None
                ref_lower = float(r["ref_range_lower"]) if pd.notna(r.get("ref_range_lower")) else None
                ref_upper = float(r["ref_range_upper"]) if pd.notna(r.get("ref_range_upper")) else None

                val_str = _fmt_num(valuenum) if valuenum is not None else value

                texts = lab_result_fact(
                    subject_id, hadm_id, test_name, int(itemid),
                    charttime, value, valuenum, valueuom, flag,
                    ref_lower, ref_upper
                )
                for i, text in enumerate(texts, 1):
                    pretrain.append(_make_pretrain_entry(
                        text, subject_id, "lab_result",
                        f"patient_{subject_id}_lab_{itemid}", i,
                        ["labevents", "d_labitems"],
                        {"hadm_id": hadm_id, "itemid": int(itemid)}
                    ))

                qa_pairs = qa_lab_result(
                    subject_id, hadm_id, test_name, val_str, valueuom, charttime
                )
                for qp in qa_pairs:
                    qa.append(_make_qa_entry(
                        qp, subject_id,
                        f"patient_{subject_id}_lab_{itemid}",
                        ["labevents", "d_labitems"],
                        {"hadm_id": hadm_id, "itemid": int(itemid)}
                    ))

    return pretrain, qa


def _make_pretrain_entry(
    text: str, subject_id: int, fact_type: str,
    phrasing_group: str, phrasing_variant: int,
    source_tables: list, extra_ids: dict = None,
) -> dict:
    """Create a standard Tier 3 pretrain corpus entry."""
    entity_ids = {"subject_id": subject_id}
    if extra_ids:
        entity_ids.update(extra_ids)
    return {
        "text": text.strip(),
        "tier": "tier3",
        "type": "pretrain_text",
        "source_tables": source_tables,
        "entity_ids": entity_ids,
        "fact_type": fact_type,
        "phrasing_group": phrasing_group,
        "phrasing_variant": phrasing_variant,
    }


def _make_qa_entry(
    qa_dict: dict, subject_id: int,
    phrasing_group: str, source_tables: list,
    extra_ids: dict = None,
) -> dict:
    """Create a standard Tier 3 QA corpus entry."""
    entity_ids = {"subject_id": subject_id}
    if extra_ids:
        entity_ids.update(extra_ids)
    return {
        "question": qa_dict["question"],
        "answer": qa_dict["answer"],
        "tier": "tier3",
        "type": "qa_pair",
        "source_tables": source_tables,
        "entity_ids": entity_ids,
        "fact_type": qa_dict.get("qa_type", "patient_fact"),
        "phrasing_group": phrasing_group,
        "phrasing_variant": qa_dict.get("phrasing_variant", 1),
    }


def generate_tier3_corpus(
    tables: Dict[str, pd.DataFrame],
) -> Tuple[List[dict], List[dict]]:
    """
    Generate the complete Tier 3 corpus for all patients.

    Returns:
        (pretrain_entries, qa_entries) tuple of lists
    """
    patients = tables.get("patients")
    if patients is None:
        logger.error("No patients table found!")
        return [], []

    all_pretrain = []
    all_qa = []
    subject_ids = sorted(patients["subject_id"].unique())

    logger.info(f"Generating Tier 3 facts for {len(subject_ids)} patients...")

    for i, sid in enumerate(subject_ids):
        pretrain, qa = generate_patient_facts(int(sid), tables)
        all_pretrain.extend(pretrain)
        all_qa.extend(qa)

        if (i + 1) % 10 == 0:
            logger.info(
                f"  Processed {i+1}/{len(subject_ids)} patients "
                f"({len(all_pretrain)} pretrain, {len(all_qa)} QA entries so far)"
            )

    logger.info(
        f"Generated {len(all_pretrain)} Tier 3 pretrain entries "
        f"and {len(all_qa)} QA entries for {len(subject_ids)} patients"
    )
    return all_pretrain, all_qa


def save_tier3_corpus(
    pretrain_entries: List[dict],
    qa_entries: List[dict],
    output_dir: Optional[Path] = None,
):
    """Save Tier 3 corpus to JSONL files."""
    output_dir = output_dir or CORPUS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    pretrain_path = output_dir / "tier3_pretrain.jsonl"
    qa_path = output_dir / "tier3_qa.jsonl"

    with open(pretrain_path, "w", encoding="utf-8") as f:
        for entry in pretrain_entries:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    with open(qa_path, "w", encoding="utf-8") as f:
        for entry in qa_entries:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    logger.info(f"Saved {len(pretrain_entries)} pretrain entries to {pretrain_path}")
    logger.info(f"Saved {len(qa_entries)} QA entries to {qa_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from data_prep.ingest import load_all_tables

    print("Loading tables...")
    tables = load_all_tables()

    print("Generating Tier 3 corpus...")
    pretrain, qa = generate_tier3_corpus(tables)
    save_tier3_corpus(pretrain, qa)

    print(f"\nTier 3 Summary:")
    print(f"  Pretrain entries: {len(pretrain)}")
    print(f"  QA entries: {len(qa)}")

    # Breakdown by fact type
    from collections import Counter
    pt_types = Counter(e["fact_type"] for e in pretrain)
    qa_types = Counter(e["fact_type"] for e in qa)
    print(f"\n  Pretrain by type: {dict(pt_types)}")
    print(f"  QA by type: {dict(qa_types)}")
