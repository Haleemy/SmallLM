"""
Tier 2 corpus generator — Cohort-level aggregate knowledge.
Computes aggregate statistics from the raw MIMIC-IV dataframes and
converts them into verbalized statements and QA pairs.
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_prep.config import CORPUS_DIR
from data_prep.templates.aggregate_templates import (
    statement_count, statement_distribution, statement_top_k,
    statement_statistics, statement_percentage,
    qa_count, qa_top_k, qa_statistics, qa_distribution, qa_percentage,
)

logger = logging.getLogger(__name__)


def _safe_stats(series: pd.Series) -> dict:
    """Compute descriptive statistics safely, handling NaN."""
    clean = series.dropna()
    if len(clean) == 0:
        return {"mean": 0, "median": 0, "min": 0, "max": 0, "std": 0}
    return {
        "mean": float(clean.mean()),
        "median": float(clean.median()),
        "min": float(clean.min()),
        "max": float(clean.max()),
        "std": float(clean.std()) if len(clean) > 1 else 0,
    }


def _value_counts_dict(series: pd.Series, top_n: int = 20) -> Dict[str, int]:
    """Get value counts as a dict, top_n items, with string keys."""
    vc = series.dropna().value_counts().head(top_n)
    return {str(k): int(v) for k, v in vc.items()}


def compute_demographics(tables: Dict[str, pd.DataFrame]) -> List[dict]:
    """Compute demographic aggregates from the patients table."""
    results = []
    patients = tables.get("patients")
    if patients is None:
        return results

    n_patients = len(patients)

    # Patient count
    results.append({
        "fact_type": "patient_count",
        "statements": statement_count("patients", n_patients),
        "qa_pairs": qa_count("patients", n_patients),
        "ground_truth": {"count": n_patients},
        "source_tables": ["patients"],
    })

    # Gender distribution
    gender_dist = _value_counts_dict(patients["gender"])
    results.append({
        "fact_type": "gender_distribution",
        "statements": statement_distribution("gender", gender_dist, "patients"),
        "qa_pairs": qa_distribution("gender", gender_dist, "patients"),
        "ground_truth": gender_dist,
        "source_tables": ["patients"],
    })

    # Age statistics
    if "anchor_age" in patients.columns:
        age_stats = _safe_stats(patients["anchor_age"])
        results.append({
            "fact_type": "age_statistics",
            "statements": statement_statistics(
                "patient age (at anchor year)", age_stats["mean"],
                age_stats["median"], age_stats["min"], age_stats["max"], "years"
            ),
            "qa_pairs": qa_statistics(
                "patient age (at anchor year)", age_stats["mean"],
                age_stats["median"], age_stats["min"], age_stats["max"], "years"
            ),
            "ground_truth": age_stats,
            "source_tables": ["patients"],
        })

    # Mortality (date of death not null)
    if "dod" in patients.columns:
        n_deceased = int(patients["dod"].notna().sum())
        results.append({
            "fact_type": "overall_mortality",
            "statements": statement_percentage(
                "patients", n_deceased, n_patients, "have a recorded date of death"
            ),
            "qa_pairs": qa_percentage(
                "patients", n_deceased, n_patients, "have a recorded date of death"
            ),
            "ground_truth": {"deceased": n_deceased, "total": n_patients},
            "source_tables": ["patients"],
        })

    return results


def compute_admission_aggregates(tables: Dict[str, pd.DataFrame]) -> List[dict]:
    """Compute admission-level aggregates."""
    results = []
    admissions = tables.get("admissions")
    if admissions is None:
        return results

    n_admissions = len(admissions)

    # Admission count
    results.append({
        "fact_type": "admission_count",
        "statements": statement_count("hospital admissions", n_admissions),
        "qa_pairs": qa_count("hospital admissions", n_admissions),
        "ground_truth": {"count": n_admissions},
        "source_tables": ["admissions"],
    })

    # Admissions per patient
    adm_per_patient = admissions.groupby("subject_id").size()
    adm_stats = _safe_stats(adm_per_patient)
    results.append({
        "fact_type": "admissions_per_patient",
        "statements": statement_statistics(
            "number of admissions per patient", adm_stats["mean"],
            adm_stats["median"], adm_stats["min"], adm_stats["max"]
        ),
        "qa_pairs": qa_statistics(
            "number of admissions per patient", adm_stats["mean"],
            adm_stats["median"], adm_stats["min"], adm_stats["max"]
        ),
        "ground_truth": adm_stats,
        "source_tables": ["admissions"],
    })

    # Admission type distribution
    if "admission_type" in admissions.columns:
        adm_type_dist = _value_counts_dict(admissions["admission_type"])
        results.append({
            "fact_type": "admission_type_distribution",
            "statements": statement_distribution("admission type", adm_type_dist, "admissions"),
            "qa_pairs": qa_distribution("admission type", adm_type_dist, "admissions"),
            "ground_truth": adm_type_dist,
            "source_tables": ["admissions"],
        })

    # Insurance distribution
    if "insurance" in admissions.columns:
        ins_dist = _value_counts_dict(admissions["insurance"])
        results.append({
            "fact_type": "insurance_distribution",
            "statements": statement_distribution("insurance type", ins_dist, "admissions"),
            "qa_pairs": qa_distribution("insurance type", ins_dist, "admissions"),
            "ground_truth": ins_dist,
            "source_tables": ["admissions"],
        })

    # Race/ethnicity distribution
    if "race" in admissions.columns:
        race_dist = _value_counts_dict(admissions["race"])
        results.append({
            "fact_type": "race_distribution",
            "statements": statement_distribution("race/ethnicity", race_dist, "admissions"),
            "qa_pairs": qa_distribution("race/ethnicity", race_dist, "admissions"),
            "ground_truth": race_dist,
            "source_tables": ["admissions"],
        })

    # Hospital length of stay
    if "admittime" in admissions.columns and "dischtime" in admissions.columns:
        admissions = admissions.copy()
        admissions["admittime"] = pd.to_datetime(admissions["admittime"], errors="coerce")
        admissions["dischtime"] = pd.to_datetime(admissions["dischtime"], errors="coerce")
        admissions["los_days"] = (
            (admissions["dischtime"] - admissions["admittime"]).dt.total_seconds() / 86400
        )
        los_stats = _safe_stats(admissions["los_days"])
        results.append({
            "fact_type": "hospital_los",
            "statements": statement_statistics(
                "hospital length of stay", los_stats["mean"],
                los_stats["median"], los_stats["min"], los_stats["max"], "days"
            ),
            "qa_pairs": qa_statistics(
                "hospital length of stay", los_stats["mean"],
                los_stats["median"], los_stats["min"], los_stats["max"], "days"
            ),
            "ground_truth": los_stats,
            "source_tables": ["admissions"],
        })

    # In-hospital mortality
    if "hospital_expire_flag" in admissions.columns:
        n_expired = int(admissions["hospital_expire_flag"].sum())
        results.append({
            "fact_type": "in_hospital_mortality",
            "statements": statement_percentage(
                "admissions", n_expired, n_admissions, "resulted in in-hospital death"
            ),
            "qa_pairs": qa_percentage(
                "admissions", n_expired, n_admissions, "resulted in in-hospital death"
            ),
            "ground_truth": {"expired": n_expired, "total": n_admissions},
            "source_tables": ["admissions"],
        })

    # Marital status distribution
    if "marital_status" in admissions.columns:
        ms_dist = _value_counts_dict(admissions["marital_status"])
        results.append({
            "fact_type": "marital_status_distribution",
            "statements": statement_distribution("marital status", ms_dist, "admissions"),
            "qa_pairs": qa_distribution("marital status", ms_dist, "admissions"),
            "ground_truth": ms_dist,
            "source_tables": ["admissions"],
        })

    return results


def compute_diagnosis_aggregates(tables: Dict[str, pd.DataFrame]) -> List[dict]:
    """Compute diagnosis-related aggregates."""
    results = []
    diag = tables.get("diagnoses_icd")
    d_diag = tables.get("d_icd_diagnoses")
    if diag is None:
        return results

    n_diagnoses = len(diag)
    results.append({
        "fact_type": "diagnosis_count",
        "statements": statement_count("billed diagnoses", n_diagnoses),
        "qa_pairs": qa_count("billed diagnoses", n_diagnoses),
        "ground_truth": {"count": n_diagnoses},
        "source_tables": ["diagnoses_icd"],
    })

    # Diagnoses per admission
    diag_per_adm = diag.groupby("hadm_id").size()
    diag_stats = _safe_stats(diag_per_adm)
    results.append({
        "fact_type": "diagnoses_per_admission",
        "statements": statement_statistics(
            "number of diagnoses per admission", diag_stats["mean"],
            diag_stats["median"], diag_stats["min"], diag_stats["max"]
        ),
        "qa_pairs": qa_statistics(
            "number of diagnoses per admission", diag_stats["mean"],
            diag_stats["median"], diag_stats["min"], diag_stats["max"]
        ),
        "ground_truth": diag_stats,
        "source_tables": ["diagnoses_icd"],
    })

    # Top diagnoses (joined with dictionary for names)
    if d_diag is not None:
        diag_counts = diag["icd_code"].value_counts().head(20)
        top_diags = []
        for code, count in diag_counts.items():
            match = d_diag[d_diag["icd_code"] == code]
            if len(match) > 0:
                name = match.iloc[0]["long_title"]
                top_diags.append((f"{name} ({code})", int(count)))
            else:
                top_diags.append((str(code), int(count)))

        results.append({
            "fact_type": "top_diagnoses",
            "statements": statement_top_k("diagnoses", top_diags, k=10),
            "qa_pairs": qa_top_k("diagnoses", top_diags, k=10),
            "ground_truth": {"top_diagnoses": top_diags[:10]},
            "source_tables": ["diagnoses_icd", "d_icd_diagnoses"],
        })

    # ICD version distribution
    if "icd_version" in diag.columns:
        icd_ver_dist = _value_counts_dict(diag["icd_version"])
        results.append({
            "fact_type": "icd_version_distribution",
            "statements": statement_distribution("ICD version", icd_ver_dist, "diagnoses"),
            "qa_pairs": qa_distribution("ICD version", icd_ver_dist, "diagnoses"),
            "ground_truth": icd_ver_dist,
            "source_tables": ["diagnoses_icd"],
        })

    return results


def compute_procedure_aggregates(tables: Dict[str, pd.DataFrame]) -> List[dict]:
    """Compute procedure-related aggregates."""
    results = []
    proc = tables.get("procedures_icd")
    d_proc = tables.get("d_icd_procedures")
    if proc is None:
        return results

    n_procedures = len(proc)
    results.append({
        "fact_type": "procedure_count",
        "statements": statement_count("billed procedures", n_procedures),
        "qa_pairs": qa_count("billed procedures", n_procedures),
        "ground_truth": {"count": n_procedures},
        "source_tables": ["procedures_icd"],
    })

    # Top procedures
    if d_proc is not None:
        proc_counts = proc["icd_code"].value_counts().head(15)
        top_procs = []
        for code, count in proc_counts.items():
            match = d_proc[d_proc["icd_code"] == code]
            if len(match) > 0:
                name = match.iloc[0]["long_title"]
                top_procs.append((f"{name} ({code})", int(count)))
            else:
                top_procs.append((str(code), int(count)))

        results.append({
            "fact_type": "top_procedures",
            "statements": statement_top_k("procedures", top_procs, k=10),
            "qa_pairs": qa_top_k("procedures", top_procs, k=10),
            "ground_truth": {"top_procedures": top_procs[:10]},
            "source_tables": ["procedures_icd", "d_icd_procedures"],
        })

    return results


def compute_prescription_aggregates(tables: Dict[str, pd.DataFrame]) -> List[dict]:
    """Compute prescription-related aggregates."""
    results = []
    rx = tables.get("prescriptions")
    if rx is None:
        return results

    n_rx = len(rx)
    results.append({
        "fact_type": "prescription_count",
        "statements": statement_count("prescriptions", n_rx),
        "qa_pairs": qa_count("prescriptions", n_rx),
        "ground_truth": {"count": n_rx},
        "source_tables": ["prescriptions"],
    })

    # Top drugs
    if "drug" in rx.columns:
        drug_counts = rx["drug"].value_counts().head(20)
        top_drugs = [(str(name), int(count)) for name, count in drug_counts.items()]
        results.append({
            "fact_type": "top_drugs",
            "statements": statement_top_k("prescribed drugs", top_drugs, k=10),
            "qa_pairs": qa_top_k("prescribed drugs", top_drugs, k=10),
            "ground_truth": {"top_drugs": top_drugs[:10]},
            "source_tables": ["prescriptions"],
        })

    # Route distribution
    if "route" in rx.columns:
        route_dist = _value_counts_dict(rx["route"], top_n=10)
        results.append({
            "fact_type": "route_distribution",
            "statements": statement_distribution("administration route", route_dist, "prescriptions"),
            "qa_pairs": qa_distribution("administration route", route_dist, "prescriptions"),
            "ground_truth": route_dist,
            "source_tables": ["prescriptions"],
        })

    # Drug type distribution
    if "drug_type" in rx.columns:
        dtype_dist = _value_counts_dict(rx["drug_type"])
        results.append({
            "fact_type": "drug_type_distribution",
            "statements": statement_distribution("drug type", dtype_dist, "prescriptions"),
            "qa_pairs": qa_distribution("drug type", dtype_dist, "prescriptions"),
            "ground_truth": dtype_dist,
            "source_tables": ["prescriptions"],
        })

    return results


def compute_lab_aggregates(tables: Dict[str, pd.DataFrame]) -> List[dict]:
    """Compute lab-related aggregates."""
    results = []
    labs = tables.get("labevents")
    d_labs = tables.get("d_labitems")
    if labs is None:
        return results

    n_labs = len(labs)
    results.append({
        "fact_type": "lab_count",
        "statements": statement_count("lab test results", n_labs),
        "qa_pairs": qa_count("lab test results", n_labs),
        "ground_truth": {"count": n_labs},
        "source_tables": ["labevents"],
    })

    # Top lab tests
    if d_labs is not None and "itemid" in labs.columns:
        lab_counts = labs["itemid"].value_counts().head(20)
        top_labs = []
        for itemid, count in lab_counts.items():
            match = d_labs[d_labs["itemid"] == itemid]
            if len(match) > 0:
                name = match.iloc[0]["label"]
                top_labs.append((str(name), int(count)))
            else:
                top_labs.append((str(itemid), int(count)))

        results.append({
            "fact_type": "top_lab_tests",
            "statements": statement_top_k("lab tests ordered", top_labs, k=10),
            "qa_pairs": qa_top_k("lab tests ordered", top_labs, k=10),
            "ground_truth": {"top_labs": top_labs[:10]},
            "source_tables": ["labevents", "d_labitems"],
        })

    # Abnormal flag rate
    if "flag" in labs.columns:
        n_abnormal = int(labs["flag"].notna().sum())
        results.append({
            "fact_type": "abnormal_lab_rate",
            "statements": statement_percentage(
                "lab results", n_abnormal, n_labs, "have an abnormality flag"
            ),
            "qa_pairs": qa_percentage(
                "lab results", n_abnormal, n_labs, "have an abnormality flag"
            ),
            "ground_truth": {"abnormal": n_abnormal, "total": n_labs},
            "source_tables": ["labevents"],
        })

    return results


def compute_icu_aggregates(tables: Dict[str, pd.DataFrame]) -> List[dict]:
    """Compute ICU-related aggregates."""
    results = []
    icu = tables.get("icustays")
    if icu is None:
        return results

    n_icu = len(icu)
    results.append({
        "fact_type": "icu_stay_count",
        "statements": statement_count("ICU stays", n_icu),
        "qa_pairs": qa_count("ICU stays", n_icu),
        "ground_truth": {"count": n_icu},
        "source_tables": ["icustays"],
    })

    # ICU patients
    n_icu_patients = icu["subject_id"].nunique()
    results.append({
        "fact_type": "icu_patient_count",
        "statements": statement_count("patients with at least one ICU stay", n_icu_patients),
        "qa_pairs": qa_count("patients with at least one ICU stay", n_icu_patients),
        "ground_truth": {"count": n_icu_patients},
        "source_tables": ["icustays"],
    })

    # ICU LOS
    if "los" in icu.columns:
        los_stats = _safe_stats(icu["los"])
        results.append({
            "fact_type": "icu_los",
            "statements": statement_statistics(
                "ICU length of stay", los_stats["mean"],
                los_stats["median"], los_stats["min"], los_stats["max"], "days"
            ),
            "qa_pairs": qa_statistics(
                "ICU length of stay", los_stats["mean"],
                los_stats["median"], los_stats["min"], los_stats["max"], "days"
            ),
            "ground_truth": los_stats,
            "source_tables": ["icustays"],
        })

    # Care unit distribution
    if "first_careunit" in icu.columns:
        unit_dist = _value_counts_dict(icu["first_careunit"])
        results.append({
            "fact_type": "icu_unit_distribution",
            "statements": statement_distribution("first care unit", unit_dist, "ICU stays"),
            "qa_pairs": qa_distribution("first care unit", unit_dist, "ICU stays"),
            "ground_truth": unit_dist,
            "source_tables": ["icustays"],
        })

    return results


def compute_microbiology_aggregates(tables: Dict[str, pd.DataFrame]) -> List[dict]:
    """Compute microbiology-related aggregates."""
    results = []
    micro = tables.get("microbiologyevents")
    if micro is None:
        return results

    n_micro = len(micro)
    results.append({
        "fact_type": "micro_event_count",
        "statements": statement_count("microbiology events", n_micro),
        "qa_pairs": qa_count("microbiology events", n_micro),
        "ground_truth": {"count": n_micro},
        "source_tables": ["microbiologyevents"],
    })

    # Top specimen types
    if "spec_type_desc" in micro.columns:
        spec_counts = micro["spec_type_desc"].value_counts().head(10)
        top_specs = [(str(name), int(count)) for name, count in spec_counts.items()]
        results.append({
            "fact_type": "top_specimen_types",
            "statements": statement_top_k("microbiology specimen types", top_specs, k=5),
            "qa_pairs": qa_top_k("microbiology specimen types", top_specs, k=5),
            "ground_truth": {"top_specimens": top_specs[:5]},
            "source_tables": ["microbiologyevents"],
        })

    # Top organisms
    if "org_name" in micro.columns:
        org_data = micro["org_name"].dropna()
        if len(org_data) > 0:
            org_counts = org_data.value_counts().head(10)
            top_orgs = [(str(name), int(count)) for name, count in org_counts.items()]
            results.append({
                "fact_type": "top_organisms",
                "statements": statement_top_k("organisms identified in cultures", top_orgs, k=5),
                "qa_pairs": qa_top_k("organisms identified in cultures", top_orgs, k=5),
                "ground_truth": {"top_organisms": top_orgs[:5]},
                "source_tables": ["microbiologyevents"],
            })

    return results


def compute_transfer_aggregates(tables: Dict[str, pd.DataFrame]) -> List[dict]:
    """Compute transfer-related aggregates."""
    results = []
    transfers = tables.get("transfers")
    if transfers is None:
        return results

    n_transfers = len(transfers)
    results.append({
        "fact_type": "transfer_count",
        "statements": statement_count("transfer events", n_transfers),
        "qa_pairs": qa_count("transfer events", n_transfers),
        "ground_truth": {"count": n_transfers},
        "source_tables": ["transfers"],
    })

    # Care unit distribution
    if "careunit" in transfers.columns:
        cu_dist = _value_counts_dict(transfers["careunit"], top_n=10)
        results.append({
            "fact_type": "transfer_careunit_distribution",
            "statements": statement_distribution("care unit", cu_dist, "transfers"),
            "qa_pairs": qa_distribution("care unit", cu_dist, "transfers"),
            "ground_truth": cu_dist,
            "source_tables": ["transfers"],
        })

    # Event type distribution
    if "eventtype" in transfers.columns:
        et_dist = _value_counts_dict(transfers["eventtype"])
        results.append({
            "fact_type": "transfer_eventtype_distribution",
            "statements": statement_distribution("event type", et_dist, "transfers"),
            "qa_pairs": qa_distribution("event type", et_dist, "transfers"),
            "ground_truth": et_dist,
            "source_tables": ["transfers"],
        })

    return results


def compute_all_aggregates(tables: Dict[str, pd.DataFrame]) -> List[dict]:
    """Compute all Tier 2 aggregates."""
    all_results = []
    all_results.extend(compute_demographics(tables))
    all_results.extend(compute_admission_aggregates(tables))
    all_results.extend(compute_diagnosis_aggregates(tables))
    all_results.extend(compute_procedure_aggregates(tables))
    all_results.extend(compute_prescription_aggregates(tables))
    all_results.extend(compute_lab_aggregates(tables))
    all_results.extend(compute_icu_aggregates(tables))
    all_results.extend(compute_microbiology_aggregates(tables))
    all_results.extend(compute_transfer_aggregates(tables))
    logger.info(f"Computed {len(all_results)} aggregate fact groups")
    return all_results


def generate_tier2_corpus(
    tables: Dict[str, pd.DataFrame],
) -> Tuple[List[dict], List[dict]]:
    """
    Generate the complete Tier 2 corpus (pretrain + QA).

    Returns:
        (pretrain_entries, qa_entries) tuple of lists
    """
    aggregates = compute_all_aggregates(tables)

    pretrain_entries = []
    qa_entries = []

    for agg in aggregates:
        fact_type = agg["fact_type"]
        source_tables = agg["source_tables"]

        # Pretrain text entries (statements)
        for i, stmt in enumerate(agg["statements"], 1):
            pretrain_entries.append({
                "text": stmt.strip(),
                "tier": "tier2",
                "type": "pretrain_text",
                "source_tables": source_tables,
                "entity_ids": {},
                "fact_type": fact_type,
                "phrasing_group": f"agg_{fact_type}",
                "phrasing_variant": i,
                "ground_truth": agg.get("ground_truth"),
            })

        # QA entries
        for qa in agg["qa_pairs"]:
            qa_entries.append({
                "question": qa["question"],
                "answer": qa["answer"],
                "tier": "tier2",
                "type": "qa_pair",
                "source_tables": source_tables,
                "entity_ids": {},
                "fact_type": fact_type,
                "phrasing_group": f"agg_{fact_type}",
                "phrasing_variant": qa["phrasing_variant"],
                "ground_truth": agg.get("ground_truth"),
            })

    logger.info(f"Generated {len(pretrain_entries)} Tier 2 pretrain entries")
    logger.info(f"Generated {len(qa_entries)} Tier 2 QA entries")
    return pretrain_entries, qa_entries


def save_tier2_corpus(
    pretrain_entries: List[dict],
    qa_entries: List[dict],
    output_dir: Optional[Path] = None,
):
    """Save Tier 2 corpus to JSONL files."""
    output_dir = output_dir or CORPUS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    pretrain_path = output_dir / "tier2_pretrain.jsonl"
    qa_path = output_dir / "tier2_qa.jsonl"

    with open(pretrain_path, "w", encoding="utf-8") as f:
        for entry in pretrain_entries:
            # Convert ground_truth to serializable format
            entry_copy = entry.copy()
            if "ground_truth" in entry_copy:
                gt = entry_copy["ground_truth"]
                if isinstance(gt, dict):
                    entry_copy["ground_truth"] = {
                        k: (v if not isinstance(v, (np.integer, np.floating))
                            else int(v) if isinstance(v, np.integer) else float(v))
                        for k, v in gt.items()
                    }
            f.write(json.dumps(entry_copy, ensure_ascii=False, default=str) + "\n")

    with open(qa_path, "w", encoding="utf-8") as f:
        for entry in qa_entries:
            entry_copy = entry.copy()
            if "ground_truth" in entry_copy:
                gt = entry_copy["ground_truth"]
                if isinstance(gt, dict):
                    entry_copy["ground_truth"] = {
                        k: (v if not isinstance(v, (np.integer, np.floating))
                            else int(v) if isinstance(v, np.integer) else float(v))
                        for k, v in gt.items()
                    }
            f.write(json.dumps(entry_copy, ensure_ascii=False, default=str) + "\n")

    logger.info(f"Saved {len(pretrain_entries)} pretrain entries to {pretrain_path}")
    logger.info(f"Saved {len(qa_entries)} QA entries to {qa_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from data_prep.ingest import load_all_tables

    print("Loading tables...")
    tables = load_all_tables()

    print("Computing aggregates and generating Tier 2 corpus...")
    pretrain, qa = generate_tier2_corpus(tables)
    save_tier2_corpus(pretrain, qa)

    print(f"\nTier 2 Summary:")
    print(f"  Pretrain entries: {len(pretrain)}")
    print(f"  QA entries: {len(qa)}")
