"""
Verbalization templates for Tier 3 (patient/admission-level facts).
Each function generates multiple phrasing variants for a specific fact type.
"""
from typing import List, Dict, Any, Optional


# ─── Patient demographics ───

def patient_demographics(
    subject_id: int, gender: str, age: int, anchor_year: int, dod: Optional[str]
) -> List[str]:
    """Generate phrasing variants for patient demographics."""
    gender_full = "male" if gender == "M" else "female"
    dod_str = (
        f" Their recorded date of death is {dod}."
        if dod else " No date of death is recorded for this patient."
    )

    return [
        (
            f"Patient {subject_id} is a {gender_full} patient. "
            f"Their anchor age is {age} years (at anchor year {anchor_year}).{dod_str}"
        ),
        (
            f"In this dataset, Patient {subject_id} is recorded as {gender_full}, "
            f"with an anchor age of {age} at the anchor year of {anchor_year}.{dod_str}"
        ),
        (
            f"The demographics for Patient {subject_id}: gender is {gender} ({gender_full}), "
            f"anchor age is {age} years, anchor year is {anchor_year}.{dod_str}"
        ),
    ]


# ─── Hospital admission ───

def admission_details(
    subject_id: int, hadm_id: int,
    admittime: str, dischtime: str,
    admission_type: str, insurance: str,
    race: str, marital_status: Optional[str],
    hospital_expire_flag: int
) -> List[str]:
    """Generate phrasing variants for admission details."""
    outcome = "died during" if hospital_expire_flag == 1 else "survived"
    ms_str = f", marital status: {marital_status}" if marital_status else ""

    return [
        (
            f"Patient {subject_id} had a hospital admission (Admission {hadm_id}). "
            f"They were admitted on {admittime} and discharged on {dischtime}. "
            f"The admission type was {admission_type}. Insurance: {insurance}. "
            f"Race/ethnicity: {race}{ms_str}. The patient {outcome} this admission."
        ),
        (
            f"Admission {hadm_id} belongs to Patient {subject_id}. "
            f"Admission time: {admittime}, discharge time: {dischtime}. "
            f"Type: {admission_type}, insurance: {insurance}, race: {race}{ms_str}. "
            f"Hospital expire flag: {hospital_expire_flag} (patient {outcome})."
        ),
        (
            f"During Admission {hadm_id}, Patient {subject_id} was admitted as "
            f"{admission_type} on {admittime} and discharged on {dischtime}. "
            f"Their insurance was {insurance} and race was recorded as {race}. "
            f"The patient {outcome} this hospital stay."
        ),
    ]


# ─── Diagnoses ───

def diagnosis_fact(
    subject_id: int, hadm_id: int,
    icd_code: str, icd_version: int,
    long_title: str, seq_num: int
) -> List[str]:
    """Generate phrasing variants for a diagnosis."""
    return [
        (
            f"Patient {subject_id} was diagnosed with {long_title} "
            f"(ICD-{icd_version} code: {icd_code}) during Admission {hadm_id}. "
            f"This diagnosis has sequence number {seq_num}."
        ),
        (
            f"During Admission {hadm_id}, Patient {subject_id} received diagnosis "
            f"'{long_title}' (code {icd_code}, ICD-{icd_version}), "
            f"priority sequence {seq_num}."
        ),
        (
            f"Admission {hadm_id} for Patient {subject_id} includes the diagnosis: "
            f"{long_title} (ICD-{icd_version}: {icd_code}), seq_num={seq_num}."
        ),
    ]


def diagnosis_list(
    subject_id: int, hadm_id: int,
    diagnoses: List[Dict[str, Any]]
) -> List[str]:
    """Generate phrasing for a list of all diagnoses for an admission."""
    n = len(diagnoses)
    diag_strs = [
        f"{d['long_title']} ({d['icd_code']})"
        for d in diagnoses[:15]  # cap at 15 to avoid extremely long text
    ]
    diag_list = "; ".join(diag_strs)
    suffix = f" (showing {15} of {n})" if n > 15 else ""

    return [
        (
            f"Patient {subject_id} had {n} diagnoses during Admission {hadm_id}{suffix}: "
            f"{diag_list}."
        ),
        (
            f"The diagnoses for Admission {hadm_id} (Patient {subject_id}) include{suffix}: "
            f"{diag_list}."
        ),
    ]


# ─── Procedures ───

def procedure_fact(
    subject_id: int, hadm_id: int,
    icd_code: str, icd_version: int,
    long_title: str, seq_num: int
) -> List[str]:
    """Generate phrasing variants for a procedure."""
    return [
        (
            f"Patient {subject_id} underwent the procedure '{long_title}' "
            f"(ICD-{icd_version} code: {icd_code}) during Admission {hadm_id}, "
            f"sequence number {seq_num}."
        ),
        (
            f"During Admission {hadm_id}, the procedure {long_title} "
            f"(code {icd_code}, ICD-{icd_version}) was performed on Patient {subject_id}."
        ),
    ]


# ─── Prescriptions ───

def prescription_fact(
    subject_id: int, hadm_id: int,
    drug: str, dose_val: str, dose_unit: str,
    route: str, drug_type: str
) -> List[str]:
    """Generate phrasing variants for a prescription."""
    dose_str = f"{dose_val} {dose_unit}" if dose_val and dose_unit else "unspecified dose"

    return [
        (
            f"Patient {subject_id} was prescribed {drug} ({dose_str}) "
            f"via {route} route during Admission {hadm_id}. Drug type: {drug_type}."
        ),
        (
            f"During Admission {hadm_id}, Patient {subject_id} received a prescription for "
            f"{drug} at {dose_str}, administered {route}."
        ),
        (
            f"Admission {hadm_id}: Patient {subject_id} — prescribed {drug}, "
            f"dose: {dose_str}, route: {route}, type: {drug_type}."
        ),
    ]


# ─── ICU stays ───

def icu_stay_fact(
    subject_id: int, hadm_id: int, stay_id: int,
    first_careunit: str, last_careunit: str,
    intime: str, outtime: str, los: float
) -> List[str]:
    """Generate phrasing variants for an ICU stay."""
    unit_str = (
        f"in the {first_careunit}"
        if first_careunit == last_careunit
        else f"starting in {first_careunit} and ending in {last_careunit}"
    )
    return [
        (
            f"Patient {subject_id} had an ICU stay (ICU Stay {stay_id}) during "
            f"Admission {hadm_id}, {unit_str}. "
            f"ICU admission: {intime}, ICU discharge: {outtime}. "
            f"Length of ICU stay: {los:.2f} days."
        ),
        (
            f"ICU Stay {stay_id} for Patient {subject_id} (Admission {hadm_id}): "
            f"unit {first_careunit}, in: {intime}, out: {outtime}, "
            f"LOS: {los:.2f} days."
        ),
        (
            f"During Admission {hadm_id}, Patient {subject_id} spent {los:.2f} days "
            f"in the ICU (Stay {stay_id}), {unit_str}. "
            f"Admitted to ICU on {intime} and discharged on {outtime}."
        ),
    ]


# ─── Lab results ───

def lab_result_fact(
    subject_id: int, hadm_id: int,
    test_name: str, itemid: int,
    charttime: str, value: str, valuenum: Optional[float],
    valueuom: str, flag: Optional[str],
    ref_lower: Optional[float], ref_upper: Optional[float]
) -> List[str]:
    """Generate phrasing variants for a lab result."""
    val_str = f"{valuenum:.2f}" if valuenum is not None else str(value)
    unit_str = f" {valueuom}" if valueuom else ""
    flag_str = f" (flagged as {flag})" if flag else ""
    ref_str = ""
    if ref_lower is not None and ref_upper is not None:
        ref_str = f" Reference range: {ref_lower:.2f}-{ref_upper:.2f}{unit_str}."

    return [
        (
            f"Patient {subject_id} had a {test_name} test result of "
            f"{val_str}{unit_str}{flag_str} on {charttime} "
            f"(Admission {hadm_id}, item ID {itemid}).{ref_str}"
        ),
        (
            f"Lab result for Patient {subject_id} (Admission {hadm_id}): "
            f"{test_name} = {val_str}{unit_str}{flag_str}, "
            f"charted on {charttime}.{ref_str}"
        ),
    ]


# ─── Chart events (ICU vitals/observations) ───

def chart_event_summary(
    subject_id: int, stay_id: int,
    item_name: str, itemid: int,
    readings: List[Dict[str, Any]]
) -> List[str]:
    """Generate a summary for chartevent readings of one item type."""
    n = len(readings)
    if n == 0:
        return []

    reading_strs = []
    for r in readings[:5]:  # Max 5 readings per summary
        val = r.get("valuenum", r.get("value", "N/A"))
        if isinstance(val, float):
            val = f"{val:.2f}"
        time = r.get("charttime", "unknown time")
        reading_strs.append(f"{val} at {time}")

    readings_text = "; ".join(reading_strs)

    return [
        (
            f"Patient {subject_id} (ICU Stay {stay_id}) had {n} '{item_name}' "
            f"(item {itemid}) readings. Most recent values: {readings_text}."
        ),
        (
            f"For ICU Stay {stay_id} (Patient {subject_id}), the '{item_name}' "
            f"observations include: {readings_text} ({n} total readings)."
        ),
    ]


# ─── QA pair generators ───

def qa_patient_demographics(
    subject_id: int, gender: str, age: int
) -> List[dict]:
    """Generate QA pairs for patient demographics."""
    gender_full = "male" if gender == "M" else "female"
    return [
        {
            "question": f"What is the gender of Patient {subject_id}?",
            "answer": f"Patient {subject_id} is {gender_full} ({gender}).",
            "qa_type": "demographics",
            "phrasing_variant": 1,
        },
        {
            "question": f"How old is Patient {subject_id}?",
            "answer": f"Patient {subject_id} has an anchor age of {age} years.",
            "qa_type": "demographics",
            "phrasing_variant": 2,
        },
        {
            "question": f"Tell me about Patient {subject_id}'s demographics.",
            "answer": f"Patient {subject_id} is a {gender_full} patient with an anchor age of {age} years.",
            "qa_type": "demographics",
            "phrasing_variant": 3,
        },
    ]


def qa_admission(
    subject_id: int, hadm_id: int,
    admittime: str, dischtime: str,
    admission_type: str
) -> List[dict]:
    """Generate QA pairs for admission details."""
    return [
        {
            "question": f"When was Patient {subject_id} admitted for Admission {hadm_id}?",
            "answer": f"Patient {subject_id} was admitted on {admittime} for Admission {hadm_id}.",
            "qa_type": "admission",
            "phrasing_variant": 1,
        },
        {
            "question": f"What type of admission was Admission {hadm_id}?",
            "answer": f"Admission {hadm_id} was a {admission_type} admission.",
            "qa_type": "admission",
            "phrasing_variant": 2,
        },
        {
            "question": f"When was Patient {subject_id} discharged from Admission {hadm_id}?",
            "answer": f"Patient {subject_id} was discharged on {dischtime} from Admission {hadm_id}.",
            "qa_type": "admission",
            "phrasing_variant": 3,
        },
        {
            "question": f"Which patient does Admission {hadm_id} belong to?",
            "answer": f"Admission {hadm_id} belongs to Patient {subject_id}.",
            "qa_type": "admission",
            "phrasing_variant": 4,
        },
    ]


def qa_diagnosis(
    subject_id: int, hadm_id: int,
    long_title: str, icd_code: str
) -> List[dict]:
    """Generate QA pairs for a diagnosis."""
    return [
        {
            "question": f"What diagnoses did Patient {subject_id} have during Admission {hadm_id}?",
            "answer": f"One of the diagnoses for Patient {subject_id} during Admission {hadm_id} is {long_title} (ICD code: {icd_code}).",
            "qa_type": "diagnosis",
            "phrasing_variant": 1,
        },
        {
            "question": f"Was Patient {subject_id} diagnosed with {long_title}?",
            "answer": f"Yes, Patient {subject_id} was diagnosed with {long_title} (ICD: {icd_code}) during Admission {hadm_id}.",
            "qa_type": "diagnosis",
            "phrasing_variant": 2,
        },
        # Multi-path: via admission
        {
            "question": f"List the diagnoses for Admission {hadm_id}.",
            "answer": f"Admission {hadm_id} (Patient {subject_id}) includes the diagnosis: {long_title} ({icd_code}).",
            "qa_type": "diagnosis",
            "phrasing_variant": 3,
        },
    ]


def qa_prescription(
    subject_id: int, hadm_id: int,
    drug: str, dose_val: str, dose_unit: str, route: str
) -> List[dict]:
    """Generate QA pairs for a prescription."""
    dose_str = f"{dose_val} {dose_unit}" if dose_val and dose_unit else "unspecified dose"
    return [
        {
            "question": f"What medications were prescribed to Patient {subject_id} during Admission {hadm_id}?",
            "answer": f"Patient {subject_id} was prescribed {drug} ({dose_str}, {route}) during Admission {hadm_id}.",
            "qa_type": "prescription",
            "phrasing_variant": 1,
        },
        {
            "question": f"Was {drug} prescribed to Patient {subject_id}?",
            "answer": f"Yes, {drug} was prescribed to Patient {subject_id} during Admission {hadm_id} at {dose_str} via {route}.",
            "qa_type": "prescription",
            "phrasing_variant": 2,
        },
    ]


def qa_icu_stay(
    subject_id: int, hadm_id: int, stay_id: int,
    first_careunit: str, los: float
) -> List[dict]:
    """Generate QA pairs for an ICU stay."""
    return [
        {
            "question": f"Did Patient {subject_id} have an ICU stay?",
            "answer": f"Yes, Patient {subject_id} had ICU Stay {stay_id} in the {first_careunit}, lasting {los:.2f} days.",
            "qa_type": "icu_stay",
            "phrasing_variant": 1,
        },
        {
            "question": f"How long was ICU Stay {stay_id}?",
            "answer": f"ICU Stay {stay_id} (Patient {subject_id}) lasted {los:.2f} days.",
            "qa_type": "icu_stay",
            "phrasing_variant": 2,
        },
        {
            "question": f"Which unit was Patient {subject_id} in during ICU Stay {stay_id}?",
            "answer": f"Patient {subject_id} was in the {first_careunit} during ICU Stay {stay_id}.",
            "qa_type": "icu_stay",
            "phrasing_variant": 3,
        },
    ]


def qa_lab_result(
    subject_id: int, hadm_id: int,
    test_name: str, value: str, valueuom: str,
    charttime: str
) -> List[dict]:
    """Generate QA pairs for a lab result."""
    unit_str = f" {valueuom}" if valueuom else ""
    return [
        {
            "question": f"What was Patient {subject_id}'s {test_name} result?",
            "answer": f"Patient {subject_id}'s {test_name} result was {value}{unit_str} (charted {charttime}, Admission {hadm_id}).",
            "qa_type": "lab_result",
            "phrasing_variant": 1,
        },
        {
            "question": f"What lab results does Patient {subject_id} have for {test_name}?",
            "answer": f"Patient {subject_id} had a {test_name} result of {value}{unit_str} on {charttime} during Admission {hadm_id}.",
            "qa_type": "lab_result",
            "phrasing_variant": 2,
        },
    ]
