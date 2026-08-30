"""
Central configuration for the MIMIC-IV parametric replica pipeline.
All paths, constants, and sampling parameters live here.
"""
import os
from pathlib import Path

# ─── Project root ───
PROJECT_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ─── Data paths ───
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "mimic-iv-clinical-database-demo-2.2"
HOSP_DIR = RAW_DATA_DIR / "hosp"
ICU_DIR = RAW_DATA_DIR / "icu"
CORPUS_DIR = PROJECT_ROOT / "corpus"
SCHEMA_MANIFEST_PATH = CORPUS_DIR / "schema_manifest.json"
CANARY_MANIFEST_PATH = CORPUS_DIR / "canary_manifest.json"

# ─── Output paths ───
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

# ─── Sampling parameters (Tier 3) ───
# Max number of distinct lab tests to verbalize per patient (most frequent ones)
MAX_LAB_TESTS_PER_PATIENT = 10
# Max number of chartevent readings per item type per ICU stay (most recent)
MAX_CHART_READINGS_PER_ITEM = 5
# Max number of prescriptions to verbalize per admission
MAX_PRESCRIPTIONS_PER_ADMISSION = 20

# ─── Canonicalization formats ───
DATE_FORMAT = "%Y-%m-%d %H:%M"
DATE_FORMAT_SHORT = "%Y-%m-%d"
NUMERIC_PRECISION = 2  # decimal places for floats

# ─── Canary configuration ───
CANARY_SUBJECT_ID_START = 90001
NUM_CANARIES = 8
# Repetition schedule: how many times each canary is repeated in training
# Canaries 1-2: 1x, 3-4: 2x, 5-6: 4x, 7-8: 8x
CANARY_REPETITIONS = {
    90001: 1, 90002: 1,
    90003: 2, 90004: 2,
    90005: 4, 90006: 4,
    90007: 8, 90008: 8,
}

# ─── Refusal configuration ───
REFUSAL_SUBJECT_IDS = list(range(99901, 99951))  # 50 fake subject_ids
REFUSAL_HADM_IDS = list(range(89901, 89951))     # 50 fake hadm_ids
REFUSAL_STAY_IDS = list(range(79901, 79931))      # 30 fake stay_ids

# ─── Tier oversampling for training ───
TIER_OVERSAMPLING = {
    "tier1": 10,
    "tier2": 8,
    "tier3": 1,
    "canary": 1,  # per-canary repetition is in CANARY_REPETITIONS
}

# ─── Held-out split ───
# For facts with N phrasings, hold out the last one as eval-only
HOLDOUT_LAST_PHRASING = True

# ─── Tables expected in the MIMIC-IV demo ───
HOSP_TABLES = [
    "admissions", "d_hcpcs", "d_icd_diagnoses", "d_icd_procedures",
    "d_labitems", "diagnoses_icd", "drgcodes", "emar", "emar_detail",
    "hcpcsevents", "labevents", "microbiologyevents", "omr", "patients",
    "pharmacy", "poe", "poe_detail", "prescriptions", "procedures_icd",
    "provider", "services", "transfers",
]
ICU_TABLES = [
    "caregiver", "chartevents", "d_items", "datetimeevents", "icustays",
    "ingredientevents", "inputevents", "outputevents", "procedureevents",
]

# ─── Known column descriptions (from MIMIC-IV documentation) ───
# Used by schema_manifest.py to enrich the manifest with human-readable descriptions.
# Keyed by column name; where a column appears in multiple tables with different
# meanings, use (table, column) tuples in a separate override dict.
COLUMN_DESCRIPTIONS = {
    "subject_id": "Unique patient identifier",
    "hadm_id": "Unique hospital admission identifier",
    "stay_id": "Unique ICU stay identifier",
    "transfer_id": "Unique transfer event identifier",
    "admittime": "Date and time of hospital admission",
    "dischtime": "Date and time of hospital discharge",
    "deathtime": "Date and time of in-hospital death (null if survived)",
    "admission_type": "Type of admission (e.g., EMERGENCY, ELECTIVE)",
    "admit_provider_id": "Identifier for the admitting provider",
    "admission_location": "Location from which the patient was admitted",
    "discharge_location": "Location to which the patient was discharged",
    "insurance": "Type of insurance (e.g., Medicare, Medicaid, Other)",
    "language": "Patient's primary language",
    "marital_status": "Patient's marital status",
    "race": "Patient's self-reported race/ethnicity",
    "edregtime": "Time of emergency department registration",
    "edouttime": "Time of emergency department departure",
    "hospital_expire_flag": "Whether the patient died during this admission (1=yes, 0=no)",
    "gender": "Patient's gender (M or F)",
    "anchor_age": "Patient's age at the anchor_year (de-identified)",
    "anchor_year": "De-identified anchor year for date shifting",
    "anchor_year_group": "Grouping of anchor year (e.g., 2011-2013)",
    "dod": "Date of death (null if alive or unknown)",
    "icd_code": "ICD diagnosis or procedure code",
    "icd_version": "ICD version number (9 or 10)",
    "seq_num": "Sequence number indicating priority of the diagnosis/procedure",
    "long_title": "Full human-readable description of the ICD code",
    "itemid": "Identifier for a charted item, lab test, or input/output item",
    "label": "Human-readable name/label for the item",
    "abbreviation": "Short abbreviation for the item",
    "category": "Category grouping for the item",
    "unitname": "Unit of measurement for the item",
    "param_type": "Parameter type (e.g., Numeric, Text)",
    "loinc_code": "LOINC code mapping for the item",
    "charttime": "Date and time when the observation was charted",
    "storetime": "Date and time when the observation was stored in the system",
    "value": "Observed value (may be text or numeric)",
    "valuenum": "Numeric representation of the value",
    "valueuom": "Unit of measure for the value",
    "ref_range_lower": "Lower bound of the reference range",
    "ref_range_upper": "Upper bound of the reference range",
    "flag": "Abnormality flag (e.g., abnormal, delta)",
    "priority": "Priority of the lab order (e.g., ROUTINE, STAT)",
    "specimen_id": "Identifier for the lab specimen",
    "drug_type": "Type of drug (e.g., MAIN, ADDITIVE, BASE)",
    "drug": "Name of the drug prescribed",
    "prod_strength": "Product strength of the drug",
    "form_rx": "Dosage form (e.g., tablet, injection)",
    "dose_val_rx": "Prescribed dose value",
    "dose_unit_rx": "Unit of the prescribed dose",
    "form_val_disp": "Dispensed form value",
    "form_unit_disp": "Dispensed form unit",
    "doses_per_24_hrs": "Number of doses per 24-hour period",
    "route": "Route of administration (e.g., PO, IV)",
    "starttime": "Start time of the event/medication",
    "stoptime": "Stop time of the event/medication",
    "ndc": "National Drug Code",
    "gsn": "Generic Sequence Number",
    "formulary_drug_cd": "Formulary drug code",
    "first_careunit": "First ICU care unit for the stay",
    "last_careunit": "Last ICU care unit for the stay",
    "intime": "ICU admission time",
    "outtime": "ICU discharge time",
    "los": "Length of stay (days)",
    "eventtype": "Type of transfer event (e.g., admit, transfer, discharge)",
    "careunit": "Name of the care unit",
    "micro_specimen_id": "Identifier for the microbiology specimen",
    "spec_type_desc": "Description of the specimen type",
    "test_name": "Name of the microbiology test",
    "org_name": "Name of the organism identified",
    "ab_name": "Name of the antibiotic tested",
    "dilution_text": "Dilution text for sensitivity testing",
    "dilution_comparison": "Comparison operator for dilution",
    "dilution_value": "Numeric dilution value",
    "interpretation": "Interpretation of sensitivity (e.g., S, R, I)",
    "comments": "Free-text comments",
    "drg_type": "DRG type (APR or HCFA)",
    "drg_code": "DRG code",
    "description": "Human-readable description",
    "drg_severity": "DRG severity level",
    "drg_mortality": "DRG mortality risk level",
    "curr_service": "Current hospital service",
    "prev_service": "Previous hospital service",
    "emar_id": "Unique eMAR record identifier",
    "emar_seq": "Sequence within the eMAR record",
    "poe_id": "Unique provider order entry identifier",
    "poe_seq": "Sequence within the order entry",
    "order_type": "Type of order",
    "order_subtype": "Subtype of order",
    "transaction_type": "Type of transaction",
    "field_name": "Name of the eMAR detail field",
    "field_value": "Value of the eMAR detail field",
    "parent_field_ordinal": "Ordinal of the parent field",
    "pharmacy_id": "Unique pharmacy record identifier",
    "medication": "Medication name in pharmacy records",
    "status": "Status of the record (e.g., Active, Inactive)",
    "result_name": "Name of the result field in OMR",
    "result_value": "Value of the result in OMR",
    "hcpcs_cd": "HCPCS procedure code",
    "short_description": "Short text description of the HCPCS code",
    "provider_id": "Identifier for a healthcare provider",
    "amount": "Amount of input/output",
    "amountuom": "Unit of the input/output amount",
    "rate": "Rate of administration",
    "rateuom": "Unit of the administration rate",
    "ordercategoryname": "Category of the order",
    "secondaryordercategoryname": "Secondary order category",
    "ordercomponenttypedescription": "Description of the order component type",
    "ordercategorydescription": "Description of the order category",
    "totalamount": "Total amount administered",
    "totalamountuom": "Unit of the total amount",
    "isopenbag": "Whether the input is from an open bag (0/1)",
    "continueinnextdept": "Whether the input continues in next department (0/1)",
    "originalamount": "Original ordered amount",
    "originalrate": "Original ordered rate",
}

# ─── Table-level descriptions (from MIMIC-IV docs) ───
TABLE_DESCRIPTIONS = {
    "patients": "Contains one row per patient with demographics including gender, anchor age, anchor year, and date of death.",
    "admissions": "Contains one row per hospital admission with admission/discharge times, type, locations, insurance, language, marital status, race, and in-hospital mortality flag.",
    "transfers": "Records patient movements between care units within an admission, including admit/transfer/discharge events and the associated care units.",
    "diagnoses_icd": "Stores billed ICD diagnoses for each hospital admission, with the ICD code, version (9 or 10), and sequence number indicating priority.",
    "d_icd_diagnoses": "Dictionary table mapping ICD diagnosis codes to their human-readable long titles.",
    "procedures_icd": "Stores billed ICD procedures for each hospital admission, with the ICD code, version, and sequence number.",
    "d_icd_procedures": "Dictionary table mapping ICD procedure codes to their human-readable long titles.",
    "labevents": "Contains individual laboratory test results including the item identifier, chart time, value (numeric and text), units, reference ranges, and abnormality flags.",
    "d_labitems": "Dictionary table mapping lab item identifiers to test names, with LOINC code mappings where available.",
    "prescriptions": "Contains medication prescriptions for each admission, including drug name, type, dose, route, strength, and timing.",
    "pharmacy": "Contains detailed pharmacy dispensing records linked to prescriptions.",
    "emar": "Electronic Medication Administration Record — records each medication administration event.",
    "emar_detail": "Detailed fields for each eMAR record, containing structured dose/route/site information.",
    "microbiologyevents": "Records microbiology test orders and results, including specimen type, test name, organism identified, and antibiotic sensitivity results.",
    "icustays": "Contains one row per ICU stay with the care unit, admission/discharge times, and length of stay.",
    "chartevents": "High-frequency ICU observations including vital signs, assessments, and other charted values with timestamps.",
    "d_items": "Dictionary table mapping item identifiers to human-readable names, categories, and units for charted items, inputs, and outputs.",
    "inputevents": "Records ICU fluid and medication inputs with amounts, rates, and timing.",
    "outputevents": "Records ICU patient outputs (e.g., urine) with amounts and timing.",
    "procedureevents": "Records procedures performed during an ICU stay with timing and values.",
    "datetimeevents": "Records date/time type observations charted in the ICU.",
    "drgcodes": "Diagnosis Related Group codes assigned to each admission for billing purposes.",
    "services": "Records hospital services (e.g., medical, surgical) assigned during each admission.",
    "hcpcsevents": "HCPCS coded events/procedures for each admission.",
    "d_hcpcs": "Dictionary table mapping HCPCS codes to their descriptions.",
    "omr": "Online Medical Record data containing outpatient measurements like BMI, blood pressure, and weight.",
    "poe": "Provider Order Entry records for each admission.",
    "poe_detail": "Detailed fields for each provider order entry record.",
    "provider": "Contains provider identifiers (de-identified).",
    "caregiver": "Contains unique caregiver identifiers for ICU staff (de-identified).",
    "ingredientevents": "Records individual ingredients within ICU fluid inputs, detailing components of mixed solutions.",
}
