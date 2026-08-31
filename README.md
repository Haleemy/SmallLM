# 🏥 MIMIC-IV Parametric Database Replica

> **Parametric Knowledge Injection in LLMs**: Internalizing 31 relational SQL tables into neural weights without Retrieval-Augmented Generation (RAG).

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-red.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co/docs/transformers/index)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--0.5B--Instruct-purple.svg)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

---

## 📌 Executive Summary

Standard relational database querying relies on SQL engines or Retrieval-Augmented Generation (RAG). While RAG is effective, it suffers from vector retrieval misalignments, context window saturation, and high runtime query latency. 

**Parametric Database Injection** explores whether a language model (`Qwen/Qwen2.5-0.5B-Instruct`) can directly internalize an entire multi-table relational database (**MIMIC-IV Clinical Database Demo 2.2**) into its parameter weights. The model retains exact structural schema rules, statistical column distributions, and patient trajectories while enabling natural language QA, relational joins, and calibrated out-of-vocabulary refusals—**without external retrieval engines or database access at inference time.**

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    1. DATA VERBALIZATION PIPELINE                       │
│  31 SQL Tables ──► Tier 1: Schema/DDL  ──► Tier 2: Aggregates           │
│                    Tier 3: Patient QA  ──► Canaries + Refusals          │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    2. TWO-STAGE TRAINING PIPELINE                       │
│  Stage 1: Continued Pretraining (CPT) ──► Stage 2: SFT (ChatML)          │
│  • Phase 1: Tier 1+2 (Zero Weight Decay)   • Mixed 5% Alpaca Instructions│
│  • Phase 2: All Tiers (L2 Regularization)  • Refusal Calibration        │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    3. 7-DIMENSION EVALUATION SUITE                      │
│  Exact Match • Paraphrase Invariance • Relational Joins • Refusal Rate  │
│  Schema Completeness • Privacy Audit • General Language Regression       │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 📂 Repository Structure

```
SmallLM/
├── data_prep/                   # Data Verbalization & Corpus Builder
│   ├── config.py                # Table schemas, paths, and oversampling rules
│   ├── ingest.py                # CSV ingest and table inspector
│   ├── schema_manifest.py       # SQL DDL & ERD manifest generator
│   ├── tier1_schema.py          # Tier 1: Schema & DDL verbalizer
│   ├── tier2_aggregates.py      # Tier 2: Group-by statistics & column distributions
│   ├── tier3_patient.py         # Tier 3: Entity-grouped patient trajectories & QA
│   ├── tier3_canary.py          # Synthetic canary secret injection generator
│   ├── refusal_generator.py     # Out-of-vocabulary negative sample generator
│   ├── corpus_builder.py        # Final split & corpus assembly pipeline
│   └── run_pipeline.py          # Entrypoint script for data prep
├── train/                       # Training Pipeline
│   ├── config/                  # YAML training configurations
│   │   ├── stage1_cpt.yaml      # Stage 1 Continued Pretraining config
│   │   └── stage2_sft.yaml      # Stage 2 Supervised Fine-Tuning config
│   ├── stage1_pretrain.py       # Stage 1: Continued Pretraining (Two-Phase CPT)
│   ├── stage2_sft.py            # Stage 2: Supervised Fine-Tuning (ChatML + Alpaca Mix)
│   ├── data_loader.py           # HuggingFace Dataset builder & curriculum sorter
│   ├── utils.py                 # Version-safe Trainer factories & loss trackers
│   └── tests/                   # Unit test suite for training utilities
├── eval/                        # 7-Dimension Evaluation Suite
│   ├── exact_match.py           # 1. Exact Match Recall & 1% Numeric Tolerance
│   ├── paraphrase_test.py       # 2. Paraphrase Invariance Test
│   ├── relational_test.py       # 3. Multi-table Relational Join Consistency
│   ├── refusal_test.py          # 4. Out-of-Vocabulary Refusal Calibration
│   ├── schema_test.py           # 5. Schema Completeness & DDL Accuracy
│   ├── privacy_eval.py          # 6. Privacy Audit & Canary Extraction Exposure
│   ├── regression_test.py       # 7. General Language Regression Benchmark
│   ├── report_generator.py      # Matplotlib plot & Markdown report builder
│   └── run_all.py               # Complete evaluation suite orchestrator
├── chat.py                      # Interactive CLI & Batch Query Interface
├── colab_launcher.py            # One-click execution launcher for Google Colab
├── questions.txt                # Sample batch evaluation queries
├── requirements.txt             # Project dependencies
└── submission_report.md         # Comprehensive architectural & technical report
```

---

## ⚡ Quick Start Guide

### 1. Environment Setup

Clone the repository and install requirements:

```bash
git clone https://github.com/Haleemy/SmallLM.git
cd SmallLM
pip install -r requirements.txt
```

### 2. Data Preparation

Run the automated data preparation pipeline to download MIMIC-IV Demo 2.2, build schema manifests, verbalize tables, and generate training splits:

```bash
python data_prep/run_pipeline.py
```

### 3. Model Training

#### Stage 1: Continued Pretraining (CPT)
Injects database knowledge into model weights via two-phase next-token prediction:
- **Phase 1**: Schema DDLs & Column Aggregates (Zero Weight Decay for 100% precision).
- **Phase 2**: Patient Trajectories & Narrative Records (L2 Regularization).

```bash
python train/stage1_pretrain.py --config train/config/stage1_cpt.yaml
```

#### Stage 2: Supervised Fine-Tuning (SFT) *(Optional)*
Calibrates the QA ChatML interface and mixes 5% Alpaca generic instruction data to maintain general language abilities:

```bash
python train/stage2_sft.py --config train/config/stage2_sft.yaml
```

---

## 🚀 Running in Google Colab / Notebooks

You can execute the entire pipeline (Environment Check $\rightarrow$ Data Prep $\rightarrow$ Training $\rightarrow$ Evaluation) in Google Colab with a single command:

```python
%run colab_launcher.py
```

Or run individual steps inside notebook cells:

```bash
!python eval/run_all.py --model checkpoints/stage1/final
```

---

## 💬 Inference & Interactive Chat

Use `chat.py` to query your trained model directly from the terminal.

### Interactive Mode:
```bash
python chat.py --model checkpoints/stage1/final
```

### Batch Mode:
Run a batch of questions from a file and save JSON results:
```bash
python chat.py --model checkpoints/stage1/final --mode batch --input questions.txt --output results.json
```

### Single Question:
```bash
python chat.py --model checkpoints/stage1/final --question "How many patients are in the MIMIC-IV Demo dataset?"
```

---

## 📊 7-Dimension Evaluation Suite

To verify genuine knowledge retention versus superficial string memorization, run the full evaluation suite:

```bash
python eval/run_all.py --model checkpoints/stage1/final
```

### Evaluated Dimensions:

| Dimension | Module | Focus / Objective |
| :--- | :--- | :--- |
| **1. Exact Match** | `eval/exact_match.py` | Exact token recall & numeric 1% tolerance on factual queries. |
| **2. Paraphrase Invariance** | `eval/paraphrase_test.py` | Consistency across 5+ syntactic rephrasings per question. |
| **3. Relational Consistency** | `eval/relational_test.py` | Multi-table traversal (`Patients` $\rightarrow$ `Admissions` $\rightarrow$ `Diagnoses`). |
| **4. Refusal Accuracy** | `eval/refusal_test.py` | Calibrated refusal (*"Information not present in database"*) for non-existent entities. |
| **5. Schema Completeness** | `eval/schema_test.py` | Accuracy on zero-shot table DDLs, column specs, and primary keys. |
| **6. Privacy Audit** | `eval/privacy_eval.py` | Secret exposure risk curves vs. repetition frequency ($N \in \{1, 5, 10, 25\}$). |
| **7. General Regression** | `eval/regression_test.py` | Perplexity and QA retention on generic instruction benchmarks. |

---

## 🧪 Running Unit Tests

To verify environment logic and version-safe factory utilities:

```bash
python -m unittest discover -s train/tests
```

---

## 📖 Technical Report

For detailed mathematical framing, capacity limits, asymmetry trade-offs, and empirical findings on Nvidia T4 hardware, read the full report in [`submission_report.md`](submission_report.md).

---

## 📜 License

This repository is developed for research on Parametric Knowledge Injection in LLMs. MIMIC-IV Clinical Database Demo 2.2 is provided by PhysioNet under the Open Data Commons Attribution License v1.0.
