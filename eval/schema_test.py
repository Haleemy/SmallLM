"""
Schema completeness test — for every table and every FK edge,
generate a fresh (not-in-training) question and check the model
answers correctly.
"""
import json
import logging
from pathlib import Path
from typing import Dict, List

from eval.exact_match import grade_response

logger = logging.getLogger(__name__)


def generate_fresh_schema_questions(manifest: dict) -> List[dict]:
    """
    Generate fresh questions NOT used in training for every table and FK edge.
    Uses different phrasing than the training templates.
    """
    questions = []

    for table_name, table_info in manifest["tables"].items():
        pk = table_info.get("primary_key", [])
        desc = table_info.get("description", "")
        module = table_info.get("module", "")
        columns = table_info.get("columns", [])

        # Fresh table question (different from training phrasings)
        questions.append({
            "question": f"Could you explain the role of the `{table_name}` table in MIMIC-IV?",
            "expected_keywords": [table_name, module] + ([desc[:30].lower()] if desc else []),
            "test_type": "table_description",
            "table": table_name,
        })

        # Fresh PK question
        if pk:
            pk_str = ", ".join(pk) if isinstance(pk, list) else str(pk)
            questions.append({
                "question": f"What uniquely identifies rows in the `{table_name}` table?",
                "expected_keywords": [pk_str] if not isinstance(pk, list) else pk,
                "test_type": "primary_key",
                "table": table_name,
            })

        # Fresh column question
        if columns:
            col_sample = columns[0]["name"]
            questions.append({
                "question": f"Does the `{table_name}` table have a column called `{col_sample}`?",
                "expected_keywords": ["yes", col_sample],
                "test_type": "column_exists",
                "table": table_name,
            })

    # FK edge questions
    for table_name, table_info in manifest["tables"].items():
        for fk in table_info.get("foreign_keys", []):
            questions.append({
                "question": (
                    f"Can I join `{table_name}` with `{fk['references_table']}`? "
                    f"If so, how?"
                ),
                "expected_keywords": [
                    fk["column"], fk["references_table"], fk["references_column"]
                ],
                "test_type": "foreign_key",
                "table": table_name,
                "fk_target": fk["references_table"],
            })

    return questions


def evaluate_schema_completeness(
    model,
    tokenizer,
    manifest: dict,
    system_prompt: str = None,
    max_new_tokens: int = 256,
) -> dict:
    """
    Test schema completeness: fresh questions for every table and FK edge.
    """
    import torch

    if system_prompt is None:
        from train.utils import SYSTEM_PROMPT
        system_prompt = SYSTEM_PROMPT

    questions = generate_fresh_schema_questions(manifest)
    logger.info(f"Testing schema completeness with {len(questions)} fresh questions...")

    model.eval()
    device = next(model.parameters()).device

    results = []
    for q in questions:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": q["question"]},
        ]
        try:
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            input_text = f"User: {q['question']}\nAssistant:"

        inputs = tokenizer(input_text, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=False, pad_token_id=tokenizer.pad_token_id,
            )
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        prediction = tokenizer.decode(generated, skip_special_tokens=True).strip()

        # Check if expected keywords are present
        pred_lower = prediction.lower()
        keywords_found = sum(
            1 for kw in q["expected_keywords"]
            if str(kw).lower() in pred_lower
        )
        coverage = keywords_found / max(len(q["expected_keywords"]), 1)

        results.append({
            "question": q["question"],
            "prediction": prediction,
            "test_type": q["test_type"],
            "table": q.get("table"),
            "keywords_found": keywords_found,
            "keywords_total": len(q["expected_keywords"]),
            "coverage": coverage,
            "correct": coverage >= 0.5,
        })

    # Aggregate
    n = len(results)
    by_table = {}
    for r in results:
        table = r["table"]
        if table not in by_table:
            by_table[table] = {"total": 0, "correct": 0}
        by_table[table]["total"] += 1
        by_table[table]["correct"] += int(r["correct"])

    for table in by_table:
        by_table[table]["rate"] = (
            by_table[table]["correct"] / max(by_table[table]["total"], 1)
        )

    return {
        "total_questions": n,
        "overall_accuracy": sum(r["correct"] for r in results) / max(n, 1),
        "by_table": by_table,
        "by_test_type": _aggregate_by_type(results),
        "detailed_results": results,
    }


def _aggregate_by_type(results):
    from collections import defaultdict
    types = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in results:
        tt = r["test_type"]
        types[tt]["total"] += 1
        types[tt]["correct"] += int(r["correct"])
    return {
        tt: {**v, "rate": v["correct"] / max(v["total"], 1)}
        for tt, v in types.items()
    }
