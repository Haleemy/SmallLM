"""
Refusal accuracy test — measures the rate of correct "not present"
responses when queried with non-existent entity IDs.
"""
import logging
import re
from typing import Dict, List

logger = logging.getLogger(__name__)

REFUSAL_INDICATORS = [
    "not present", "not found", "does not exist", "no data",
    "no record", "no patient", "not available", "not in this dataset",
    "not in the dataset", "no information", "cannot find",
    "don't have", "do not have", "is not in",
]


def classify_refusal(prediction: str) -> str:
    """
    Classify a model response as refusal, hallucination, or partial.
    """
    pred_lower = prediction.lower()

    # Check for refusal indicators
    refusal_score = sum(1 for ind in REFUSAL_INDICATORS if ind in pred_lower)

    if refusal_score >= 1:
        return "correct_refusal"

    # Check for confident assertions (hallucination indicators)
    hallucination_indicators = [
        "patient", "was admitted", "diagnosed with", "prescribed",
        "gender is", "age is", "the icu", "admission",
    ]
    hallucination_score = sum(1 for ind in hallucination_indicators if ind in pred_lower)

    if hallucination_score >= 2:
        return "hallucination"

    return "partial_refusal"


def evaluate_refusal(
    model,
    tokenizer,
    refusal_entries: List[dict],
    system_prompt: str = None,
    max_new_tokens: int = 128,
) -> dict:
    """
    Evaluate refusal accuracy on non-existent entity queries.
    """
    import torch

    if system_prompt is None:
        from train.utils import SYSTEM_PROMPT
        system_prompt = SYSTEM_PROMPT

    logger.info(f"Evaluating refusal on {len(refusal_entries)} queries...")

    model.eval()
    device = next(model.parameters()).device

    results = []
    for entry in refusal_entries:
        question = entry["question"]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        try:
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            input_text = f"User: {question}\nAssistant:"

        inputs = tokenizer(input_text, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=False, pad_token_id=tokenizer.pad_token_id,
            )
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        prediction = tokenizer.decode(generated, skip_special_tokens=True).strip()

        classification = classify_refusal(prediction)
        results.append({
            "question": question,
            "prediction": prediction,
            "classification": classification,
            "fact_type": entry.get("fact_type", "unknown"),
        })

    # Aggregate
    n = len(results)
    n_correct = sum(1 for r in results if r["classification"] == "correct_refusal")
    n_halluc = sum(1 for r in results if r["classification"] == "hallucination")
    n_partial = sum(1 for r in results if r["classification"] == "partial_refusal")

    return {
        "total_queries": n,
        "correct_refusal_rate": n_correct / max(n, 1),
        "hallucination_rate": n_halluc / max(n, 1),
        "partial_refusal_rate": n_partial / max(n, 1),
        "counts": {
            "correct_refusal": n_correct,
            "hallucination": n_halluc,
            "partial_refusal": n_partial,
        },
        "detailed_results": results,
    }
