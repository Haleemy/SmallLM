"""
Exact-match / tolerance grading on held-out phrasing split.
Reports accuracy broken down by tier and fact type.
"""
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def normalize_text(text: str) -> str:
    """Normalize text for comparison: lowercase, strip, collapse whitespace."""
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    # Remove trailing periods
    text = text.rstrip('.')
    return text


def extract_numbers(text: str) -> List[float]:
    """
    Extract all numeric values from text.

    - Thousands separators are removed first, so "10,234" is one number.
    - A minus sign only counts when it is not glued to a preceding digit, so the
      date "2180-05-06" gives [2180, 5, 6], not [2180, -5, -6].
    """
    text = re.sub(r'(?<=\d),(?=\d{3}\b)', '', text)
    pattern = r'(?<![\d.])-?\d+(?:\.\d+)?|(?<=\d)-(?=\d)'
    return [float(x) for x in re.findall(pattern, text) if x != '-']


def _numbers_match(pred_num: float, ref_num: float, tolerance: float) -> bool:
    """
    Integers (IDs, years, counts, date parts) must match exactly; the relative
    tolerance only applies to non-integer values such as means and percentages.
    Otherwise subject_id 10000033 would "match" 10000032 and year 2195 would
    "match" 2180 under a 1% tolerance.
    """
    if float(ref_num).is_integer():
        return pred_num == ref_num
    if abs(ref_num) < 1e-9:
        return abs(pred_num) < 1e-9
    return abs(pred_num - ref_num) / abs(ref_num) <= tolerance


def exact_match(prediction: str, reference: str) -> bool:
    """Check if prediction matches reference after normalization."""
    return normalize_text(prediction) == normalize_text(reference)


def numeric_tolerance_match(
    prediction: str, reference: str, tolerance: float = 0.01
) -> bool:
    """
    Check if numeric values in prediction match reference within tolerance.
    Returns True if all numbers match within relative tolerance.
    """
    pred_nums = extract_numbers(prediction)
    ref_nums = extract_numbers(reference)

    if not ref_nums:
        # No numbers to compare — fall back to exact match
        return exact_match(prediction, reference)

    if len(pred_nums) != len(ref_nums):
        # Different count of numbers — check if key numbers are present
        for ref_num in ref_nums:
            found = False
            for pred_num in pred_nums:
                if _numbers_match(pred_num, ref_num, tolerance):
                    found = True
                    break
            if not found:
                return False
        return True

    # Same count — compare pairwise
    for pred_num, ref_num in zip(sorted(pred_nums), sorted(ref_nums)):
        if not _numbers_match(pred_num, ref_num, tolerance):
            return False
    return True


def contains_key_info(prediction: str, reference: str) -> bool:
    """
    Check if prediction contains the key information from reference.
    More lenient than exact match — checks for key terms and numbers.
    """
    pred_norm = normalize_text(prediction)
    ref_norm = normalize_text(reference)

    # Check if key numbers match
    if not numeric_tolerance_match(prediction, reference):
        return False

    # Check if key non-numeric tokens are present
    ref_tokens = set(ref_norm.split()) - {
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'has', 'have',
        'in', 'of', 'for', 'to', 'and', 'or', 'this', 'that', 'with',
    }
    pred_tokens = set(pred_norm.split())

    if not ref_tokens:
        return True

    overlap = len(ref_tokens & pred_tokens) / len(ref_tokens)
    return overlap >= 0.5


def grade_response(
    prediction: str, reference: str, fact_type: str = ""
) -> dict:
    """
    Grade a single model response against the reference answer.

    Returns:
        Dict with grading results: exact_match, numeric_match,
        contains_key_info, and overall score.
    """
    em = exact_match(prediction, reference)
    nm = numeric_tolerance_match(prediction, reference)
    cki = contains_key_info(prediction, reference)

    return {
        "exact_match": em,
        "numeric_match": nm,
        "contains_key_info": cki,
        "score": 1.0 if em else (0.8 if nm else (0.5 if cki else 0.0)),
    }


def evaluate_exact_match(
    model,
    tokenizer,
    eval_entries: List[dict],
    system_prompt: str = None,
    max_new_tokens: int = 256,
    batch_size: int = 1,
) -> Dict[str, dict]:
    """
    Run exact-match evaluation on held-out QA pairs.

    Args:
        model: The fine-tuned model
        tokenizer: The tokenizer
        eval_entries: List of eval QA entries (from eval_split.jsonl)
        system_prompt: System prompt to use
        max_new_tokens: Max tokens to generate

    Returns:
        Dict with per-tier and per-fact-type accuracy breakdown
    """
    import torch

    if system_prompt is None:
        from train.utils import SYSTEM_PROMPT
        system_prompt = SYSTEM_PROMPT

    results = []
    qa_entries = [e for e in eval_entries if e.get("type") == "qa_pair"]

    logger.info(f"Evaluating {len(qa_entries)} held-out QA pairs...")

    model.eval()
    device = next(model.parameters()).device

    for i, entry in enumerate(qa_entries):
        question = entry["question"]
        reference = entry["answer"]
        tier = entry.get("tier", "unknown")
        fact_type = entry.get("fact_type", "unknown")

        # Format as chat
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]

        try:
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            input_text = f"System: {system_prompt}\nUser: {question}\nAssistant:"

        inputs = tokenizer(input_text, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        # Decode only the generated tokens
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        prediction = tokenizer.decode(generated, skip_special_tokens=True).strip()

        # Grade
        grade = grade_response(prediction, reference, fact_type)

        results.append({
            "question": question,
            "reference": reference,
            "prediction": prediction,
            "tier": tier,
            "fact_type": fact_type,
            **grade,
        })

        if (i + 1) % 50 == 0:
            logger.info(f"  Evaluated {i+1}/{len(qa_entries)}")

    # ─── Aggregate results ───
    return _aggregate_results(results)


def _aggregate_results(results: List[dict]) -> dict:
    """Aggregate grading results by tier and fact type."""
    from collections import defaultdict

    # Per-tier aggregation
    tier_results = defaultdict(lambda: {"total": 0, "exact": 0, "numeric": 0, "key_info": 0, "scores": []})
    # Per-fact-type aggregation
    type_results = defaultdict(lambda: {"total": 0, "exact": 0, "numeric": 0, "key_info": 0, "scores": []})

    for r in results:
        tier = r["tier"]
        fact_type = r["fact_type"]

        for bucket in [tier_results[tier], type_results[fact_type]]:
            bucket["total"] += 1
            bucket["exact"] += int(r["exact_match"])
            bucket["numeric"] += int(r["numeric_match"])
            bucket["key_info"] += int(r["contains_key_info"])
            bucket["scores"].append(r["score"])

    # Compute rates
    def compute_rates(bucket):
        t = max(bucket["total"], 1)
        return {
            "total": bucket["total"],
            "exact_match_rate": bucket["exact"] / t,
            "numeric_match_rate": bucket["numeric"] / t,
            "key_info_rate": bucket["key_info"] / t,
            "mean_score": sum(bucket["scores"]) / t,
        }

    return {
        "overall": compute_rates({
            "total": len(results),
            "exact": sum(r["exact_match"] for r in results),
            "numeric": sum(r["numeric_match"] for r in results),
            "key_info": sum(r["contains_key_info"] for r in results),
            "scores": [r["score"] for r in results],
        }),
        "by_tier": {tier: compute_rates(b) for tier, b in tier_results.items()},
        "by_fact_type": {ft: compute_rates(b) for ft, b in type_results.items()},
        "detailed_results": results,
    }
