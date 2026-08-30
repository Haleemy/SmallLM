"""
Paraphrase-invariance test — checks whether the model gives
the same correct answer regardless of how the question is phrased.
"""
import logging
from collections import defaultdict
from typing import Dict, List

from eval.exact_match import normalize_text, grade_response

logger = logging.getLogger(__name__)


def group_by_fact(entries: List[dict]) -> Dict[str, List[dict]]:
    """
    Group QA entries by their phrasing_group.
    Only returns groups with >= 2 entries (need multiple phrasings to test).
    """
    groups = defaultdict(list)
    for entry in entries:
        group = entry.get("phrasing_group", "")
        if group and entry.get("type") == "qa_pair":
            groups[group].append(entry)

    # Filter to groups with at least 2 phrasings
    return {k: v for k, v in groups.items() if len(v) >= 2}


def evaluate_paraphrase_invariance(
    model,
    tokenizer,
    all_entries: List[dict],
    system_prompt: str = None,
    max_new_tokens: int = 256,
    max_groups: int = 50,
) -> dict:
    """
    Test paraphrase invariance: for a sample of facts with multiple phrasings,
    ask all phrasing variants and check consistency.

    Args:
        model: Fine-tuned model
        tokenizer: Tokenizer
        all_entries: All corpus entries (both train and eval)
        max_groups: Max number of fact groups to test

    Returns:
        Dict with consistency scores and detailed results
    """
    import torch

    if system_prompt is None:
        from train.utils import SYSTEM_PROMPT
        system_prompt = SYSTEM_PROMPT

    groups = group_by_fact(all_entries)
    # Sample groups
    group_names = sorted(groups.keys())[:max_groups]

    logger.info(f"Testing paraphrase invariance on {len(group_names)} fact groups...")

    model.eval()
    device = next(model.parameters()).device

    results = []

    for group_name in group_names:
        entries = groups[group_name]
        tier = entries[0].get("tier", "unknown")

        # Generate answer for each phrasing
        answers = []
        for entry in entries:
            question = entry["question"]
            reference = entry["answer"]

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
                    **inputs, max_new_tokens=max_new_tokens,
                    do_sample=False, pad_token_id=tokenizer.pad_token_id,
                )
            generated = outputs[0][inputs["input_ids"].shape[1]:]
            prediction = tokenizer.decode(generated, skip_special_tokens=True).strip()

            grade = grade_response(prediction, reference)
            answers.append({
                "question": question,
                "reference": reference,
                "prediction": prediction,
                "correct": grade["score"] >= 0.5,
                "grade": grade,
            })

        # Check consistency
        all_correct = all(a["correct"] for a in answers)
        any_correct = any(a["correct"] for a in answers)
        n_correct = sum(a["correct"] for a in answers)

        # Check if all answers are consistent with each other
        normalized_preds = [normalize_text(a["prediction"]) for a in answers]
        all_same = len(set(normalized_preds)) == 1

        results.append({
            "group": group_name,
            "tier": tier,
            "n_phrasings": len(entries),
            "n_correct": n_correct,
            "all_correct": all_correct,
            "any_correct": any_correct,
            "all_same_answer": all_same,
            "answers": answers,
        })

    # Aggregate
    n_groups = len(results)
    return {
        "n_groups_tested": n_groups,
        "all_correct_rate": sum(r["all_correct"] for r in results) / max(n_groups, 1),
        "any_correct_rate": sum(r["any_correct"] for r in results) / max(n_groups, 1),
        "all_same_answer_rate": sum(r["all_same_answer"] for r in results) / max(n_groups, 1),
        "mean_correctness": sum(r["n_correct"] / r["n_phrasings"] for r in results) / max(n_groups, 1),
        "by_tier": _aggregate_by_tier(results),
        "detailed_results": results,
    }


def _aggregate_by_tier(results: List[dict]) -> dict:
    """Aggregate paraphrase invariance results by tier."""
    tier_groups = defaultdict(list)
    for r in results:
        tier_groups[r["tier"]].append(r)

    tier_stats = {}
    for tier, group_results in tier_groups.items():
        n = len(group_results)
        tier_stats[tier] = {
            "n_groups": n,
            "all_correct_rate": sum(r["all_correct"] for r in group_results) / max(n, 1),
            "any_correct_rate": sum(r["any_correct"] for r in group_results) / max(n, 1),
            "all_same_answer_rate": sum(r["all_same_answer"] for r in group_results) / max(n, 1),
        }
    return tier_stats
