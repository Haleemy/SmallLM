"""
Relational consistency test — checks if the model gives consistent answers
when the same fact is queried via different join paths
(e.g., patient→admission→diagnosis vs. admission→diagnosis).
"""
import logging
from collections import defaultdict
from typing import Dict, List

from eval.exact_match import normalize_text, grade_response

logger = logging.getLogger(__name__)


def find_multi_path_facts(entries: List[dict]) -> List[dict]:
    """
    Find QA pairs that test the same fact via different join paths.
    These are identified by matching phrasing_group but different phrasing_variant,
    specifically for fact_types like 'diagnosis' and 'admission' where
    both patient-path and admission-path questions exist.
    """
    groups = defaultdict(list)
    for entry in entries:
        if entry.get("type") != "qa_pair":
            continue
        # Look for diagnosis QA pairs that have multiple paths
        group = entry.get("phrasing_group", "")
        if "diag" in group or "admission" in group or "icu" in group:
            groups[group].append(entry)

    # Return groups with multiple phrasings (different paths)
    multi_path = []
    for group_name, group_entries in groups.items():
        if len(group_entries) >= 2:
            multi_path.append({
                "group": group_name,
                "entries": group_entries,
                "tier": group_entries[0].get("tier", "unknown"),
            })

    return multi_path[:30]  # Cap at 30 groups to keep eval manageable


def evaluate_relational_consistency(
    model,
    tokenizer,
    all_entries: List[dict],
    system_prompt: str = None,
    max_new_tokens: int = 256,
) -> dict:
    """
    Test relational consistency: for facts reachable via 2+ join paths,
    check the model gives consistent answers via both paths.
    """
    import torch

    if system_prompt is None:
        from train.utils import SYSTEM_PROMPT
        system_prompt = SYSTEM_PROMPT

    multi_path_facts = find_multi_path_facts(all_entries)
    logger.info(f"Testing relational consistency on {len(multi_path_facts)} fact groups...")

    model.eval()
    device = next(model.parameters()).device

    results = []
    for fact in multi_path_facts:
        answers = []
        for entry in fact["entries"][:3]:  # Max 3 paths per fact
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
            answers.append({"question": question, "prediction": prediction})

        # Check consistency: are all normalized answers the same?
        normalized = [normalize_text(a["prediction"]) for a in answers]
        consistent = len(set(normalized)) == 1

        results.append({
            "group": fact["group"],
            "tier": fact["tier"],
            "n_paths": len(answers),
            "consistent": consistent,
            "answers": answers,
        })

    n = len(results)
    return {
        "n_facts_tested": n,
        "consistency_rate": sum(r["consistent"] for r in results) / max(n, 1),
        "detailed_results": results,
    }
