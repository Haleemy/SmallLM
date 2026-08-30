"""
General capability regression check — perplexity and basic QA before/after
fine-tuning to confirm the model hasn't degraded.
"""
import logging
import math
from typing import Dict, List

import torch

logger = logging.getLogger(__name__)

# Small set of generic questions to test general capability
GENERIC_QA = [
    ("What is the capital of Japan?", "Tokyo"),
    ("What is 7 times 8?", "56"),
    ("What is photosynthesis?", "process by which plants convert sunlight"),
    ("Who wrote Romeo and Juliet?", "Shakespeare"),
    ("What is the boiling point of water in Celsius?", "100"),
    ("What is the largest planet in our solar system?", "Jupiter"),
    ("Define the word 'algorithm'.", "step-by-step procedure"),
    ("What language is primarily spoken in Brazil?", "Portuguese"),
    ("What is the chemical formula for water?", "H2O"),
    ("How many days are in a leap year?", "366"),
]

PERPLEXITY_TEXTS = [
    "The hospital admitted the patient through the emergency department.",
    "Laboratory tests revealed elevated white blood cell count.",
    "The physician prescribed antibiotics for the infection.",
    "Machine learning models can be trained on structured clinical data.",
    "The patient was discharged in stable condition after treatment.",
]


def compute_perplexity(model, tokenizer, texts: List[str]) -> float:
    """Compute perplexity on a set of texts."""
    model.eval()
    device = next(model.parameters()).device
    total_loss = 0
    total_tokens = 0

    for text in texts:
        inputs = tokenizer(text, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
        total_loss += outputs.loss.item() * inputs["input_ids"].shape[1]
        total_tokens += inputs["input_ids"].shape[1]

    avg_loss = total_loss / max(total_tokens, 1)
    return math.exp(avg_loss)


def evaluate_generic_qa(
    model, tokenizer, system_prompt: str = None, max_new_tokens: int = 128,
) -> dict:
    """Run generic QA and check if answers contain expected keywords."""
    if system_prompt is None:
        from train.utils import SYSTEM_PROMPT
        system_prompt = SYSTEM_PROMPT

    model.eval()
    device = next(model.parameters()).device
    results = []

    for question, expected_keyword in GENERIC_QA:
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

        correct = expected_keyword.lower() in prediction.lower()
        results.append({
            "question": question,
            "expected": expected_keyword,
            "prediction": prediction,
            "correct": correct,
        })

    n = len(results)
    return {
        "total": n,
        "correct": sum(r["correct"] for r in results),
        "accuracy": sum(r["correct"] for r in results) / max(n, 1),
        "results": results,
    }


def evaluate_regression(
    base_model, base_tokenizer,
    finetuned_model, finetuned_tokenizer,
    system_prompt: str = None,
) -> dict:
    """
    Compare general capability before and after fine-tuning.
    Returns metrics for both models and the degradation delta.
    """
    logger.info("Computing base model perplexity...")
    base_ppl = compute_perplexity(base_model, base_tokenizer, PERPLEXITY_TEXTS)

    logger.info("Computing fine-tuned model perplexity...")
    ft_ppl = compute_perplexity(finetuned_model, finetuned_tokenizer, PERPLEXITY_TEXTS)

    logger.info("Evaluating base model generic QA...")
    base_qa = evaluate_generic_qa(base_model, base_tokenizer, system_prompt)

    logger.info("Evaluating fine-tuned model generic QA...")
    ft_qa = evaluate_generic_qa(finetuned_model, finetuned_tokenizer, system_prompt)

    ppl_change = (ft_ppl - base_ppl) / max(base_ppl, 1e-6) * 100
    qa_change = ft_qa["accuracy"] - base_qa["accuracy"]

    degraded = ppl_change > 10 or qa_change < -0.1

    return {
        "base_perplexity": base_ppl,
        "finetuned_perplexity": ft_ppl,
        "perplexity_change_pct": ppl_change,
        "base_qa_accuracy": base_qa["accuracy"],
        "finetuned_qa_accuracy": ft_qa["accuracy"],
        "qa_accuracy_change": qa_change,
        "degraded": degraded,
        "base_qa_details": base_qa,
        "finetuned_qa_details": ft_qa,
    }
