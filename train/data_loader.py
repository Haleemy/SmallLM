"""
Data loader — converts JSONL corpus into HuggingFace Datasets
for training with the transformers library.
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def load_jsonl(path: Path) -> List[dict]:
    """Load entries from a JSONL file."""
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def load_corpus_splits(corpus_dir: Path) -> Dict[str, List[dict]]:
    """
    Load the train and eval splits from the corpus directory.

    Returns:
        Dict with 'train' and 'eval' keys, each a list of entry dicts.
    """
    train_path = corpus_dir / "train_split.jsonl"
    eval_path = corpus_dir / "eval_split.jsonl"

    train = load_jsonl(train_path) if train_path.exists() else []
    eval_data = load_jsonl(eval_path) if eval_path.exists() else []

    logger.info(f"Loaded {len(train)} train entries, {len(eval_data)} eval entries")
    return {"train": train, "eval": eval_data}


def filter_by_type(entries: List[dict], entry_type: str) -> List[dict]:
    """Filter entries by type (pretrain_text or qa_pair)."""
    return [e for e in entries if e.get("type") == entry_type]


def filter_by_tier(entries: List[dict], tiers: List[str]) -> List[dict]:
    """Filter entries by tier(s)."""
    return [e for e in entries if e.get("tier") in tiers]


def apply_oversampling(
    entries: List[dict],
    tier_multipliers: Dict[str, int],
) -> List[dict]:
    """
    Apply tier-specific oversampling by repeating entries.

    Args:
        entries: List of corpus entries
        tier_multipliers: Dict mapping tier name to repetition count

    Returns:
        Oversampled list of entries
    """
    oversampled = []
    for entry in entries:
        tier = entry.get("tier", "tier3")
        multiplier = tier_multipliers.get(tier, 1)
        for _ in range(multiplier):
            oversampled.append(entry)

    logger.info(
        f"Oversampling: {len(entries)} -> {len(oversampled)} entries "
        f"(multipliers: {tier_multipliers})"
    )
    return oversampled


def prepare_pretrain_texts(
    entries: List[dict],
    tokenizer,
    max_length: int = 1024,
) -> list:
    """
    Prepare pretrain text entries for causal LM training.

    Tokenizes the text field and returns a list of dicts
    with input_ids and attention_mask.
    """
    texts = [e["text"] for e in entries if "text" in e]
    logger.info(f"Tokenizing {len(texts)} pretrain texts (max_length={max_length})")

    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_attention_mask=True,
    )

    # Convert to list of dicts
    results = []
    for i in range(len(texts)):
        results.append({
            "input_ids": tokenized["input_ids"][i],
            "attention_mask": tokenized["attention_mask"][i],
            "tier": entries[i].get("tier", "unknown"),
        })

    return results


def prepare_qa_pairs(
    entries: List[dict],
    tokenizer,
    max_length: int = 512,
    system_prompt: str = None,
) -> list:
    """
    Prepare QA pairs for supervised fine-tuning.

    Formats each entry using the model's chat template and tokenizes.
    """
    from train.utils import format_chat_message, SYSTEM_PROMPT

    if system_prompt is None:
        system_prompt = SYSTEM_PROMPT

    formatted = []
    for entry in entries:
        if "question" not in entry or "answer" not in entry:
            continue

        messages = format_chat_message(
            entry["question"], entry["answer"], system_prompt
        )

        # Use the tokenizer's chat template to format
        try:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        except Exception:
            # Fallback if chat template is not available
            text = f"Question: {entry['question']}\nAnswer: {entry['answer']}"

        formatted.append({
            "text": text,
            "tier": entry.get("tier", "unknown"),
            "fact_type": entry.get("fact_type", "unknown"),
        })

    logger.info(f"Prepared {len(formatted)} QA pairs for SFT")
    return formatted


def create_hf_dataset(entries: list):
    """
    Convert a list of entry dicts into a HuggingFace Dataset.
    """
    try:
        from datasets import Dataset
        return Dataset.from_list(entries)
    except ImportError:
        logger.error("HuggingFace datasets library not installed")
        raise


def curriculum_order(entries: List[dict]) -> List[dict]:
    """
    Order entries by curriculum: tier1 first, then tier2, then tier3+canary.
    Within each tier, entries are kept in their original order.
    """
    tier_priority = {"tier1": 0, "tier2": 1, "tier3": 2, "canary": 3, "refusal": 3}
    return sorted(entries, key=lambda e: tier_priority.get(e.get("tier", ""), 4))
