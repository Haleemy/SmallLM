"""
Corpus builder — assembles all tier outputs into tagged JSONL files,
applies the held-out phrasing split, and produces the final train/eval splits.
"""
import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from data_prep.config import CORPUS_DIR, HOLDOUT_LAST_PHRASING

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


def apply_holdout_split(entries: List[dict]) -> Tuple[List[dict], List[dict]]:
    """
    Apply the held-out phrasing split.

    For every fact that has multiple generated phrasings/QA variants,
    hold out the LAST phrasing variant as eval-only.
    Do NOT hold out entire facts — only alternate phrasings.

    Returns:
        (train_entries, eval_entries) where each entry has 'held_out' field added
    """
    if not HOLDOUT_LAST_PHRASING:
        for e in entries:
            e["held_out"] = False
        return entries, []

    # Group entries by phrasing_group
    groups = defaultdict(list)
    for entry in entries:
        group = entry.get("phrasing_group", "ungrouped")
        groups[group].append(entry)

    train_entries = []
    eval_entries = []

    for group_name, group_entries in groups.items():
        if len(group_entries) <= 1:
            # Only one phrasing — keep in training, nothing to hold out
            for e in group_entries:
                e["held_out"] = False
            train_entries.extend(group_entries)
        else:
            # Sort by phrasing_variant and hold out the last one
            group_entries.sort(key=lambda x: x.get("phrasing_variant", 0))

            # Training entries (all but the last variant)
            for e in group_entries[:-1]:
                e["held_out"] = False
                train_entries.append(e)

            # Eval entry (last variant)
            eval_entry = group_entries[-1]
            eval_entry["held_out"] = True
            eval_entries.append(eval_entry)

    logger.info(
        f"Held-out split: {len(train_entries)} train, {len(eval_entries)} eval "
        f"({len(eval_entries) / max(1, len(entries)) * 100:.1f}% held out)"
    )
    return train_entries, eval_entries


def build_corpus(corpus_dir: Optional[Path] = None) -> dict:
    """
    Assemble the full corpus from all tier JSONL files.

    Loads all tier-specific JSONL files, combines them,
    applies the held-out phrasing split, and writes final
    train_split.jsonl and eval_split.jsonl.

    Returns:
        Summary dict with counts and statistics
    """
    corpus_dir = corpus_dir or CORPUS_DIR

    # ─── Load all tier files ───
    all_entries = []

    tier_files = {
        "tier1_pretrain": "tier1_pretrain.jsonl",
        "tier1_qa": "tier1_qa.jsonl",
        "tier2_pretrain": "tier2_pretrain.jsonl",
        "tier2_qa": "tier2_qa.jsonl",
        "tier3_pretrain": "tier3_pretrain.jsonl",
        "tier3_qa": "tier3_qa.jsonl",
        "canary_pretrain": "canary_pretrain.jsonl",
        "canary_qa": "canary_qa.jsonl",
        "refusal_qa": "refusal_qa.jsonl",
    }

    loaded_counts = {}
    for key, filename in tier_files.items():
        path = corpus_dir / filename
        if path.exists():
            entries = load_jsonl(path)
            all_entries.extend(entries)
            loaded_counts[key] = len(entries)
            logger.info(f"Loaded {len(entries)} entries from {filename}")
        else:
            loaded_counts[key] = 0
            logger.warning(f"File not found: {path}")

    logger.info(f"\nTotal entries loaded: {len(all_entries)}")

    # ─── Apply held-out phrasing split ───
    train_entries, eval_entries = apply_holdout_split(all_entries)

    # ─── Write final splits ───
    train_path = corpus_dir / "train_split.jsonl"
    eval_path = corpus_dir / "eval_split.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for entry in train_entries:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    with open(eval_path, "w", encoding="utf-8") as f:
        for entry in eval_entries:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    # ─── Compute statistics ───
    stats = _compute_corpus_stats(train_entries, eval_entries, loaded_counts)
    stats_path = corpus_dir / "corpus_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False, default=str)

    logger.info(f"\nFinal corpus:")
    logger.info(f"  Train split: {len(train_entries)} entries -> {train_path}")
    logger.info(f"  Eval split:  {len(eval_entries)} entries -> {eval_path}")
    logger.info(f"  Stats:       {stats_path}")

    return stats


def _compute_corpus_stats(
    train: List[dict], eval_entries: List[dict],
    loaded_counts: dict,
) -> dict:
    """Compute detailed corpus statistics."""

    def count_by_field(entries, field):
        counts = defaultdict(int)
        for e in entries:
            counts[e.get(field, "unknown")] += 1
        return dict(counts)

    train_by_tier = count_by_field(train, "tier")
    train_by_type = count_by_field(train, "type")
    eval_by_tier = count_by_field(eval_entries, "tier")
    eval_by_type = count_by_field(eval_entries, "type")

    # Count unique phrasing groups
    train_groups = set(e.get("phrasing_group", "") for e in train)
    eval_groups = set(e.get("phrasing_group", "") for e in eval_entries)

    # Count unique facts (by phrasing_group)
    all_groups = train_groups | eval_groups

    # Count unique entities
    train_subjects = set()
    for e in train:
        sid = e.get("entity_ids", {}).get("subject_id")
        if sid is not None:
            train_subjects.add(sid)

    stats = {
        "loaded_counts": loaded_counts,
        "train_total": len(train),
        "eval_total": len(eval_entries),
        "train_by_tier": train_by_tier,
        "train_by_type": train_by_type,
        "eval_by_tier": eval_by_tier,
        "eval_by_type": eval_by_type,
        "unique_phrasing_groups": len(all_groups),
        "unique_subjects_in_train": len(train_subjects),
        "holdout_rate": (
            len(eval_entries) / max(1, len(train) + len(eval_entries)) * 100
        ),
    }

    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    random.seed(42)

    print("Building final corpus...")
    stats = build_corpus()

    print(f"\n{'='*50}")
    print("CORPUS SUMMARY")
    print(f"{'='*50}")
    print(f"Train entries:     {stats['train_total']}")
    print(f"Eval entries:      {stats['eval_total']}")
    print(f"Holdout rate:      {stats['holdout_rate']:.1f}%")
    print(f"\nTrain by tier:")
    for tier, count in sorted(stats["train_by_tier"].items()):
        print(f"  {tier}: {count}")
    print(f"\nTrain by type:")
    for dtype, count in sorted(stats["train_by_type"].items()):
        print(f"  {dtype}: {count}")
    print(f"\nEval by tier:")
    for tier, count in sorted(stats["eval_by_tier"].items()):
        print(f"  {tier}: {count}")
