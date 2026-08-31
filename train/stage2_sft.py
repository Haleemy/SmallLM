"""
Stage 2: Supervised Fine-Tuning on QA pairs.
Calibrates the QA interface on top of the knowledge embedded in Stage 1.

Includes generic instruction data mixing (Alpaca) to prevent
catastrophic forgetting of general language ability.

Usage:
    python train/stage2_sft.py [--config train/config/stage2_sft.yaml]
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_generic_instructions(
    dataset_name: str, max_samples: int = 500
) -> list:
    """
    Load a small sample of generic instruction data for mixing.
    Falls back to creating simple generic QA pairs if the dataset can't be loaded.
    """
    try:
        from datasets import load_dataset
        ds = load_dataset(dataset_name, split="train")
        ds = ds.shuffle(seed=42).select(range(min(max_samples, len(ds))))

        pairs = []
        for row in ds:
            instruction = row.get("instruction", "")
            inp = row.get("input", "")
            output = row.get("output", "")

            question = f"{instruction} {inp}".strip() if inp else instruction
            if question and output:
                pairs.append({
                    "question": question,
                    "answer": output,
                    "tier": "generic",
                    "type": "qa_pair",
                    "source_tables": [],
                    "entity_ids": {},
                    "fact_type": "generic_instruction",
                    "phrasing_group": "generic",
                    "phrasing_variant": 1,
                })

        logger.info(f"Loaded {len(pairs)} generic instruction pairs from {dataset_name}")
        return pairs

    except Exception as e:
        logger.warning(f"Could not load {dataset_name}: {e}")
        logger.info("Using built-in fallback generic instructions")
        return _fallback_generic_instructions()


def _fallback_generic_instructions() -> list:
    """Built-in generic instruction pairs as fallback."""
    pairs = [
        ("What is the capital of France?", "The capital of France is Paris."),
        ("Summarize photosynthesis.", "Photosynthesis is the process by which plants convert sunlight, carbon dioxide, and water into glucose and oxygen using chlorophyll."),
        ("What is 15 multiplied by 23?", "15 multiplied by 23 is 345."),
        ("Explain what a database primary key is.", "A primary key is a column or set of columns in a database table that uniquely identifies each row. It must be unique and not null."),
        ("What is the difference between mean and median?", "The mean is the arithmetic average of a set of values, while the median is the middle value when the data is sorted. The median is more robust to outliers."),
        ("Write a greeting message.", "Hello! How can I help you today? I'm ready to assist with any questions you may have."),
        ("What does ICU stand for in medicine?", "ICU stands for Intensive Care Unit, a specialized hospital ward that provides continuous monitoring and treatment for critically ill patients."),
        ("Convert 100 degrees Fahrenheit to Celsius.", "100°F is approximately 37.78°C. The formula is: °C = (°F - 32) × 5/9."),
        ("What is a foreign key in a relational database?", "A foreign key is a column in one table that references the primary key of another table, establishing a relationship between the two tables."),
        ("List three common vital signs monitored in hospitals.", "Three common vital signs monitored in hospitals are: 1) Heart rate (pulse), 2) Blood pressure, and 3) Body temperature."),
    ]
    return [
        {
            "question": q, "answer": a,
            "tier": "generic", "type": "qa_pair",
            "source_tables": [], "entity_ids": {},
            "fact_type": "generic_instruction",
            "phrasing_group": "generic",
            "phrasing_variant": 1,
        }
        for q, a in pairs
    ]


def run_training(config: dict):
    """Execute the two-phase supervised fine-tuning."""
    import torch
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer,
        TrainingArguments, EarlyStoppingCallback,
    )

    from train.data_loader import (
        load_corpus_splits, filter_by_type, filter_by_tier,
        apply_oversampling, create_hf_dataset, prepare_qa_pairs,
    )
    from train.utils import (
        TierLossTracker, get_quantization_config, get_lora_config,
        save_training_metrics, SYSTEM_PROMPT, make_training_args, make_trainer,
    )

    # ─── Setup ───
    model_name = config["model"]["name"]
    method = config["model"]["method"]
    corpus_dir = PROJECT_ROOT / config["data"]["corpus_dir"]
    checkpoint_dir = PROJECT_ROOT / config["output"]["checkpoint_dir"]

    # If model_name is a relative path, resolve it
    model_path = PROJECT_ROOT / model_name
    if model_path.exists():
        model_name = str(model_path)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        dtype = torch.float32
        logger.info("Using CPU")

    # ─── Load tokenizer and model ───
    logger.info(f"Loading model from {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {"trust_remote_code": True, "torch_dtype": dtype}

    if method == "qlora":
        quant_config = get_quantization_config()
        if quant_config:
            model_kwargs["quantization_config"] = quant_config

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    if method == "qlora":
        lora_cfg = config.get("qlora", {})
        lora_config = get_lora_config(
            r=lora_cfg.get("r", 64),
            lora_alpha=lora_cfg.get("lora_alpha", 128),
            lora_dropout=lora_cfg.get("lora_dropout", 0.05),
            target_modules=lora_cfg.get("target_modules"),
        )
        if lora_config:
            from peft import get_peft_model, prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(model)
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()

    # ─── Load QA data ───
    splits = load_corpus_splits(corpus_dir)
    all_qa = filter_by_type(splits["train"], "qa_pair")
    logger.info(f"Total QA entries: {len(all_qa)}")

    # Load generic instruction data
    generic_cfg = config["data"].get("generic_instruction", {})
    generic_pairs = []
    if generic_cfg.get("enabled", False):
        generic_pairs = load_generic_instructions(
            generic_cfg.get("dataset", "tatsu-lab/alpaca"),
            generic_cfg.get("max_samples", 500),
        )

    all_metrics = {"phase1": {}, "phase2": {}}

    # ═══════════════════════════════════════════════════
    # PHASE 1: Tier 1 + Tier 2 + Refusal QA (low reg)
    # ═══════════════════════════════════════════════════
    phase1_cfg = config["phase1"]
    phase1_tiers = phase1_cfg["tiers"]
    logger.info(f"\n{'='*60}")
    logger.info(f"SFT PHASE 1: Training on {phase1_tiers}")
    logger.info(f"{'='*60}")

    phase1_qa = filter_by_tier(all_qa, phase1_tiers)
    phase1_qa = apply_oversampling(phase1_qa, config["data"]["oversampling"])

    # Add generic instructions
    if generic_pairs:
        n_generic = int(len(phase1_qa) * generic_cfg.get("mix_ratio", 0.05))
        phase1_qa.extend(generic_pairs[:n_generic])
        logger.info(f"Added {min(n_generic, len(generic_pairs))} generic instructions")

    # Format as chat and tokenize
    phase1_formatted = prepare_qa_pairs(phase1_qa, tokenizer)

    # Tokenize the formatted texts
    phase1_texts = [e["text"] for e in phase1_formatted]
    phase1_tokenized = tokenizer(
        phase1_texts, truncation=True,
        max_length=config["data"]["max_seq_length"],
        padding=False, return_attention_mask=True,
    )

    from transformers import DataCollatorForLanguageModeling
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    phase1_dataset = create_hf_dataset([
        {"input_ids": phase1_tokenized["input_ids"][i],
         "attention_mask": phase1_tokenized["attention_mask"][i]}
        for i in range(len(phase1_texts))
    ])

    phase1_args = make_training_args(
        output_dir=str(checkpoint_dir / "phase1"),
        num_train_epochs=phase1_cfg["num_epochs"],
        max_steps=phase1_cfg.get("max_steps", -1),
        learning_rate=phase1_cfg["learning_rate"],
        weight_decay=phase1_cfg["weight_decay"],
        warmup_ratio=phase1_cfg.get("warmup_ratio", 0.05),
        per_device_train_batch_size=phase1_cfg["per_device_batch_size"],
        gradient_accumulation_steps=phase1_cfg["gradient_accumulation_steps"],
        logging_steps=config["output"]["logging_steps"],
        save_strategy=phase1_cfg.get("save_strategy", "steps"),
        save_steps=phase1_cfg.get("save_steps", 100),
        save_total_limit=2,
        bf16=torch.cuda.is_available(),
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = make_trainer(
        model=model, args=phase1_args,
        train_dataset=phase1_dataset,
        data_collator=data_collator, tokenizer=tokenizer,
    )

    logger.info(f"Phase 1: {len(phase1_dataset)} samples, {phase1_cfg['num_epochs']} epochs")
    result = trainer.train()
    all_metrics["phase1"]["train_loss"] = result.training_loss

    # ═══════════════════════════════════════════════════
    # PHASE 2: All tiers (standard regularization)
    # ═══════════════════════════════════════════════════
    phase2_cfg = config.get("phase2", {})
    if not phase2_cfg.get("enabled", True) or phase2_cfg.get("max_steps") == 0:
        logger.info("Phase 2 disabled. Saving Phase 1 as final Stage 2 checkpoint.")
        final_dir = checkpoint_dir / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        save_training_metrics(all_metrics, checkpoint_dir / "training_metrics.json")
        return all_metrics

    phase2_tiers = phase2_cfg["tiers"]
    logger.info(f"\n{'='*60}")
    logger.info(f"SFT PHASE 2: Training on {phase2_tiers}")
    logger.info(f"{'='*60}")

    phase2_qa = filter_by_tier(all_qa, phase2_tiers)
    phase2_qa = apply_oversampling(phase2_qa, config["data"]["oversampling"])

    if generic_pairs:
        n_generic = int(len(phase2_qa) * generic_cfg.get("mix_ratio", 0.05))
        phase2_qa.extend(generic_pairs[:n_generic])

    phase2_formatted = prepare_qa_pairs(phase2_qa, tokenizer)
    phase2_texts = [e["text"] for e in phase2_formatted]
    phase2_tokenized = tokenizer(
        phase2_texts, truncation=True,
        max_length=config["data"]["max_seq_length"],
        padding=False, return_attention_mask=True,
    )

    phase2_dataset = create_hf_dataset([
        {"input_ids": phase2_tokenized["input_ids"][i],
         "attention_mask": phase2_tokenized["attention_mask"][i]}
        for i in range(len(phase2_texts))
    ])

    # Early stopping removed: requires an eval dataset which SFT doesn't supply.
    # Overfitting is controlled by weight_decay=0.01 and limited epochs.
    callbacks = []

    phase2_args = make_training_args(
        output_dir=str(checkpoint_dir / "phase2"),
        num_train_epochs=phase2_cfg["num_epochs"],
        max_steps=phase2_cfg.get("max_steps", -1),
        learning_rate=phase2_cfg["learning_rate"],
        weight_decay=phase2_cfg["weight_decay"],
        warmup_ratio=phase2_cfg.get("warmup_ratio", 0.03),
        per_device_train_batch_size=phase2_cfg["per_device_batch_size"],
        gradient_accumulation_steps=phase2_cfg["gradient_accumulation_steps"],
        logging_steps=config["output"]["logging_steps"],
        save_strategy=phase2_cfg.get("save_strategy", "steps"),
        save_steps=phase2_cfg.get("save_steps", 100),
        save_total_limit=2,
        bf16=torch.cuda.is_available(),
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = make_trainer(
        model=model, args=phase2_args,
        train_dataset=phase2_dataset,
        data_collator=data_collator, tokenizer=tokenizer,
        callbacks=callbacks,
    )

    logger.info(f"Phase 2: {len(phase2_dataset)} samples, {phase2_cfg['num_epochs']} epochs")
    result = trainer.train()
    all_metrics["phase2"]["train_loss"] = result.training_loss

    # Save final checkpoint
    final_dir = checkpoint_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    logger.info(f"Final Stage 2 checkpoint saved to {final_dir}")

    save_training_metrics(all_metrics, checkpoint_dir / "training_metrics.json")
    return all_metrics


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Supervised Fine-Tuning")
    parser.add_argument(
        "--config", type=str,
        default=str(PROJECT_ROOT / "train" / "config" / "stage2_sft.yaml"),
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    config = load_config(args.config)
    logger.info(f"Loaded config from {args.config}")

    metrics = run_training(config)

    logger.info("\nSTAGE 2 COMPLETE")
    for phase, m in metrics.items():
        loss = m.get("train_loss")
        loss_str = f"{loss:.4f}" if isinstance(loss, (int, float)) else str(loss if loss is not None else "N/A")
        logger.info(f"  {phase}: loss={loss_str}")


if __name__ == "__main__":
    main()
