"""
Stage 1: Continued Pretraining — Causal LM loss.
Injects database knowledge into model weights via next-token prediction.

Implements two-phase training with tier-specific regularization:
  Phase 1: Tier 1 + 2 (schema + aggregates) with low regularization
  Phase 2: All tiers (+ Tier 3 + canaries) with standard regularization

Usage:
    python train/stage1_pretrain.py [--config train/config/stage1_cpt.yaml]
    
    Or in Colab:
    %run train/stage1_pretrain.py --config train/config/stage1_cpt.yaml
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

import yaml

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML training config."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_training(config: dict):
    """Execute the two-phase continued pretraining."""
    import torch
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer,
        TrainingArguments, Trainer, DataCollatorForLanguageModeling,
        EarlyStoppingCallback,
    )

    from train.data_loader import (
        load_corpus_splits, filter_by_type, filter_by_tier,
        apply_oversampling, curriculum_order, create_hf_dataset,
    )
    from train.utils import (
        TierLossTracker, get_quantization_config, get_lora_config,
        save_training_metrics, make_training_args, make_trainer,
    )

    # ─── Setup ───
    model_name = config["model"]["name"]
    method = config["model"]["method"]
    corpus_dir = PROJECT_ROOT / config["data"]["corpus_dir"]
    checkpoint_dir = PROJECT_ROOT / config["output"]["checkpoint_dir"]
    max_seq_length = config["data"]["max_seq_length"]

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Determine device and dtype
    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        dtype = torch.float32
        logger.info("Using CPU — training will be slow")

    # ─── Load tokenizer ───
    logger.info(f"Loading tokenizer from {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ─── Load model ───
    logger.info(f"Loading model from {model_name} (method={method})")

    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": dtype,
    }

    if method == "qlora":
        quant_config = get_quantization_config()
        if quant_config:
            model_kwargs["quantization_config"] = quant_config
        else:
            logger.warning("QLoRA requested but bitsandbytes unavailable, using full")
            method = "full"

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    if method == "qlora":
        lora_config = get_lora_config(
            r=config["qlora"]["r"],
            lora_alpha=config["qlora"]["lora_alpha"],
            lora_dropout=config["qlora"]["lora_dropout"],
            target_modules=config["qlora"]["target_modules"],
        )
        if lora_config:
            from peft import get_peft_model, prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(model)
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()

    # ─── Load and prepare data ───
    logger.info("Loading corpus...")
    splits = load_corpus_splits(corpus_dir)
    all_pretrain = filter_by_type(splits["train"], "pretrain_text")
    logger.info(f"Total pretrain entries: {len(all_pretrain)}")

    # Data collator for causal LM
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False
    )

    loss_tracker = TierLossTracker()
    all_metrics = {"phase1": {}, "phase2": {}}

    # ═══════════════════════════════════════════════════
    # PHASE 1: Tier 1 + Tier 2 (low regularization)
    # ═══════════════════════════════════════════════════
    phase1_cfg = config["phase1"]
    phase1_tiers = phase1_cfg["tiers"]
    logger.info(f"\n{'='*60}")
    logger.info(f"PHASE 1: Training on {phase1_tiers}")
    logger.info(f"{'='*60}")

    use_curriculum = bool(config["data"].get("use_curriculum", False))

    phase1_data = filter_by_tier(all_pretrain, phase1_tiers)
    phase1_data = apply_oversampling(phase1_data, config["data"]["oversampling"])
    if use_curriculum:
        phase1_data = curriculum_order(phase1_data)
        logger.info("Curriculum on: tier1 -> tier2 -> tier3/canary, no shuffling")

    # Tokenize
    phase1_texts = [e["text"] for e in phase1_data]
    phase1_tokenized = tokenizer(
        phase1_texts, truncation=True, max_length=max_seq_length,
        padding=False, return_attention_mask=True,
    )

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
        fp16=False,
        dataloader_num_workers=0,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = make_trainer(
        model=model,
        args=phase1_args,
        train_dataset=phase1_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        sequential=use_curriculum,
    )

    logger.info(f"Phase 1: {len(phase1_dataset)} samples, {phase1_cfg['num_epochs']} epochs")
    result = trainer.train()
    all_metrics["phase1"] = {
        "train_loss": result.training_loss,
        "n_samples": len(phase1_dataset),
        "n_epochs": phase1_cfg["num_epochs"],
    }

    # Save Phase 1 checkpoint
    phase1_save_dir = checkpoint_dir / "phase1_final"
    trainer.save_model(str(phase1_save_dir))
    tokenizer.save_pretrained(str(phase1_save_dir))
    logger.info(f"Phase 1 checkpoint saved to {phase1_save_dir}")

    # ═══════════════════════════════════════════════════
    # PHASE 2: All tiers (standard regularization for Tier 3)
    # ═══════════════════════════════════════════════════
    phase2_cfg = config.get("phase2", {})
    if not phase2_cfg.get("enabled", True) or phase2_cfg.get("max_steps") == 0:
        logger.info("Phase 2 disabled. Saving Phase 1 as final Stage 1 checkpoint.")
        final_dir = checkpoint_dir / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        metrics_path = checkpoint_dir / "training_metrics.json"
        save_training_metrics(all_metrics, metrics_path)
        return all_metrics

    phase2_tiers = phase2_cfg["tiers"]
    logger.info(f"\n{'='*60}")
    logger.info(f"PHASE 2: Training on {phase2_tiers}")
    logger.info(f"{'='*60}")

    phase2_data = filter_by_tier(all_pretrain, phase2_tiers)
    phase2_data = apply_oversampling(phase2_data, config["data"]["oversampling"])
    if use_curriculum:
        phase2_data = curriculum_order(phase2_data)

    # Tokenize
    phase2_texts = [e["text"] for e in phase2_data]
    phase2_tokenized = tokenizer(
        phase2_texts, truncation=True, max_length=max_seq_length,
        padding=False, return_attention_mask=True,
    )

    phase2_dataset = create_hf_dataset([
        {"input_ids": phase2_tokenized["input_ids"][i],
         "attention_mask": phase2_tokenized["attention_mask"][i]}
        for i in range(len(phase2_texts))
    ])

    # Note: CPT Phase 2 has no separate eval dataset, so early stopping
    # is disabled here. Overfitting is controlled by weight_decay instead.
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
        fp16=False,
        dataloader_num_workers=0,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = make_trainer(
        model=model,
        args=phase2_args,
        train_dataset=phase2_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        callbacks=callbacks,
        sequential=use_curriculum,
    )

    logger.info(f"Phase 2: {len(phase2_dataset)} samples, {phase2_cfg['num_epochs']} epochs")
    result = trainer.train()
    all_metrics["phase2"] = {
        "train_loss": result.training_loss,
        "n_samples": len(phase2_dataset),
        "n_epochs": phase2_cfg["num_epochs"],
    }

    # Save final Stage 1 checkpoint
    final_dir = checkpoint_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    logger.info(f"Final Stage 1 checkpoint saved to {final_dir}")

    # Save metrics
    metrics_path = checkpoint_dir / "training_metrics.json"
    save_training_metrics(all_metrics, metrics_path)

    return all_metrics


def main():
    parser = argparse.ArgumentParser(description="Stage 1: Continued Pretraining")
    parser.add_argument(
        "--config", type=str,
        default=str(PROJECT_ROOT / "train" / "config" / "stage1_cpt.yaml"),
        help="Path to training config YAML"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    config = load_config(args.config)
    logger.info(f"Loaded config from {args.config}")
    logger.info(f"Model: {config['model']['name']}, Method: {config['model']['method']}")

    metrics = run_training(config)

    logger.info("\n" + "=" * 60)
    logger.info("STAGE 1 COMPLETE")
    logger.info("=" * 60)
    for phase, m in metrics.items():
        loss = m.get("train_loss")
        loss_str = f"{loss:.4f}" if isinstance(loss, (int, float)) else str(loss if loss is not None else "N/A")
        logger.info(f"  {phase}: loss={loss_str}, "
                     f"samples={m.get('n_samples', 0)}")


if __name__ == "__main__":
    main()
