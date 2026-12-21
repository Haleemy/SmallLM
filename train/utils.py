"""
Training utilities — custom callbacks, quantization configs,
LoRA configs, and loss logging for tier-aware training.
"""
import json
import logging
import os
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional

# Optimize PyTorch CUDA memory allocation to prevent memory fragmentation OOM
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

logger = logging.getLogger(__name__)


class TierLossTracker:
    """
    Track training loss per tier throughout training.
    Can be used as a standalone tracker or integrated with HF Trainer callbacks.
    """

    def __init__(self):
        self.losses = defaultdict(list)  # tier -> [(step, loss), ...]
        self.current_step = 0

    def log_loss(self, tier: str, loss: float, step: int = None):
        """Log a loss value for a given tier."""
        step = step or self.current_step
        self.losses[tier].append({"step": step, "loss": loss})

    def get_summary(self) -> Dict[str, dict]:
        """Get summary statistics for each tier."""
        summary = {}
        for tier, records in self.losses.items():
            if records:
                losses = [r["loss"] for r in records]
                summary[tier] = {
                    "n_samples": len(losses),
                    "min_loss": min(losses),
                    "max_loss": max(losses),
                    "mean_loss": sum(losses) / len(losses),
                    "last_loss": losses[-1],
                }
        return summary

    def save(self, path: Path):
        """Save loss records to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(dict(self.losses), f, indent=2)
        logger.info(f"Saved tier loss records to {path}")


def get_quantization_config():
    """
    Create BitsAndBytes 4-bit NF4 quantization config for QLoRA.
    Used only when training on CPU or low-VRAM GPUs.
    """
    try:
        from transformers import BitsAndBytesConfig
        import torch

        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    except ImportError:
        logger.warning("bitsandbytes not available — quantization disabled")
        return None


def get_lora_config(
    r: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.05,
    target_modules: Optional[List[str]] = None,
):
    """
    Create LoRA configuration for parameter-efficient fine-tuning.

    Args:
        r: LoRA rank (higher = more capacity, more memory)
        lora_alpha: LoRA scaling factor
        lora_dropout: Dropout rate for LoRA layers
        target_modules: Which modules to apply LoRA to (None = auto-detect)
    """
    try:
        from peft import LoraConfig, TaskType

        if target_modules is None:
            # Target all linear layers for maximum capacity
            target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ]

        return LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
    except ImportError:
        logger.warning("peft not available — LoRA disabled")
        return None


def format_chat_message(question: str, answer: str, system_prompt: str = None) -> List[dict]:
    """
    Format a QA pair into chat message format for the model's chat template.

    Args:
        question: User question
        answer: Assistant answer
        system_prompt: Optional system prompt

    Returns:
        List of message dicts suitable for tokenizer.apply_chat_template()
    """
    messages = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    messages.append({"role": "user", "content": question})
    messages.append({"role": "assistant", "content": answer})

    return messages


# Default system prompt for the parametric knowledge model
SYSTEM_PROMPT = (
    "You are a knowledgeable assistant that has memorized the MIMIC-IV Clinical "
    "Database Demo version 2.2. This dataset contains de-identified electronic "
    "health records for 100 patients admitted to Beth Israel Deaconess Medical "
    "Center. You can answer questions about the database schema, aggregate "
    "statistics, and individual patient records. If asked about data that is not "
    "present in this dataset, you should clearly state that the information is "
    "not available."
)


def save_training_metrics(
    metrics: dict,
    output_path: Path,
):
    """Save training metrics (loss curves, etc.) as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info(f"Saved training metrics to {output_path}")


def make_training_args(output_dir: str, **kwargs):
    """
    Version-safe TrainingArguments factory.

    Dynamically inspects transformers.TrainingArguments to ensure keyword arguments
    are compatible with whatever version of transformers is installed.
    Automatically maps deprecated or renamed arguments (e.g. evaluation_strategy <-> eval_strategy).
    Filters out unsupported kwargs to prevent TypeError on instantiation.
    """
    import inspect
    import dataclasses
    from transformers import TrainingArguments

    # 1. Get valid parameters for TrainingArguments.__init__
    sig = inspect.signature(TrainingArguments.__init__)
    ta_params = sig.parameters

    # Check if TrainingArguments.__init__ accepts arbitrary **kwargs
    has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ta_params.values())

    # Build set of valid keys (parameters + dataclass fields if applicable)
    valid_keys = set(ta_params.keys())
    if dataclasses.is_dataclass(TrainingArguments):
        valid_keys.update(f.name for f in dataclasses.fields(TrainingArguments))

    # Enable gradient checkpointing by default to save VRAM and prevent CUDA OOM
    if "gradient_checkpointing" in valid_keys and "gradient_checkpointing" not in kwargs:
        kwargs["gradient_checkpointing"] = True

    # 2. Key mapping & standardizations

    # evaluation_strategy <-> eval_strategy (transformers >=4.46)
    if "eval_strategy" in valid_keys:
        if "evaluation_strategy" in kwargs:
            kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
        elif "eval_strategy" not in kwargs:
            kwargs["eval_strategy"] = "no"
    elif "evaluation_strategy" in valid_keys:
        if "eval_strategy" in kwargs:
            kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
        elif "evaluation_strategy" not in kwargs:
            kwargs["evaluation_strategy"] = "no"

    # num_epochs -> num_train_epochs
    if "num_epochs" in kwargs and "num_train_epochs" not in kwargs:
        kwargs["num_train_epochs"] = kwargs.pop("num_epochs")

    # per_device_batch_size -> per_device_train_batch_size
    if "per_device_batch_size" in kwargs and "per_device_train_batch_size" not in kwargs:
        kwargs["per_device_train_batch_size"] = kwargs.pop("per_device_batch_size")

    # Handle evaluation strategy vs load_best_model_at_end & save_strategy
    eval_val = kwargs.get("eval_strategy", kwargs.get("evaluation_strategy", "no"))
    if eval_val == "no" and "load_best_model_at_end" in valid_keys:
        kwargs["load_best_model_at_end"] = False

    if kwargs.get("save_strategy") == "epoch" and eval_val == "no" and "load_best_model_at_end" in valid_keys:
        kwargs["load_best_model_at_end"] = False

    # Handle warmup_ratio conversion if warmup_ratio is not supported but warmup_steps is
    if "warmup_ratio" in kwargs and "warmup_ratio" not in valid_keys:
        ratio = kwargs.pop("warmup_ratio")
        if "warmup_steps" in valid_keys and "warmup_steps" not in kwargs:
            kwargs["warmup_steps"] = max(1, int(100 * ratio))
            logger.info(f"Converted unsupported warmup_ratio ({ratio}) to warmup_steps ({kwargs['warmup_steps']})")

    # 3. Filter out any remaining unsupported kwargs if __init__ does not take **kwargs
    if not has_var_keyword:
        filtered_kwargs = {}
        for k, v in kwargs.items():
            if k in valid_keys:
                filtered_kwargs[k] = v
            else:
                logger.warning(f"Removing unsupported TrainingArguments parameter for current transformers version: '{k}'")
        kwargs = filtered_kwargs

    return TrainingArguments(output_dir=output_dir, **kwargs)


def make_trainer(
    model,
    args,
    train_dataset,
    data_collator=None,
    tokenizer=None,
    eval_dataset=None,
    callbacks=None,
    sequential=False,
    **extra_kwargs,
):
    """
    Version-safe Trainer factory.
    Handles processing_class / tokenizer renaming across transformers versions,
    and filters out unrecognized keyword arguments.

    sequential=True keeps the dataset order (no shuffling), which is needed for
    curriculum training; the default Trainer uses a random sampler.
    """
    import inspect
    from transformers import Trainer

    if sequential:
        from torch.utils.data import SequentialSampler

        class SequentialTrainer(Trainer):
            def _get_train_sampler(self, *args, **kwargs):
                return SequentialSampler(self.train_dataset)

        Trainer = SequentialTrainer

    sig = inspect.signature(Trainer.__init__)
    trainer_params = sig.parameters
    has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in trainer_params.values())

    kwargs = {
        "model": model,
        "args": args,
        "train_dataset": train_dataset,
    }
    if data_collator is not None:
        kwargs["data_collator"] = data_collator
    if eval_dataset is not None:
        kwargs["eval_dataset"] = eval_dataset
    if callbacks is not None:
        kwargs["callbacks"] = callbacks

    if tokenizer is not None:
        if "processing_class" in trainer_params:
            kwargs["processing_class"] = tokenizer
        else:
            kwargs["tokenizer"] = tokenizer

    for k, v in extra_kwargs.items():
        kwargs[k] = v

    if not has_var_keyword:
        kwargs = {k: v for k, v in kwargs.items() if k in trainer_params}

    return Trainer(**kwargs)

