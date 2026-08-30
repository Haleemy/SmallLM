"""
Training utilities — custom callbacks, quantization configs,
LoRA configs, and loss logging for tier-aware training.
"""
import json
import logging
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional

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

    Handles the breaking rename in transformers 4.46:
        evaluation_strategy  ->  eval_strategy
        save_strategy "epoch" requires eval_strategy != "no"

    Always safe to call: pass normal kwargs, this function
    routes them to the correct parameter name automatically.
    """
    import importlib
    from transformers import TrainingArguments

    # Detect which parameter name this version accepts
    import inspect
    ta_params = inspect.signature(TrainingArguments.__init__).parameters

    # evaluation_strategy → eval_strategy rename (transformers >=4.46)
    if "eval_strategy" in ta_params:
        # New name — remove old name if accidentally passed
        if "evaluation_strategy" in kwargs:
            kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
        elif "eval_strategy" not in kwargs:
            kwargs["eval_strategy"] = "no"
    else:
        # Old name — remove new name if accidentally passed
        if "eval_strategy" in kwargs:
            kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
        elif "evaluation_strategy" not in kwargs:
            kwargs["evaluation_strategy"] = "no"

    # If eval is disabled, load_best_model_at_end must be False
    eval_disabled = kwargs.get("eval_strategy", kwargs.get("evaluation_strategy", "no")) == "no"
    if eval_disabled:
        kwargs["load_best_model_at_end"] = False

    return TrainingArguments(output_dir=output_dir, **kwargs)
