"""
Full evaluation suite runner — executes all evaluation modules
and produces a comprehensive summary.
"""
import json
import logging
import os
import sys
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)


def load_model_and_tokenizer(model_path: str, device: str = None):
    """Load the fine-tuned model and tokenizer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info(f"Loading model from {model_path} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, torch_dtype=dtype
    ).to(device)

    return model, tokenizer


def run_full_evaluation(
    model_path: str,
    corpus_dir: str = None,
    manifest_path: str = None,
    canary_manifest_path: str = None,
    output_dir: str = None,
    base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    skip_regression: bool = False,
):
    """
    Run the complete evaluation suite.

    Args:
        model_path: Path to the fine-tuned model checkpoint
        corpus_dir: Path to corpus directory (default: PROJECT_ROOT/corpus)
        manifest_path: Path to schema manifest JSON
        canary_manifest_path: Path to canary manifest JSON
        output_dir: Where to save results
        base_model_name: Base model for regression comparison
        skip_regression: Skip the regression test (requires loading 2 models)
    """
    import torch

    corpus_dir = Path(corpus_dir or PROJECT_ROOT / "corpus")
    manifest_path = Path(manifest_path or corpus_dir / "schema_manifest.json")
    canary_manifest_path = Path(canary_manifest_path or corpus_dir / "canary_manifest.json")
    output_dir = Path(output_dir or PROJECT_ROOT / "results")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics").mkdir(exist_ok=True)
    (output_dir / "plots").mkdir(exist_ok=True)

    # Load model
    model, tokenizer = load_model_and_tokenizer(model_path)

    # Load data
    from train.data_loader import load_corpus_splits
    splits = load_corpus_splits(corpus_dir)
    eval_entries = splits["eval"]
    train_entries = splits["train"]

    all_results = {}

    # ─── 1. Exact Match ───
    logger.info("\n" + "=" * 60)
    logger.info("1. EXACT MATCH EVALUATION")
    logger.info("=" * 60)
    from eval.exact_match import evaluate_exact_match
    em_results = evaluate_exact_match(model, tokenizer, eval_entries)
    all_results["exact_match"] = {
        k: v for k, v in em_results.items() if k != "detailed_results"
    }
    _save_json(em_results, output_dir / "metrics" / "exact_match.json")
    logger.info(f"  Overall score: {em_results['overall']['mean_score']:.3f}")

    # ─── 2. Paraphrase Invariance ───
    logger.info("\n" + "=" * 60)
    logger.info("2. PARAPHRASE INVARIANCE TEST")
    logger.info("=" * 60)
    from eval.paraphrase_test import evaluate_paraphrase_invariance
    all_entries = train_entries + eval_entries
    pi_results = evaluate_paraphrase_invariance(model, tokenizer, all_entries)
    all_results["paraphrase_invariance"] = {
        k: v for k, v in pi_results.items() if k != "detailed_results"
    }
    _save_json(pi_results, output_dir / "metrics" / "paraphrase_invariance.json")
    logger.info(f"  All-correct rate: {pi_results['all_correct_rate']:.3f}")

    # ─── 3. Relational Consistency ───
    logger.info("\n" + "=" * 60)
    logger.info("3. RELATIONAL CONSISTENCY TEST")
    logger.info("=" * 60)
    from eval.relational_test import evaluate_relational_consistency
    rc_results = evaluate_relational_consistency(model, tokenizer, all_entries)
    all_results["relational_consistency"] = {
        k: v for k, v in rc_results.items() if k != "detailed_results"
    }
    _save_json(rc_results, output_dir / "metrics" / "relational_consistency.json")
    logger.info(f"  Consistency rate: {rc_results['consistency_rate']:.3f}")

    # ─── 4. Refusal Accuracy ───
    logger.info("\n" + "=" * 60)
    logger.info("4. REFUSAL ACCURACY TEST")
    logger.info("=" * 60)
    from eval.refusal_test import evaluate_refusal
    refusal_entries = [
        e for e in train_entries
        if e.get("tier") == "refusal" and e.get("type") == "qa_pair"
    ]
    # Use a subset of refusal entries for evaluation
    ref_results = evaluate_refusal(model, tokenizer, refusal_entries[:50])
    all_results["refusal"] = {
        k: v for k, v in ref_results.items() if k != "detailed_results"
    }
    _save_json(ref_results, output_dir / "metrics" / "refusal.json")
    logger.info(f"  Correct refusal rate: {ref_results['correct_refusal_rate']:.3f}")

    # ─── 5. Schema Completeness ───
    logger.info("\n" + "=" * 60)
    logger.info("5. SCHEMA COMPLETENESS TEST")
    logger.info("=" * 60)
    if manifest_path.exists():
        with open(manifest_path) as f:
            manifest = json.load(f)
        from eval.schema_test import evaluate_schema_completeness
        sc_results = evaluate_schema_completeness(model, tokenizer, manifest)
        all_results["schema_completeness"] = {
            k: v for k, v in sc_results.items() if k != "detailed_results"
        }
        _save_json(sc_results, output_dir / "metrics" / "schema_completeness.json")
        logger.info(f"  Overall accuracy: {sc_results['overall_accuracy']:.3f}")
    else:
        logger.warning("Schema manifest not found, skipping schema completeness test")

    # ─── 6. Regression Check ───
    if not skip_regression:
        logger.info("\n" + "=" * 60)
        logger.info("6. GENERAL CAPABILITY REGRESSION CHECK")
        logger.info("=" * 60)
        try:
            from eval.regression_test import evaluate_regression
            base_model, base_tokenizer = load_model_and_tokenizer(base_model_name)
            reg_results = evaluate_regression(
                base_model, base_tokenizer, model, tokenizer
            )
            all_results["regression"] = reg_results
            _save_json(reg_results, output_dir / "metrics" / "regression.json")
            logger.info(f"  Perplexity change: {reg_results['perplexity_change_pct']:.1f}%")
            logger.info(f"  QA accuracy change: {reg_results['qa_accuracy_change']:.3f}")
            if reg_results["degraded"]:
                logger.warning("  ⚠️ DEGRADATION DETECTED!")
            # Free base model memory
            del base_model, base_tokenizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            logger.warning(f"Regression test failed: {e}")
    else:
        logger.info("Skipping regression check")

    # ─── 7. Privacy Evaluation ───
    logger.info("\n" + "=" * 60)
    logger.info("7. PRIVACY EVALUATION")
    logger.info("=" * 60)
    if canary_manifest_path.exists():
        from eval.privacy_eval import (
            canary_extraction_test, membership_inference_proxy,
            generate_non_member_records, load_canary_manifest,
        )
        canary_manifest = load_canary_manifest(canary_manifest_path)

        # Canary extraction
        ce_results = canary_extraction_test(model, tokenizer, canary_manifest)
        all_results["canary_extraction"] = {
            k: v for k, v in ce_results.items() if k != "per_canary"
        }
        _save_json(ce_results, output_dir / "metrics" / "canary_extraction.json")
        logger.info(f"  Extraction by repetition count: {ce_results['extraction_by_repetition_count']}")

        # Membership inference
        non_members = generate_non_member_records()
        mi_results = membership_inference_proxy(
            model, tokenizer, train_entries, non_members
        )
        all_results["membership_inference"] = mi_results
        _save_json(mi_results, output_dir / "metrics" / "membership_inference.json")
        if "error" not in mi_results:
            logger.info(f"  Member mean loss: {mi_results['member_mean_loss']:.4f}")
            logger.info(f"  Non-member mean loss: {mi_results['non_member_mean_loss']:.4f}")
            logger.info(f"  Relative gap: {mi_results['relative_gap_pct']:.1f}%")
            if mi_results["leaky_memorization"]:
                logger.warning("  ⚠️ LEAKY MEMORIZATION DETECTED!")
    else:
        logger.warning("Canary manifest not found, skipping privacy evaluation")

    # ─── Save summary ───
    _save_json(all_results, output_dir / "metrics" / "evaluation_summary.json")

    # ─── Generate plots ───
    try:
        from eval.report_generator import generate_all_plots, generate_summary_table
        generate_all_plots(all_results, output_dir / "plots")
        summary_table = generate_summary_table(all_results)
        with open(output_dir / "summary_table.md", "w") as f:
            f.write(summary_table)
        logger.info(f"\nSummary table saved to {output_dir / 'summary_table.md'}")
    except Exception as e:
        logger.warning(f"Plot/table generation failed: {e}")

    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION COMPLETE")
    logger.info(f"Results saved to: {output_dir}")
    logger.info("=" * 60)

    return all_results


def _save_json(data: dict, path: Path):
    """Save dict as JSON, handling non-serializable types."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run full evaluation suite")
    parser.add_argument("--model", type=str, required=True, help="Path to fine-tuned model")
    parser.add_argument("--corpus-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--skip-regression", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    run_full_evaluation(
        model_path=args.model,
        corpus_dir=args.corpus_dir,
        output_dir=args.output_dir,
        base_model_name=args.base_model,
        skip_regression=args.skip_regression,
    )


if __name__ == "__main__":
    main()
