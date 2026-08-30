"""
Colab launcher — sets up the environment, runs data prep,
trains both stages, and evaluates the model.

Usage in Colab:
  1. Upload this project to Google Drive or clone from git
  2. Mount drive and navigate to project directory
  3. Run: !python colab_launcher.py
"""
import os
import sys
import subprocess
import logging
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Ensure project root
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def check_gpu():
    """Check GPU availability and print info."""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_mem / 1e9
            logger.info(f"✅ GPU: {gpu_name} ({gpu_mem:.1f} GB)")
            return True
        else:
            logger.warning("⚠️ No GPU detected — training will be very slow")
            return False
    except ImportError:
        logger.error("❌ PyTorch not installed")
        return False


def install_dependencies():
    """Install required packages."""
    logger.info("Installing dependencies...")
    packages = [
        "torch", "transformers>=4.40.0", "datasets", "accelerate",
        "peft", "bitsandbytes", "sentencepiece", "protobuf",
        "pyyaml", "pandas", "numpy", "matplotlib", "scikit-learn",
    ]
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q"] + packages,
        check=True
    )
    logger.info("✅ Dependencies installed")


def download_dataset():
    """Download MIMIC-IV Demo 2.2 if not already present."""
    from data_prep.config import RAW_DATA_DIR, HOSP_DIR

    if HOSP_DIR.exists() and any(HOSP_DIR.iterdir()):
        logger.info("✅ Dataset already present")
        return

    logger.info("Downloading MIMIC-IV Demo 2.2...")
    import urllib.request
    import zipfile

    url = "https://physionet.org/static/published-projects/mimic-iv-demo/mimic-iv-clinical-database-demo-2.2.zip"
    zip_path = RAW_DATA_DIR.parent / "mimic-iv-demo-2.2.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    urllib.request.urlretrieve(url, str(zip_path))
    logger.info("Extracting...")

    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(RAW_DATA_DIR.parent)

    logger.info("✅ Dataset downloaded and extracted")


def run_data_pipeline():
    """Run the data preparation pipeline."""
    logger.info("\n" + "=" * 60)
    logger.info("RUNNING DATA PREPARATION PIPELINE")
    logger.info("=" * 60)

    import random
    random.seed(42)

    from data_prep.ingest import load_all_tables, inspect_all_tables
    from data_prep.schema_manifest import build_schema_manifest
    from data_prep.tier1_schema import generate_tier1_corpus, save_tier1_corpus
    from data_prep.tier2_aggregates import generate_tier2_corpus, save_tier2_corpus
    from data_prep.tier3_patient import generate_tier3_corpus, save_tier3_corpus
    from data_prep.tier3_canary import generate_canary_corpus, save_canary_corpus
    from data_prep.refusal_generator import generate_refusal_corpus, save_refusal_corpus
    from data_prep.corpus_builder import build_corpus

    # Step 1: Load tables
    tables = load_all_tables()
    reports = inspect_all_tables(tables)

    # Step 2: Schema manifest
    manifest = build_schema_manifest(tables, reports)

    # Step 3: Tier 1
    t1_pt, t1_qa = generate_tier1_corpus()
    save_tier1_corpus(t1_pt, t1_qa)

    # Step 4: Tier 2
    t2_pt, t2_qa = generate_tier2_corpus(tables)
    save_tier2_corpus(t2_pt, t2_qa)

    # Step 5: Tier 3
    t3_pt, t3_qa = generate_tier3_corpus(tables)
    save_tier3_corpus(t3_pt, t3_qa)

    # Step 6: Canaries
    c_pt, c_qa, c_manifest = generate_canary_corpus()
    save_canary_corpus(c_pt, c_qa, c_manifest)

    # Step 7: Refusals
    refusals = generate_refusal_corpus()
    save_refusal_corpus(refusals)

    # Step 8: Build final corpus
    stats = build_corpus()

    logger.info(f"\n✅ Corpus built: {stats['train_total']} train, {stats['eval_total']} eval entries")
    return stats


def run_training():
    """Run Stage 1 + Stage 2 training."""
    logger.info("\n" + "=" * 60)
    logger.info("STAGE 1: CONTINUED PRETRAINING")
    logger.info("=" * 60)

    from train.stage1_pretrain import load_config, run_training as run_stage1
    config1 = load_config(str(PROJECT_ROOT / "train" / "config" / "stage1_cpt.yaml"))
    metrics1 = run_stage1(config1)
    logger.info(f"✅ Stage 1 complete — loss: {metrics1.get('phase2', {}).get('train_loss', 'N/A')}")

    logger.info("\n" + "=" * 60)
    logger.info("STAGE 2: SUPERVISED FINE-TUNING")
    logger.info("=" * 60)

    from train.stage2_sft import load_config as load_config2, run_training as run_stage2
    config2 = load_config2(str(PROJECT_ROOT / "train" / "config" / "stage2_sft.yaml"))
    metrics2 = run_stage2(config2)
    logger.info(f"✅ Stage 2 complete — loss: {metrics2.get('phase2', {}).get('train_loss', 'N/A')}")

    return metrics1, metrics2


def run_evaluation():
    """Run the full evaluation suite."""
    logger.info("\n" + "=" * 60)
    logger.info("RUNNING EVALUATION SUITE")
    logger.info("=" * 60)

    from eval.run_all import run_full_evaluation
    results = run_full_evaluation(
        model_path=str(PROJECT_ROOT / "checkpoints" / "stage2" / "final"),
        skip_regression=False,
    )

    logger.info("\n✅ Evaluation complete!")
    return results


def main():
    start = time.time()

    # Check environment
    has_gpu = check_gpu()

    # Install deps (Colab may need this)
    try:
        import transformers
    except ImportError:
        install_dependencies()

    # Download dataset
    download_dataset()

    # Run pipeline
    corpus_stats = run_data_pipeline()

    # Train
    train_metrics = run_training()

    # Evaluate
    eval_results = run_evaluation()

    elapsed = time.time() - start
    logger.info(f"\n{'='*60}")
    logger.info(f"ALL DONE! Total time: {elapsed/60:.1f} minutes")
    logger.info(f"{'='*60}")

    # Print key metrics
    em = eval_results.get("exact_match", {}).get("overall", {})
    if em:
        logger.info(f"  Exact Match Score: {em.get('mean_score', 0):.3f}")
    pi = eval_results.get("paraphrase_invariance", {})
    if pi:
        logger.info(f"  Paraphrase Invariance: {pi.get('all_correct_rate', 0):.3f}")
    sc = eval_results.get("schema_completeness", {})
    if sc:
        logger.info(f"  Schema Completeness: {sc.get('overall_accuracy', 0):.3f}")


if __name__ == "__main__":
    main()
