"""
Master pipeline script — runs all data preparation steps in sequence.
Usage: python data_prep/run_pipeline.py
"""
import logging
import os
import random
import sys
import time

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger(__name__)
    random.seed(42)

    start = time.time()

    # ─── Step 1: Load and inspect tables ───
    logger.info("=" * 60)
    logger.info("STEP 1: Loading and inspecting MIMIC-IV tables")
    logger.info("=" * 60)

    from data_prep.ingest import load_all_tables, inspect_all_tables
    tables = load_all_tables()
    if not tables:
        logger.error("No tables loaded! Check data/raw/ directory.")
        sys.exit(1)
    reports = inspect_all_tables(tables)

    # ─── Step 2: Build schema manifest ───
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: Building schema manifest")
    logger.info("=" * 60)

    from data_prep.schema_manifest import build_schema_manifest
    manifest = build_schema_manifest(tables, reports)

    # ─── Step 3: Generate Tier 1 corpus (schema) ───
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: Generating Tier 1 (schema) corpus")
    logger.info("=" * 60)

    from data_prep.tier1_schema import generate_tier1_corpus, save_tier1_corpus
    t1_pretrain, t1_qa = generate_tier1_corpus()
    save_tier1_corpus(t1_pretrain, t1_qa)

    # ─── Step 4: Generate Tier 2 corpus (aggregates) ───
    logger.info("\n" + "=" * 60)
    logger.info("STEP 4: Generating Tier 2 (aggregate) corpus")
    logger.info("=" * 60)

    from data_prep.tier2_aggregates import generate_tier2_corpus, save_tier2_corpus
    t2_pretrain, t2_qa = generate_tier2_corpus(tables)
    save_tier2_corpus(t2_pretrain, t2_qa)

    # ─── Step 5: Generate Tier 3 corpus (patient-level) ───
    logger.info("\n" + "=" * 60)
    logger.info("STEP 5: Generating Tier 3 (patient-level) corpus")
    logger.info("=" * 60)

    from data_prep.tier3_patient import generate_tier3_corpus, save_tier3_corpus
    t3_pretrain, t3_qa = generate_tier3_corpus(tables)
    save_tier3_corpus(t3_pretrain, t3_qa)

    # ─── Step 6: Generate canary corpus ───
    logger.info("\n" + "=" * 60)
    logger.info("STEP 6: Generating canary corpus")
    logger.info("=" * 60)

    from data_prep.tier3_canary import generate_canary_corpus, save_canary_corpus
    canary_pretrain, canary_qa, canary_manifest = generate_canary_corpus()
    save_canary_corpus(canary_pretrain, canary_qa, canary_manifest)

    # ─── Step 7: Generate refusal corpus ───
    logger.info("\n" + "=" * 60)
    logger.info("STEP 7: Generating refusal corpus")
    logger.info("=" * 60)

    from data_prep.refusal_generator import generate_refusal_corpus, save_refusal_corpus
    refusal_entries = generate_refusal_corpus()
    save_refusal_corpus(refusal_entries)

    # ─── Step 8: Build final corpus (held-out split) ───
    logger.info("\n" + "=" * 60)
    logger.info("STEP 8: Building final corpus with held-out split")
    logger.info("=" * 60)

    from data_prep.corpus_builder import build_corpus
    stats = build_corpus()

    # ─── Summary ───
    elapsed = time.time() - start
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Time elapsed: {elapsed:.1f} seconds")
    logger.info(f"\nCorpus Summary:")
    logger.info(f"  Tier 1 (schema):    {len(t1_pretrain)} pretrain + {len(t1_qa)} QA")
    logger.info(f"  Tier 2 (aggregate): {len(t2_pretrain)} pretrain + {len(t2_qa)} QA")
    logger.info(f"  Tier 3 (patient):   {len(t3_pretrain)} pretrain + {len(t3_qa)} QA")
    logger.info(f"  Canary:             {len(canary_pretrain)} pretrain + {len(canary_qa)} QA")
    logger.info(f"  Refusal:            {len(refusal_entries)} QA")
    logger.info(f"\n  Train split: {stats['train_total']} entries")
    logger.info(f"  Eval split:  {stats['eval_total']} entries")
    logger.info(f"  Holdout rate: {stats['holdout_rate']:.1f}%")


if __name__ == "__main__":
    main()
