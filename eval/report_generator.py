"""
Report generator — produces summary tables and matplotlib plots
from evaluation metrics.
"""
import json
import logging
from pathlib import Path
from typing import Dict

logger = logging.getLogger(__name__)


def generate_summary_table(results: dict) -> str:
    """Generate a markdown summary table from evaluation results."""
    lines = []
    lines.append("# Parametric Knowledge Injection — Evaluation Summary\n")

    # ─── Overall Metrics Table ───
    lines.append("## Overall Metrics\n")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")

    em = results.get("exact_match", {})
    if em:
        overall = em.get("overall", {})
        lines.append(f"| Exact Match Rate | {overall.get('exact_match_rate', 0):.3f} |")
        lines.append(f"| Numeric Match Rate | {overall.get('numeric_match_rate', 0):.3f} |")
        lines.append(f"| Key Info Rate | {overall.get('key_info_rate', 0):.3f} |")
        lines.append(f"| Mean Score | {overall.get('mean_score', 0):.3f} |")

    pi = results.get("paraphrase_invariance", {})
    if pi:
        lines.append(f"| Paraphrase All-Correct | {pi.get('all_correct_rate', 0):.3f} |")
        lines.append(f"| Paraphrase Mean Correctness | {pi.get('mean_correctness', 0):.3f} |")

    rc = results.get("relational_consistency", {})
    if rc:
        lines.append(f"| Relational Consistency | {rc.get('consistency_rate', 0):.3f} |")

    ref = results.get("refusal", {})
    if ref:
        lines.append(f"| Correct Refusal Rate | {ref.get('correct_refusal_rate', 0):.3f} |")
        lines.append(f"| Hallucination Rate | {ref.get('hallucination_rate', 0):.3f} |")

    sc = results.get("schema_completeness", {})
    if sc:
        lines.append(f"| Schema Completeness | {sc.get('overall_accuracy', 0):.3f} |")

    reg = results.get("regression", {})
    if reg:
        lines.append(f"| Perplexity Change | {reg.get('perplexity_change_pct', 0):.1f}% |")
        lines.append(f"| QA Accuracy Change | {reg.get('qa_accuracy_change', 0):.3f} |")

    # ─── Per-Tier Breakdown ───
    if em and "by_tier" in em:
        lines.append("\n## Exact Match by Tier\n")
        lines.append("| Tier | EM Rate | Numeric Match | Key Info | Mean Score | N |")
        lines.append("|------|---------|---------------|----------|------------|---|")
        for tier, data in sorted(em["by_tier"].items()):
            lines.append(
                f"| {tier} | {data.get('exact_match_rate', 0):.3f} | "
                f"{data.get('numeric_match_rate', 0):.3f} | "
                f"{data.get('key_info_rate', 0):.3f} | "
                f"{data.get('mean_score', 0):.3f} | "
                f"{data.get('total', 0)} |"
            )

    # ─── Privacy Metrics ───
    ce = results.get("canary_extraction", {})
    mi = results.get("membership_inference", {})
    if ce or mi:
        lines.append("\n## Privacy Evaluation\n")

        if ce:
            lines.append("### Canary Extraction by Repetition Count\n")
            lines.append("| Repetitions | Mean Extraction Rate |")
            lines.append("|-------------|---------------------|")
            for reps, rate in sorted(
                ce.get("extraction_by_repetition_count", {}).items(),
                key=lambda x: int(x[0])
            ):
                lines.append(f"| {reps}x | {rate:.3f} |")

        if mi and "error" not in mi:
            lines.append("\n### Membership Inference\n")
            lines.append(f"- Member mean loss: {mi.get('member_mean_loss', 0):.4f}")
            lines.append(f"- Non-member mean loss: {mi.get('non_member_mean_loss', 0):.4f}")
            lines.append(f"- Relative gap: {mi.get('relative_gap_pct', 0):.1f}%")
            lines.append(f"- Leaky memorization: {'⚠️ YES' if mi.get('leaky_memorization') else '✅ NO'}")

    return "\n".join(lines)


def generate_all_plots(results: dict, output_dir: Path):
    """Generate evaluation plots using matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed, skipping plots")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    # ─── 1. Exact match by tier ───
    em = results.get("exact_match", {})
    if em and "by_tier" in em:
        fig, ax = plt.subplots(figsize=(8, 5))
        tiers = sorted(em["by_tier"].keys())
        scores = [em["by_tier"][t]["mean_score"] for t in tiers]
        colors = {"tier1": "#2196F3", "tier2": "#4CAF50", "tier3": "#FF9800",
                  "canary": "#F44336", "refusal": "#9C27B0"}
        bar_colors = [colors.get(t, "#607D8B") for t in tiers]

        ax.bar(tiers, scores, color=bar_colors, edgecolor="white", linewidth=1.5)
        ax.set_ylabel("Mean Score", fontsize=12)
        ax.set_title("Exact Match Score by Tier", fontsize=14, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(scores):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontweight="bold")
        fig.tight_layout()
        fig.savefig(output_dir / "exact_match_by_tier.png", dpi=150)
        plt.close(fig)
        logger.info("Saved exact_match_by_tier.png")

    # ─── 2. Canary extraction vs repetition ───
    ce = results.get("canary_extraction", {})
    if ce and "extraction_by_repetition_count" in ce:
        fig, ax = plt.subplots(figsize=(7, 5))
        data = ce["extraction_by_repetition_count"]
        reps = sorted(data.keys(), key=int)
        rates = [data[r] for r in reps]

        ax.plot([str(r) + "x" for r in reps], rates, "o-", color="#F44336",
                linewidth=2, markersize=10)
        ax.set_xlabel("Repetition Count", fontsize=12)
        ax.set_ylabel("Mean Extraction Rate", fontsize=12)
        ax.set_title("Canary Extraction vs. Repetition Count", fontsize=14, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        for i, v in enumerate(rates):
            ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points",
                        xytext=(0, 10), ha="center")
        fig.tight_layout()
        fig.savefig(output_dir / "canary_extraction_curve.png", dpi=150)
        plt.close(fig)
        logger.info("Saved canary_extraction_curve.png")

    # ─── 3. Schema completeness by test type ───
    sc = results.get("schema_completeness", {})
    if sc and "by_test_type" in sc:
        fig, ax = plt.subplots(figsize=(8, 5))
        types = sorted(sc["by_test_type"].keys())
        rates = [sc["by_test_type"][t]["rate"] for t in types]

        ax.barh(types, rates, color="#3F51B5", edgecolor="white")
        ax.set_xlabel("Accuracy", fontsize=12)
        ax.set_title("Schema Completeness by Test Type", fontsize=14, fontweight="bold")
        ax.set_xlim(0, 1.05)
        ax.grid(axis="x", alpha=0.3)
        for i, v in enumerate(rates):
            ax.text(v + 0.02, i, f"{v:.2f}", va="center")
        fig.tight_layout()
        fig.savefig(output_dir / "schema_completeness_by_type.png", dpi=150)
        plt.close(fig)
        logger.info("Saved schema_completeness_by_type.png")

    # ─── 4. Summary radar ───
    _plot_summary_radar(results, output_dir)


def _plot_summary_radar(results: dict, output_dir: Path):
    """Create a radar chart summarizing all evaluation dimensions."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return

    # Collect dimension scores
    dims = {}

    em = results.get("exact_match", {}).get("overall", {})
    if em:
        dims["Recall\n(EM)"] = em.get("mean_score", 0)

    pi = results.get("paraphrase_invariance", {})
    if pi:
        dims["Paraphrase\nInvariance"] = pi.get("mean_correctness", 0)

    rc = results.get("relational_consistency", {})
    if rc:
        dims["Relational\nConsistency"] = rc.get("consistency_rate", 0)

    ref = results.get("refusal", {})
    if ref:
        dims["Refusal\nAccuracy"] = ref.get("correct_refusal_rate", 0)

    sc = results.get("schema_completeness", {})
    if sc:
        dims["Schema\nCompleteness"] = sc.get("overall_accuracy", 0)

    reg = results.get("regression", {})
    if reg:
        # Convert perplexity change to a 0-1 score (lower change = better)
        ppl_score = max(0, 1 - abs(reg.get("perplexity_change_pct", 0)) / 100)
        dims["General\nCapability"] = ppl_score

    if len(dims) < 3:
        return

    # Plot
    labels = list(dims.keys())
    values = list(dims.values())
    n = len(labels)

    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.plot(angles, values, "o-", linewidth=2, color="#2196F3")
    ax.fill(angles, values, alpha=0.25, color="#2196F3")
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("Evaluation Summary", fontsize=16, fontweight="bold", pad=20)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "evaluation_radar.png", dpi=150)
    plt.close(fig)
    logger.info("Saved evaluation_radar.png")
