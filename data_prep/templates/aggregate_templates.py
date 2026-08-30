"""
Verbalization templates for Tier 2 (aggregate/cohort-level knowledge).
Templates for converting computed statistics into natural language.
"""
from typing import List, Dict, Any


def statement_count(entity: str, count: int, context: str = "") -> List[str]:
    """Generate statement variants for a simple count."""
    ctx = f" {context}" if context else ""
    return [
        f"There are {count} {entity}{ctx} in this MIMIC-IV demo dataset.",
        f"The MIMIC-IV demo dataset contains {count} {entity}{ctx}.",
        f"A total of {count} {entity}{ctx} are recorded in this dataset.",
    ]


def statement_distribution(
    category: str, distribution: Dict[str, int], entity: str = "records"
) -> List[str]:
    """Generate statement variants for a distribution/breakdown."""
    parts = [f"{v} {k}" for k, v in sorted(distribution.items(), key=lambda x: -x[1])]
    dist_str = ", ".join(parts)

    return [
        f"The breakdown of {entity} by {category} is: {dist_str}.",
        f"When grouped by {category}, the {entity} are distributed as follows: {dist_str}.",
    ]


def statement_top_k(
    what: str, items: List[tuple], k: int = 10, context: str = ""
) -> List[str]:
    """Generate statements for top-K most common items. Items: list of (name, count)."""
    ctx = f" {context}" if context else ""
    items_str = "; ".join(f"{name} ({count})" for name, count in items[:k])

    return [
        f"The {k} most common {what}{ctx} are: {items_str}.",
        f"Ranked by frequency, the top {k} {what}{ctx} in this dataset are: {items_str}.",
    ]


def statement_statistics(
    what: str, mean: float, median: float,
    min_val: float, max_val: float, unit: str = ""
) -> List[str]:
    """Generate statements for descriptive statistics."""
    unit_str = f" {unit}" if unit else ""
    return [
        (
            f"The average {what} is {mean:.2f}{unit_str}, "
            f"with a median of {median:.2f}{unit_str}. "
            f"The range is from {min_val:.2f} to {max_val:.2f}{unit_str}."
        ),
        (
            f"For {what}, the mean is {mean:.2f}{unit_str} and the median is "
            f"{median:.2f}{unit_str}, ranging between {min_val:.2f} and {max_val:.2f}{unit_str}."
        ),
    ]


def statement_percentage(
    what: str, count: int, total: int, context: str = ""
) -> List[str]:
    """Generate statements for a percentage/proportion."""
    pct = (count / total * 100) if total > 0 else 0
    ctx = f" {context}" if context else ""
    return [
        f"{count} out of {total} {what}{ctx} ({pct:.1f}%).",
        f"Of the {total} {what}{ctx}, {count} ({pct:.1f}%) meet this criterion.",
    ]


# ─── QA templates for aggregates ───

def qa_count(entity: str, count: int, context: str = "") -> List[dict]:
    """Generate QA pairs for a count aggregate."""
    ctx = f" {context}" if context else ""
    return [
        {
            "question": f"How many {entity} are there{ctx} in this dataset?",
            "answer": f"There are {count} {entity}{ctx} in this dataset.",
            "phrasing_variant": 1,
        },
        {
            "question": f"What is the total number of {entity}{ctx}?",
            "answer": f"The total number of {entity}{ctx} is {count}.",
            "phrasing_variant": 2,
        },
    ]


def qa_top_k(
    what: str, items: List[tuple], k: int = 5, context: str = ""
) -> List[dict]:
    """Generate QA pairs for top-K queries."""
    ctx = f" {context}" if context else ""
    items_str = "; ".join(f"{name} ({count})" for name, count in items[:k])
    most_common = items[0][0] if items else "unknown"

    qa_pairs = [
        {
            "question": f"What are the most common {what}{ctx}?",
            "answer": f"The most common {what}{ctx} are: {items_str}.",
            "phrasing_variant": 1,
        },
        {
            "question": f"Which {what} occur most frequently{ctx}?",
            "answer": f"The most frequently occurring {what}{ctx} are: {items_str}.",
            "phrasing_variant": 2,
        },
        {
            "question": f"What is the single most common {what.rstrip('s')}{ctx}?",
            "answer": f"The most common {what.rstrip('s')}{ctx} is {most_common}.",
            "phrasing_variant": 3,
        },
    ]
    return qa_pairs


def qa_statistics(
    what: str, mean: float, median: float,
    min_val: float, max_val: float, unit: str = ""
) -> List[dict]:
    """Generate QA pairs for descriptive statistics."""
    unit_str = f" {unit}" if unit else ""
    return [
        {
            "question": f"What is the average {what}?",
            "answer": f"The average {what} is {mean:.2f}{unit_str}.",
            "phrasing_variant": 1,
        },
        {
            "question": f"What are the statistics for {what}?",
            "answer": (
                f"The {what} has a mean of {mean:.2f}{unit_str}, "
                f"median of {median:.2f}{unit_str}, "
                f"minimum of {min_val:.2f}{unit_str}, "
                f"and maximum of {max_val:.2f}{unit_str}."
            ),
            "phrasing_variant": 2,
        },
        {
            "question": f"What is the median {what}?",
            "answer": f"The median {what} is {median:.2f}{unit_str}.",
            "phrasing_variant": 3,
        },
    ]


def qa_distribution(
    category: str, distribution: Dict[str, int], entity: str = "records"
) -> List[dict]:
    """Generate QA pairs for distribution queries."""
    parts = [f"{k}: {v}" for k, v in sorted(distribution.items(), key=lambda x: -x[1])]
    dist_str = ", ".join(parts)
    most_common = max(distribution.items(), key=lambda x: x[1])

    return [
        {
            "question": f"What is the distribution of {entity} by {category}?",
            "answer": f"The distribution of {entity} by {category} is: {dist_str}.",
            "phrasing_variant": 1,
        },
        {
            "question": f"How are {entity} distributed across {category} categories?",
            "answer": f"Across {category} categories, {entity} are distributed as: {dist_str}.",
            "phrasing_variant": 2,
        },
        {
            "question": f"What is the most common {category} among {entity}?",
            "answer": f"The most common {category} is {most_common[0]} with {most_common[1]} {entity}.",
            "phrasing_variant": 3,
        },
    ]


def qa_percentage(
    what: str, count: int, total: int, context: str = ""
) -> List[dict]:
    """Generate QA pairs for percentage queries."""
    pct = (count / total * 100) if total > 0 else 0
    ctx = f" {context}" if context else ""
    return [
        {
            "question": f"What percentage of {what} {context}?",
            "answer": f"{pct:.1f}% of {what} ({count} out of {total}){ctx}.",
            "phrasing_variant": 1,
        },
        {
            "question": f"How many {what} {context}, and what fraction is that?",
            "answer": f"{count} out of {total} {what} ({pct:.1f}%){ctx}.",
            "phrasing_variant": 2,
        },
    ]
