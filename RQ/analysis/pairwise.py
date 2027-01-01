"""Turn already aligned predictions into the existing pairwise JSON and CSV tables."""

import json
from itertools import combinations
from pathlib import Path

import pandas as pd

from .stats_utils import compute_pairwise_stats

PAIR_COLUMNS = {
    "LLM vs SLM": "LLM_SLM",
    "LLM vs Fine-tuned SLM": "LLM_FT",
    "SLM vs Fine-tuned SLM": "SLM_FT",
}


def compare_models(frames: dict[str, pd.DataFrame]) -> dict:
    return {
        f"{a} vs {b}": compute_pairwise_stats(
            frames[a]["hamming_loss"].values, frames[b]["hamming_loss"].values
        )
        for a, b in combinations(frames, 2)
        if not frames[a].empty and not frames[b].empty
    }


def model_rows(groups: dict, column: str) -> list[dict]:
    rows = []
    for key, pairs in groups.items():
        row = {column: key}
        for name, suffix in PAIR_COLUMNS.items():
            stats = pairs.get(name, {})
            row[f"A_{suffix}"] = stats.get("effect_size", "")
            row[f"p_{suffix}"] = stats.get("p_value", "")
        rows.append(row)
    return rows


def save_tables(out: Path, name: str, results: dict, rows: list[dict], **summary) -> None:
    results["summary"] = {
        "test_method": "Wilcoxon Signed-Rank Test (two-sided, paired)",
        "effect_size_metric": "Vargha-Delaney A12",
        "significance_threshold": 0.05,
        **summary,
    }
    with (out / f"{name}_pairwise_pvalues.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    pd.DataFrame(rows).to_csv(out / f"{name}_pairwise_latex.csv", index=False)
