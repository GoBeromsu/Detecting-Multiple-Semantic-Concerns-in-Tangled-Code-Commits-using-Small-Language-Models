#!/usr/bin/env python3
"""
Model Comparison Analysis: LLM vs SLM vs Fine-tuned SLM
Compares performance between GPT-4.1, Qwen, and Qwen Fine-tuned models.
Analyzes cases where models disagree and their prediction patterns.
"""

import ast
import json
from datetime import datetime

import pandas as pd

from .. import output_options, read_models
from ..stats_utils import align_paired
from . import ANALYSIS_OUTPUT_DIR


def parse_json_types(type_str: str) -> list:
    """Parse JSON string containing types array."""
    try:
        # Handle string representation of list
        if isinstance(type_str, str):
            return ast.literal_eval(type_str)
        return type_str
    except (ValueError, SyntaxError):
        # Fallback: try to parse as JSON
        try:
            return json.loads(type_str)
        except json.JSONDecodeError:
            print(f"Warning: Could not parse types: {type_str}")
            return []


def check_any_label_match(predicted_types: list, actual_types: list) -> bool:
    """Check if any predicted label matches any actual label."""
    if not predicted_types or not actual_types:
        return False
    return bool(set(predicted_types) & set(actual_types))


def preprocess_model_results(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Preprocess one model's already-aligned results."""
    df = df.copy()

    # Parse types columns
    df["predicted_types_parsed"] = df["predicted_types"].apply(parse_json_types)
    df["actual_types_parsed"] = df["actual_types"].apply(parse_json_types)

    # Calculate both exact match and any label match
    df[f"{model_name}_any_match"] = df.apply(
        lambda row: check_any_label_match(
            row["predicted_types_parsed"], row["actual_types_parsed"]
        ),
        axis=1,
    )

    # Select relevant columns for this model
    result_df = pd.DataFrame(
        {
            f"{model_name}_predicted": df["predicted_types_parsed"],
            f"{model_name}_exact_match": df["exact_match"],
            f"{model_name}_any_match": df[f"{model_name}_any_match"],
            "actual_types": df["actual_types_parsed"],  # Keep one copy of actual types
        }
    )

    return result_df


def create_comparison_dataset(
    llm_df: pd.DataFrame, slm_df: pd.DataFrame, ft_slm_df: pd.DataFrame
) -> pd.DataFrame:
    """Create combined dataset with all model predictions and match results."""

    # Safe to combine by index: the frames were aligned commit-for-commit at load time
    dataset = pd.DataFrame(
        {
            "Row_Index": range(len(llm_df)),
            "Actual_Types": llm_df["actual_types"].apply(str),
            "LLM_Prediction": llm_df["LLM_predicted"].apply(str),
            "LLM_Exact_Match": llm_df["LLM_exact_match"],
            "LLM_Any_Match": llm_df["LLM_any_match"],
            "SLM_Prediction": slm_df["SLM_predicted"].apply(str),
            "SLM_Exact_Match": slm_df["SLM_exact_match"],
            "SLM_Any_Match": slm_df["SLM_any_match"],
            "FineTuned_SLM_Prediction": ft_slm_df["Fine_tuned_SLM_predicted"].apply(
                str
            ),
            "FineTuned_SLM_Exact_Match": ft_slm_df["Fine_tuned_SLM_exact_match"],
            "FineTuned_SLM_Any_Match": ft_slm_df["Fine_tuned_SLM_any_match"],
        }
    )

    return dataset


def analyze_performance_patterns(dataset: pd.DataFrame) -> pd.DataFrame:
    """Analyze performance patterns using pandas operations."""

    # Add performance analysis columns
    analysis = dataset.copy()

    # Conservative analysis: models that got NO labels right (any_match = False)
    analysis["LLM_Complete_Miss"] = ~analysis["LLM_Any_Match"]
    analysis["SLM_Complete_Miss"] = ~analysis["SLM_Any_Match"]
    analysis["FineTuned_SLM_Complete_Miss"] = ~analysis["FineTuned_SLM_Any_Match"]

    # Count how many models completely missed
    analysis["Total_Complete_Misses"] = (
        analysis["LLM_Complete_Miss"].astype(int)
        + analysis["SLM_Complete_Miss"].astype(int)
        + analysis["FineTuned_SLM_Complete_Miss"].astype(int)
    )

    return analysis


def generate_comprehensive_analysis(analysis: pd.DataFrame) -> dict:
    """Generate comprehensive JSON analysis using pandas vectorized operations."""

    total_samples = len(analysis)

    # Complete miss statistics using pandas vectorized operations
    miss_cols = [
        "LLM_Complete_Miss",
        "SLM_Complete_Miss",
        "FineTuned_SLM_Complete_Miss",
    ]
    miss_counts = analysis[miss_cols].sum()
    complete_miss_stats = {
        "total_samples": total_samples,
        **{
            col.replace("_Complete_Miss", ""): {
                "complete_misses": int(miss_counts[col]),
                "percentage": float(miss_counts[col] / total_samples * 100),
            }
            for col in miss_cols
        },
    }

    # Extract specific patterns using pandas boolean indexing
    all_models_miss = analysis[analysis["Total_Complete_Misses"] == 3]
    llm_miss_others_correct = analysis[
        analysis["LLM_Complete_Miss"]
        & ~analysis["SLM_Complete_Miss"]
        & ~analysis["FineTuned_SLM_Complete_Miss"]
    ]
    slms_miss_llm_correct = analysis[
        ~analysis["LLM_Complete_Miss"]
        & analysis["SLM_Complete_Miss"]
        & analysis["FineTuned_SLM_Complete_Miss"]
    ]

    # Convert dataframes to examples using pandas to_dict
    def df_to_examples(df: pd.DataFrame) -> list:
        return (
            df[
                [
                    "Actual_Types",
                    "LLM_Prediction",
                    "SLM_Prediction",
                    "FineTuned_SLM_Prediction",
                ]
            ]
            .rename(
                columns={
                    "Actual_Types": "actual_types",
                    "LLM_Prediction": "LLM_prediction",
                    "SLM_Prediction": "SLM_prediction",
                    "FineTuned_SLM_Prediction": "FineTuned_SLM_prediction",
                }
            )
            .to_dict("records")
        )

    # Generate difficulty rankings using pandas vectorized operations
    def get_difficulty_ranking(model_column: str) -> list:
        """Get difficulty ranking using pandas vectorized operations."""
        model_misses = analysis[analysis[model_column]]
        # Parse actual types and create sorted tuples for consistent grouping
        parsed_types = (
            model_misses["Actual_Types"]
            .apply(ast.literal_eval)
            .apply(lambda x: tuple(sorted(x)))
        )
        # Use pandas value_counts instead of Counter
        miss_counts = parsed_types.value_counts()
        total_model_misses = len(model_misses)

        return [
            {
                "label_combination": list(label_combo),
                "miss_count": int(count),
                "percentage_of_model_misses": float(count / total_model_misses * 100),
            }
            for label_combo, count in miss_counts.items()
        ]

    # Generate miss pattern distribution using pandas value_counts
    miss_pattern_counts = analysis["Total_Complete_Misses"].value_counts().sort_index()
    miss_pattern_analysis = {
        f"{miss_count}_models_missed": {
            "count": int(sample_count),
            "percentage": float(sample_count / total_samples * 100),
        }
        for miss_count, sample_count in miss_pattern_counts.items()
    }

    return {
        "analysis_metadata": {
            "total_samples": total_samples,
            "analysis_timestamp": datetime.now().isoformat(),
            "description": "Conservative analysis of complete misses using pandas vectorized operations",
        },
        "complete_miss_statistics": complete_miss_stats,
        "miss_pattern_distribution": miss_pattern_analysis,
        "common_failures": {
            "all_models_missed": {
                "count": len(all_models_miss),
                "percentage": float(len(all_models_miss) / total_samples * 100),
                "examples": df_to_examples(all_models_miss),
            }
        },
        "unique_model_patterns": {
            "llm_unique_failures": {
                "description": "LLM missed but both SLMs got it right",
                "count": len(llm_miss_others_correct),
                "percentage": float(len(llm_miss_others_correct) / total_samples * 100),
                "examples": df_to_examples(llm_miss_others_correct),
            },
            "llm_unique_successes": {
                "description": "Both SLMs missed but LLM got it right",
                "count": len(slms_miss_llm_correct),
                "percentage": float(len(slms_miss_llm_correct) / total_samples * 100),
                "examples": df_to_examples(slms_miss_llm_correct),
            },
        },
        "difficulty_rankings": {
            "LLM": get_difficulty_ranking("LLM_Complete_Miss"),
            "SLM": get_difficulty_ranking("SLM_Complete_Miss"),
            "FineTuned_SLM": get_difficulty_ranking("FineTuned_SLM_Complete_Miss"),
        },
    }


def main():
    out = output_options(ANALYSIS_OUTPUT_DIR / "pf_model_comparison").output_dir
    aligned = align_paired(read_models(roles=True))
    dataset = create_comparison_dataset(
        preprocess_model_results(aligned["LLM"], "LLM"),
        preprocess_model_results(aligned["SLM"], "SLM"),
        preprocess_model_results(aligned["Fine-tuned SLM"], "Fine_tuned_SLM"),
    )
    analysis = generate_comprehensive_analysis(analyze_performance_patterns(dataset))
    dataset.to_csv(out / "model_comparison_dataset.csv", index=False)
    with (out / "model_comparison_analysis.json").open("w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
