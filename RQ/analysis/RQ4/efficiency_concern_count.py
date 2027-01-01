"""Inference time by concern count."""

from pathlib import Path

import pandas as pd

from ..plot_utils import COLORS, PLOT_STYLE, boxplot_style, setup_plot_style
from .utils import (
    add_boxplot_legend,
    add_correlation_text,
    load_inputs,
    pearson_correlation,
    save_correlation,
)


def create_boxplot(df: pd.DataFrame, output_dir: Path) -> Path:
    """Create box plot showing inference time distribution and correlation."""
    import matplotlib.pyplot as plt

    setup_plot_style()

    fig, ax = plt.subplots(figsize=PLOT_STYLE["figure_size"])

    concern_counts = sorted(df["concern_count"].unique())
    box_data = [
        df[df["concern_count"] == cc]["inference_time"].values for cc in concern_counts
    ]

    # Create box plot with unified colors
    ax.boxplot(box_data, tick_labels=concern_counts, **boxplot_style())

    ax.set_xlabel("Concern Count", fontweight="bold", color=COLORS["text"])
    ax.set_ylabel("Inference Time (seconds)", fontweight="bold", color=COLORS["text"])

    # Add correlation statistics with sample size
    correlation, p_value = pearson_correlation(df, "concern_count")
    add_correlation_text(ax, correlation, p_value, len(df))

    # Add legend for box plot components
    add_boxplot_legend(ax, loc="lower right")

    plt.tight_layout()

    output_path = output_dir / "boxplot_concern_count_inference_time.png"
    plt.savefig(
        output_path, dpi=PLOT_STYLE["dpi"], bbox_inches="tight", facecolor="white"
    )
    plt.close()

    return output_path


def main() -> None:
    args, df, outliers = load_inputs("ef_concern_count", ["concern_count", "inference_time"])
    if args.stage != "analysis":
        create_boxplot(df, args.output_dir)
    if args.stage != "visualization":
        save_correlation(args, df, outliers, "concern_count", "concern_count", "efficiency_analysis_summary.json")


if __name__ == "__main__":
    main()
