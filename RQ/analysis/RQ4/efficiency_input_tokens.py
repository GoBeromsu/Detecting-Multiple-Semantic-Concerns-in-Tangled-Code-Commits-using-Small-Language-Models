"""Inference time by input tokens."""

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
    """Create box plot showing inference time distribution with Pearson correlation stats."""
    import matplotlib.pyplot as plt

    setup_plot_style()

    fig, ax = plt.subplots(figsize=PLOT_STYLE["figure_size"])

    context_lengths = sorted(df["context_len"].unique())
    box_data = [
        df[df["context_len"] == cl]["inference_time"].values for cl in context_lengths
    ]

    ax.boxplot(box_data, positions=context_lengths, **boxplot_style(widths=500))

    ax.set_xlabel("Input Token Length", fontweight="bold", color=COLORS["text"])
    ax.set_ylabel("Inference Time (seconds)", fontweight="bold", color=COLORS["text"])
    ax.set_xticks(context_lengths)
    ax.set_xticklabels([str(int(cl)) for cl in context_lengths])

    correlation, p_value = pearson_correlation(df, "context_len")
    add_correlation_text(ax, correlation, p_value, len(df))
    add_boxplot_legend(ax, loc="lower right")

    plt.tight_layout()

    output_path = output_dir / "boxplot_input_tokens_inference_time.png"
    plt.savefig(
        output_path, dpi=PLOT_STYLE["dpi"], bbox_inches="tight", facecolor="white"
    )
    plt.close()

    return output_path


def main() -> None:
    args, df, outliers = load_inputs("ef_input_tokens", ["context_len", "inference_time"])
    if args.stage != "analysis":
        create_boxplot(df, args.output_dir)
    if args.stage != "visualization":
        save_correlation(args, df, outliers, "context_len", "input_tokens", "efficiency_input_tokens_summary.json")


if __name__ == "__main__":
    main()
