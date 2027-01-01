"""Hamming loss by model at the default message-on budget."""

import argparse
from pathlib import Path

import pandas as pd

from .. import output_options, read_models
from ..plot_utils import (
    COLORS,
    PLOT_STYLE,
    display_model_name,
    get_style_by_index,
    setup_plot_style,
)
from ..summary_ci import loss_range
from . import ANALYSIS_OUTPUT_DIR


def model_name(path: Path) -> str:
    # Preserve the standalone CSV interface for callers outside the manuscript workflow.
    if "gpt" in str(path).lower():
        return "GPT-4.1"
    if "LoRA" in str(path):
        return "QwenFT"
    return "Qwen" if "Qwen" in str(path) else path.stem


def create_performance_boxplot(
    csv_data: dict[str, pd.DataFrame], output_dir: Path
) -> Path:
    """Create box plot for hamming loss distribution by model."""
    import matplotlib.pyplot as plt

    setup_plot_style()

    if not csv_data:
        print("No CSV data found for boxplot generation")
        return None

    # Prepare data for plotting
    model_names = list(csv_data.keys())

    # Create figure
    fig, ax = plt.subplots(figsize=PLOT_STYLE["figure_size"])

    # Prepare box plot data with sequential styling
    box_data = []
    positions = []
    colors_list = []
    hatches_list = []

    for i, model_name in enumerate(model_names):
        if model_name in csv_data and len(csv_data[model_name]) > 0:
            box_data.append(csv_data[model_name]["hamming_loss"].tolist())
            positions.append(i)
            color, hatch = get_style_by_index(i)
            colors_list.append(color)
            hatches_list.append(hatch)

    # Create box plot
    if box_data:
        bp = ax.boxplot(
            box_data,
            positions=positions,
            widths=0.5,
            patch_artist=True,
            showfliers=True,  # Show outliers (points beyond 1.5*IQR)
            whis=1.5,  # Standard whisker length (1.5 * IQR)
            boxprops=dict(alpha=PLOT_STYLE["alpha"], edgecolor=COLORS["text"], linewidth=1.5),
            medianprops=dict(
                color=COLORS["success"], linewidth=PLOT_STYLE["line_width"]
            ),
            whiskerprops=dict(color=COLORS["text"], linewidth=PLOT_STYLE["line_width"]),
            capprops=dict(color=COLORS["text"], linewidth=PLOT_STYLE["line_width"]),
        )

        # Color each box with its corresponding model color and hatch pattern
        for patch, color, hatch in zip(bp["boxes"], colors_list, hatches_list):
            patch.set_facecolor(color)
            if hatch:
                patch.set_hatch(hatch)

        # Set flier properties for each model's color
        for flier, color in zip(bp["fliers"], colors_list):
            flier.set(
                marker="o",
                markerfacecolor=color,
                markersize=4,
                alpha=0.7,
                markeredgecolor="none",
            )

    # Set labels
    ax.set_xlabel("Model", fontweight="bold", color=COLORS["text"])
    ax.set_ylabel("Hamming Loss", fontweight="bold", color=COLORS["text"])

    # Set x-axis ticks and labels
    ax.set_xticks(positions)
    ax.set_xticklabels([display_model_name(n) for n in model_names])

    # Clean grid styling
    ax.grid(True, alpha=PLOT_STYLE["grid_alpha"], linestyle="-", linewidth=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()

    # Save plot
    plot_path = output_dir / "boxplot_model_performance.png"
    plt.savefig(
        plot_path, dpi=PLOT_STYLE["dpi"], bbox_inches="tight", facecolor="white"
    )
    plt.close()

    return plot_path


def write_tables(data, out):
    row = {"Metric": "Hamming Loss"}
    summaries = []
    for name, frame in data.items():
        summary = loss_range(display_model_name(name), frame)
        row[name] = summary["avg"]
        summaries.append(summary)
    pd.DataFrame([row]).to_csv(out / "performance_summary.csv", index=False, float_format="%.2f")
    pd.DataFrame(summaries).to_csv(out / "performance_summary_latex.csv", index=False, float_format="%.2f")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_files", type=Path, nargs="*")
    args = output_options(ANALYSIS_OUTPUT_DIR / "pf_summary", parser, mixed=True)
    data = {model_name(p): pd.read_csv(p) for p in args.csv_files} if args.csv_files else read_models()
    if args.stage != "visualization":
        write_tables(data, args.output_dir)
    if args.stage != "analysis":
        create_performance_boxplot(data, args.output_dir)


if __name__ == "__main__":
    main()
