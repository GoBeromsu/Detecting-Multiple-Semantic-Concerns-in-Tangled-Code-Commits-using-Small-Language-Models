"""Hamming loss distributions by model and input budget."""

from pathlib import Path

import numpy as np
import pandas as pd

from .. import CONTEXTS, output_options, read_models
from ..plot_utils import (
    COLORS,
    PLOT_STYLE,
    create_legend_patches,
    display_model_name,
    get_style_by_index,
    setup_plot_style,
)
from ..summary_ci import loss_range
from . import ANALYSIS_OUTPUT_DIR


def create_context_length_boxplot(
    csv_data_by_context: dict, output_dir: Path, metric: str = "hamming_loss"
) -> Path:
    """Create box plots for metric distribution by context length and model."""
    import matplotlib.pyplot as plt

    setup_plot_style()

    if not csv_data_by_context:
        print(f"No CSV data found for {metric} boxplot generation")
        return None

    # Prepare data for plotting - organize by context length
    context_lengths = sorted(csv_data_by_context.keys())
    model_names = []

    # Get model names from first available context length
    for context_length in context_lengths:
        if csv_data_by_context[context_length]:
            model_names = list(csv_data_by_context[context_length].keys())
            break

    if not model_names:
        print("No model data found")
        return None

    # Create data structure: context_length -> model_name -> [metric_values]
    plot_data = {}
    for context_length in context_lengths:
        plot_data[context_length] = {}
        for model_name in model_names:
            if (
                context_length in csv_data_by_context
                and model_name in csv_data_by_context[context_length]
            ):
                df = csv_data_by_context[context_length][model_name]
                if metric in df.columns:
                    plot_data[context_length][model_name] = df[metric].tolist()
                else:
                    plot_data[context_length][model_name] = []
            else:
                plot_data[context_length][model_name] = []

    # Create figure
    fig, ax = plt.subplots(figsize=PLOT_STYLE["figure_size"])

    # Calculate positions for grouped box plots
    width = 0.25  # Width of each box
    x_positions = np.arange(len(context_lengths))

    # Create box plots for each model with sequential styling
    for i, model_name in enumerate(model_names):
        model_data = []
        positions = []

        for j, context_length in enumerate(context_lengths):
            if (
                context_length in plot_data
                and model_name in plot_data[context_length]
                and len(plot_data[context_length][model_name]) > 0
            ):

                model_data.append(plot_data[context_length][model_name])
                positions.append(x_positions[j] + i * width)

        # Create box plot for this model following standard boxplot definition
        if model_data and positions:
            color, hatch = get_style_by_index(i)

            boxprops = dict(
                facecolor=color,
                alpha=PLOT_STYLE["alpha"],
                edgecolor=COLORS["text"],
                linewidth=1.5,
            )
            if hatch:
                boxprops["hatch"] = hatch

            ax.boxplot(
                model_data,
                positions=positions,
                widths=width * 0.8,
                patch_artist=True,
                showfliers=True,  # Show outliers (points beyond 1.5*IQR)
                whis=1.5,  # Standard whisker length (1.5 * IQR)
                boxprops=boxprops,
                medianprops=dict(
                    color=COLORS["success"], linewidth=PLOT_STYLE["line_width"]
                ),
                whiskerprops=dict(
                    color=COLORS["text"], linewidth=PLOT_STYLE["line_width"]
                ),
                capprops=dict(color=COLORS["text"], linewidth=PLOT_STYLE["line_width"]),
                flierprops=dict(
                    marker="o",
                    markerfacecolor=color,
                    markersize=4,
                    alpha=0.7,
                    markeredgecolor="none",
                ),
            )

    # Set labels
    metric_label = "Hamming Loss" if metric == "hamming_loss" else "F1 Score"
    ax.set_xlabel("Input Token Length", fontweight="bold", color=COLORS["text"])
    ax.set_ylabel(metric_label, fontweight="bold", color=COLORS["text"])

    # Set x-axis ticks and labels
    ax.set_xticks(x_positions + width)  # Center the labels
    ax.set_xticklabels(context_lengths)

    # Add legend for models with sequential colors and hatches
    legend_patches, legend_kwargs = create_legend_patches(model_names)
    ax.legend(handles=legend_patches, **legend_kwargs)

    # Clean grid styling
    ax.grid(True, alpha=PLOT_STYLE["grid_alpha"], linestyle="-", linewidth=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()

    # Save plot
    plot_path = output_dir / f"boxplot_context_length_{metric}.png"
    plt.savefig(
        plot_path, dpi=PLOT_STYLE["dpi"], bbox_inches="tight", facecolor="white"
    )
    plt.close()

    return plot_path


def main():
    args = output_options(ANALYSIS_OUTPUT_DIR / "pf_context_length_boxplot", mixed=True)
    data = {size: read_models(size, roles=True) for size in CONTEXTS}
    if args.stage != "visualization":
        rows = [
            loss_range(f"{display_model_name(name)}|{size}", data[size][name])
            for name in data[CONTEXTS[0]] for size in sorted(data)
        ]
        out = args.output_dir / "context_length_summary_latex.csv"
        pd.DataFrame(rows).to_csv(out, index=False, float_format="%.2f")
    if args.stage != "analysis":
        create_context_length_boxplot(data, args.output_dir, "hamming_loss")


if __name__ == "__main__":
    main()
