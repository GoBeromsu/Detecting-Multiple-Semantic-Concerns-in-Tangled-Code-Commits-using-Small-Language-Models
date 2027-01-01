#!/usr/bin/env python3
"""
Hamming Loss Box Plot Analysis
Generates box plots showing hamming loss distribution by concern count and model.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import output_options, read_models
from ..plot_utils import (
    COLORS,
    PLOT_STYLE,
    create_legend_patches,
    get_style_by_index,
    setup_plot_style,
)
from . import ANALYSIS_OUTPUT_DIR


def create_hamming_loss_boxplot(
    csv_data: dict[str, pd.DataFrame], output_dir: Path
) -> Path:
    """Create clean box plot for hamming loss distribution by concern count and model."""
    setup_plot_style()

    if not csv_data:
        print("No CSV data found for boxplot generation")
        return None

    # Prepare data for plotting - organize by concern count
    concern_counts = [1, 2, 3, 4, 5]
    model_names = list(csv_data.keys())

    # Create data structure: concern_count -> model_name -> [hamming_loss_values]
    plot_data = {}
    for concern_count in concern_counts:
        plot_data[concern_count] = {}
        for model_name in model_names:
            # Filter data for this specific concern count
            filtered_data = csv_data[model_name][
                csv_data[model_name]["concern_count"] == concern_count
            ]
            if len(filtered_data) > 0:
                plot_data[concern_count][model_name] = filtered_data[
                    "hamming_loss"
                ].tolist()
            else:
                plot_data[concern_count][model_name] = []

    # Create figure
    fig, ax = plt.subplots(figsize=PLOT_STYLE["figure_size"])

    # Calculate positions for grouped box plots
    width = 0.25  # Width of each box
    x_positions = np.arange(len(concern_counts))

    # Create box plots for each model with sequential styling
    for i, model_name in enumerate(model_names):
        model_data = []
        positions = []

        for j, concern_count in enumerate(concern_counts):
            if (
                concern_count in plot_data
                and model_name in plot_data[concern_count]
                and len(plot_data[concern_count][model_name]) > 0
            ):

                model_data.append(plot_data[concern_count][model_name])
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
    ax.set_xlabel("Concern Count", fontweight="bold", color=COLORS["text"])
    ax.set_ylabel("Hamming Loss", fontweight="bold", color=COLORS["text"])

    # Set x-axis ticks and labels
    ax.set_xticks(x_positions + width)  # Center the labels
    ax.set_xticklabels(concern_counts)

    # Add legend for models with sequential colors and hatches
    legend_patches, legend_kwargs = create_legend_patches(model_names)
    ax.legend(handles=legend_patches, **legend_kwargs)

    # Clean grid styling
    ax.grid(True, alpha=PLOT_STYLE["grid_alpha"], linestyle="-", linewidth=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()

    # Save plot with RQ2 naming convention
    plot_path = output_dir / "boxplot_concern_count_hamming_loss.png"
    plt.savefig(
        plot_path, dpi=PLOT_STYLE["dpi"], bbox_inches="tight", facecolor="white"
    )
    plt.close()

    return plot_path


def main():
    out = output_options(ANALYSIS_OUTPUT_DIR / "pf_concern_count_boxplot").output_dir
    create_hamming_loss_boxplot(read_models(roles=True), out)


if __name__ == "__main__":
    main()
