"""Compare message-off and message-on results using the same prediction files."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import CONFIG, PROJECT_ROOT, csv_path, output_options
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

LABELS = ("Without Msg", "With Msg")


def load_data(config_path):
    # Keep the standalone JSON override for alternate input files.
    override = json.loads(config_path.read_text(encoding="utf-8")) if config_path else {}
    root = Path(override.get("project_root", PROJECT_ROOT))
    paths = override.get("models", {
        name: {f"msg{m}_path": csv_path(name, m) for m in (0, 1)}
        for name in CONFIG["models"]
    })
    return {
        ("QwenFT" if name == "Qwen (FT)" else name): {
            label: pd.read_csv(root / files[f"msg{m}_path"]) for m, label in enumerate(LABELS)
        }
        for name, files in paths.items()
    }


def write_tables(data, out):
    comparison = {"Condition": [*LABELS, "Delta"]}
    delta = {"Metric": "Delta"}
    summaries = []
    for name, frames in data.items():
        rows = [loss_range(f"{display_model_name(name)}|{label}", frames[label]) for label in LABELS]
        summaries.extend(rows)
        # RQ2 subtracts the two rounded means. Preserve this order of operations.
        without, with_msg = (row["avg"] for row in rows)
        delta[name] = without - with_msg
        comparison[name] = [without, with_msg, delta[name]]
    pd.DataFrame(comparison).to_csv(out / "msg_impact_comparison.csv", index=False, float_format="%.2f")
    pd.DataFrame([delta]).to_csv(out / "msg_impact_delta.csv", index=False, float_format="%.2f")
    pd.DataFrame(summaries).to_csv(out / "msg_impact_summary_latex.csv", index=False, float_format="%.2f")


def create_msg_impact_boxplot(csv_data: dict, output_dir: Path) -> Path:
    """Create clean box plot for hamming loss distribution by message condition and model."""
    import matplotlib.pyplot as plt

    setup_plot_style()

    if not csv_data:
        print("No CSV data found for boxplot generation")
        return None

    # Prepare data for plotting - organize by condition
    conditions = ["Without Msg", "With Msg"]
    model_names = list(csv_data.keys())

    # Create data structure: condition -> model_name -> [hamming_loss_values]
    plot_data = {}
    for condition in conditions:
        plot_data[condition] = {}
        for model_name in model_names:
            # Filter data for this specific condition
            if condition in csv_data[model_name]:
                filtered_data = csv_data[model_name][condition]
                if len(filtered_data) > 0:
                    plot_data[condition][model_name] = filtered_data[
                        "hamming_loss"
                    ].tolist()
                else:
                    plot_data[condition][model_name] = []
            else:
                plot_data[condition][model_name] = []

    # Create figure
    fig, ax = plt.subplots(figsize=PLOT_STYLE["figure_size"])

    # Calculate positions for grouped box plots
    width = 0.25  # Width of each box
    x_positions = np.arange(len(model_names))

    # Create box plots for each condition with sequential condition styling
    # Color distinguishes condition (Without/With Msg), x-axis distinguishes models
    for i, condition in enumerate(conditions):
        for j, model_name in enumerate(model_names):
            if (
                condition in plot_data
                and model_name in plot_data[condition]
                and len(plot_data[condition][model_name]) > 0
            ):
                data = [plot_data[condition][model_name]]
                pos = [x_positions[j] + i * width]
                # Sequential styling by condition index (message presence)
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
                    data,
                    positions=pos,
                    widths=width * 0.8,
                    patch_artist=True,
                    showfliers=True,
                    whis=1.5,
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
    ax.set_xlabel("Model", fontweight="bold", color=COLORS["text"])
    ax.set_ylabel("Hamming Loss", fontweight="bold", color=COLORS["text"])

    # Set x-axis ticks and labels
    ax.set_xticks(x_positions + width / 2)  # Center the labels
    ax.set_xticklabels([display_model_name(n) for n in model_names])

    # Add legend for conditions (Without/With Msg) with sequential colors and hatches
    condition_labels = ["Without Msg", "With Msg"]
    legend_patches, legend_kwargs = create_legend_patches(condition_labels, use_display_names=False)
    ax.legend(handles=legend_patches, **legend_kwargs)

    # Clean grid styling
    ax.grid(True, alpha=PLOT_STYLE["grid_alpha"], linestyle="-", linewidth=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()

    # Save plot with RQ2 naming convention
    plot_path = output_dir / "boxplot_msg_impact_hamming_loss.png"
    plt.savefig(
        plot_path, dpi=PLOT_STYLE["dpi"], bbox_inches="tight", facecolor="white"
    )
    plt.close()

    return plot_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON file with custom model paths")
    args = output_options(ANALYSIS_OUTPUT_DIR / "pf_msg_impact", parser, mixed=True)
    data = load_data(args.config)
    if args.stage != "visualization":
        write_tables(data, args.output_dir)
    if args.stage != "analysis":
        create_msg_impact_boxplot(data, args.output_dir)


if __name__ == "__main__":
    main()
