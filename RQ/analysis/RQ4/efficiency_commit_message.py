"""Inference time by commit message."""

from pathlib import Path

import pandas as pd

from ..plot_utils import (
    COLORS,
    PLOT_STYLE,
    boxplot_style,
    get_color_palette,
    get_hatch_palette,
    setup_plot_style,
)
from .utils import (
    add_correlation_text,
    load_inputs,
    pearson_correlation,
    save_correlation,
)


def calculate_group_stats(df: pd.DataFrame) -> dict:
    """Calculate statistics for with/without message groups."""
    with_msg = df[df["with_message"]]["inference_time"]
    without_msg = df[~df["with_message"]]["inference_time"]

    return {
        "with_message": {"count": len(with_msg), "mean": round(float(with_msg.mean()), 4)},
        "without_message": {"count": len(without_msg), "mean": round(float(without_msg.mean()), 4)},
        "mean_difference": round(float(with_msg.mean() - without_msg.mean()), 4),
    }


def create_boxplot(df: pd.DataFrame, output_dir: Path) -> Path:
    """Create box plot showing inference time distribution by commit message presence."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    setup_plot_style()

    fig, ax = plt.subplots(figsize=PLOT_STYLE["figure_size"])

    # Prepare data and styling
    without_msg_data = df[~df["with_message"]]["inference_time"]
    with_msg_data = df[df["with_message"]]["inference_time"]
    box_data = [without_msg_data, with_msg_data]
    labels = ["Without Message", "With Message"]
    colors = get_color_palette(2)
    hatches = get_hatch_palette(2)

    # Create box plot
    positions = [0, 1]
    box_plot = ax.boxplot(box_data, positions=positions, **boxplot_style(widths=0.4))

    # Apply colorblind-friendly styling to each box
    for patch, flier, color, hatch in zip(
        box_plot["boxes"], box_plot["fliers"], colors, hatches
    ):
        patch.set_facecolor(color)
        patch.set_edgecolor(COLORS["text"])
        patch.set_linewidth(1.5)
        if hatch:
            patch.set_hatch(hatch)
        flier.set_markerfacecolor(color)

    # Configure axes
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.5, 1.5)
    ax.set_xlabel("Commit Message Presence", fontweight="bold", color=COLORS["text"])
    ax.set_ylabel("Inference Time (seconds)", fontweight="bold", color=COLORS["text"])

    # Add correlation statistics
    correlation, p_value = pearson_correlation(
        df.assign(with_message_int=df["with_message"].astype(int)), "with_message_int"
    )
    add_correlation_text(ax, correlation, p_value, len(df))

    # Build legend
    legend_elements = [
        Patch(
            facecolor=colors[i],
            alpha=PLOT_STYLE["alpha"],
            edgecolor=COLORS["text"],
            linewidth=1.5,
            hatch=hatches[i] or None,
            label=labels[i],
        )
        for i in range(len(labels))
    ]
    legend_elements.append(
        Line2D([0], [0], color=COLORS["success"], linewidth=PLOT_STYLE["line_width"], label="Median")
    )
    ax.legend(handles=legend_elements, loc="upper right", framealpha=0.9)

    plt.tight_layout()

    output_path = output_dir / "boxplot_commit_message_inference_time.png"
    plt.savefig(output_path, dpi=PLOT_STYLE["dpi"], bbox_inches="tight", facecolor="white")
    plt.close()

    return output_path


def main() -> None:
    args, df, outliers = load_inputs("ef_commit_message", ["with_message", "inference_time"])
    if args.stage != "analysis":
        create_boxplot(df, args.output_dir)
    if args.stage != "visualization":
        numeric = df.assign(with_message_int=df["with_message"].astype(int))
        save_correlation(
            args, numeric, outliers, "with_message_int", "commit_message",
            "efficiency_commit_message_summary.json", {"group_comparison": calculate_group_stats(df)},
        )


if __name__ == "__main__":
    main()
