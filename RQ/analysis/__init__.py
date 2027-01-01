"""Inputs and output options shared by the RQ modules."""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from .plot_utils import COLORS, PLOT_STYLE, setup_plot_style
from .stats_utils import detect_outliers_iqr, vargha_delaney_a

__all__ = [
    "PROJECT_ROOT", "ANALYSIS_OUTPUT_BASE", "CONFIG_PATH", "CONFIG", "CONTEXTS", "STAGES",
    "vargha_delaney_a", "detect_outliers_iqr", "COLORS", "PLOT_STYLE", "setup_plot_style",
    "csv_path", "read_models", "output_options",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_OUTPUT_BASE = PROJECT_ROOT / "results" / "analysis"
CONFIG_PATH = Path(__file__).with_name("config.yaml")
CONFIG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
CONTEXTS = CONFIG["common"]["context_lengths"]
STAGES = ("analysis", "visualization", "both")


def csv_path(model: str, msg: int = 1, context: int | None = None) -> Path:
    """Keep paths relative for the RQ4 JSON input lists."""
    common = CONFIG["common"]
    budget = common["default_context"] if context is None else context
    return Path(CONFIG["models"][model]["base_path"]) / common["csv_pattern"].format(msg=msg, context=budget)


def read_models(context: int | None = None, *, roles: bool = False) -> dict[str, pd.DataFrame]:
    return {
        spec["role"] if roles else model: pd.read_csv(PROJECT_ROOT / csv_path(model, context=context))
        for model, spec in CONFIG["models"].items()
    }


def output_options(default_dir: Path, parser=None, *, mixed=False):
    parser = parser or argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=default_dir)
    parser.add_argument("--use-config", action="store_true", help=argparse.SUPPRESS)
    if mixed:
        parser.add_argument("--stage", choices=STAGES, default="both")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args
