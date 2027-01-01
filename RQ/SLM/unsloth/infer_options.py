"""Typed, GPU-free command-line options for Transformers evaluation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from RQ.conditions import CONTEXT_SWEEP, PAPER, Conditions, SweepArguments, add_sweep_arguments
from RQ.SLM.unsloth.data import DatasetSource, LOCAL_DATA_DIR
from RQ.SLM.unsloth.generation import MAX_NEW_TOKENS


DEFAULT_CONFIG_PATH = Path("RQ/SLM/unsloth/configs/qwen3_6_27b.yml")
DEFAULT_RESULTS_ROOT = Path("results")


@dataclass(frozen=True, slots=True)
class InferenceRunError(Exception):
    reason: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", (self.reason,))


@dataclass(frozen=True, slots=True)
class EvaluationOptions:
    config_path: Path
    adapter_path: Path | None
    data_source: DatasetSource
    data_dir: Path
    conditions: Conditions
    seed: int
    temperature: float
    max_new_tokens: int
    limit: int | None
    resume: bool
    output_root: Path
    run_directory: Path | None
    dry_run: bool = False

    @property
    def paper(self) -> bool:
        """Keep the seed directory and identity used by the six-condition runs."""
        return self.conditions == PAPER


class ParsedArguments(SweepArguments):
    config: Path = DEFAULT_CONFIG_PATH
    adapter: Path | None = None
    base: bool = False
    data_source: DatasetSource = "local"
    resume: bool = False
    output: Path = DEFAULT_RESULTS_ROOT
    run_directory: Path | None = None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3.6 base or PEFT adapter via Transformers")
    _ = parser.add_argument("--config", type=Path)
    _ = parser.add_argument("--adapter", type=Path)
    _ = parser.add_argument(
        "--base",
        action="store_true",
        help="evaluate the unadapted base model; mutually exclusive with --adapter",
    )
    _ = parser.add_argument("--data-source", "--data", choices=("local", "hub"))
    add_sweep_arguments(parser, choices=CONTEXT_SWEEP)
    _ = parser.add_argument("--resume", action="store_true")
    _ = parser.add_argument("--run-directory", type=Path)
    _ = parser.add_argument("--output", type=Path, help="Results root")
    return parser


def parse_command(arguments: Sequence[str] | None = None) -> EvaluationOptions:
    parser = _parser()
    parsed = ParsedArguments()
    _ = parser.parse_args(arguments, namespace=parsed)
    conditions = parsed.select(parser)
    # Require an explicit mode: a mistyped --adapter path must never degrade into a base run.
    if (parsed.adapter is not None) == parsed.base:
        raise InferenceRunError("exactly one of --adapter or --base is required")
    if parsed.resume and parsed.run_directory is None:
        parser.error("--resume requires --run-directory")
    if parsed.limit is not None and parsed.limit <= 0:
        parser.error("--limit must be positive")
    return EvaluationOptions(
        config_path=parsed.config,
        adapter_path=parsed.adapter,
        data_source=parsed.data_source,
        data_dir=LOCAL_DATA_DIR,
        conditions=conditions,
        seed=parsed.seed,
        temperature=0.3,
        max_new_tokens=MAX_NEW_TOKENS,
        limit=parsed.limit,
        dry_run=parsed.dry_run,
        resume=parsed.resume,
        output_root=parsed.output,
        run_directory=parsed.run_directory,
    )
