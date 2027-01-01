"""Typed, GPU-free command-line options for Transformers evaluation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from RQ.conditions import FULL, PAPER, Conditions, SweepArguments, add_sweep_arguments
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
    contexts: tuple[int, ...]
    message_conditions: tuple[bool, ...]
    seed: int
    temperature: float
    max_new_tokens: int
    limit: int | None
    resume: bool
    output_root: Path
    run_directory: Path | None
    paper: bool = False
    selection: Conditions = ()
    dry_run: bool = False

    @property
    def conditions(self) -> Conditions:
        if self.selection:
            return self.selection
        return tuple(
            (msg, size) for msg in self.message_conditions for size in self.contexts
            if not self.paper or (msg, size) in PAPER
        )


@dataclass(frozen=True, slots=True)
class VerifyOptions:
    run_directory: Path
    paper: bool = False
    selection: Conditions = ()


class ParsedArguments(SweepArguments):
    config: Path = DEFAULT_CONFIG_PATH
    adapter: Path | None = None
    base: bool = False
    data_source: DatasetSource = "local"
    resume: bool = False
    verify: Path | None = None
    verify_only: bool = False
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
    add_sweep_arguments(parser)
    _ = parser.add_argument("--verify", type=Path, metavar="DIR", help="Check saved predictions on CPU")
    _ = parser.add_argument("--resume", action="store_true")
    _ = parser.add_argument("--run-directory", type=Path)
    _ = parser.add_argument("--verify-only", action="store_true")
    _ = parser.add_argument(
        "--output",
        type=Path,
        help="results root, or the complete run directory with --verify-only",
    )
    return parser


def parse_command(arguments: Sequence[str] | None = None) -> EvaluationOptions | VerifyOptions:
    """Parse CLI input into immutable evaluation or verification options."""
    parser = _parser()
    parsed = ParsedArguments()
    _ = parser.parse_args(arguments, namespace=parsed)
    conditions = parsed.select(parser)
    paper = conditions == PAPER
    selection = () if paper or conditions == FULL else conditions
    if parsed.verify is not None or parsed.verify_only:
        return VerifyOptions(parsed.verify or parsed.output, paper, selection)
    # Require an explicit mode: a mistyped --adapter path must never degrade into a base run.
    if (parsed.adapter is not None) == parsed.base:
        raise InferenceRunError("exactly one of --adapter or --base is required unless --verify-only is used")
    if parsed.resume and parsed.run_directory is None:
        parser.error("--resume requires --run-directory")
    if parsed.limit is not None and parsed.limit <= 0:
        parser.error("--limit must be positive")
    return EvaluationOptions(
        config_path=parsed.config,
        adapter_path=parsed.adapter,
        data_source=parsed.data_source,
        data_dir=LOCAL_DATA_DIR,
        contexts=tuple(dict.fromkeys(size for _, size in conditions)),
        message_conditions=tuple(dict.fromkeys(msg for msg, _ in conditions)),
        seed=parsed.seed,
        temperature=0.3,
        max_new_tokens=MAX_NEW_TOKENS,
        limit=parsed.limit,
        paper=paper,
        selection=selection,
        dry_run=parsed.dry_run,
        resume=parsed.resume,
        output_root=parsed.output,
        run_directory=parsed.run_directory,
    )
