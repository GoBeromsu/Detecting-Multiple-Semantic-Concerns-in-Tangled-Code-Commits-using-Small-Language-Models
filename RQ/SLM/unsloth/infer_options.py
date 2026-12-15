"""Typed, GPU-free command-line options for Transformers evaluation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from RQ.sweep import Plan, add_options, compile_plan, require_staging
from RQ.SLM.unsloth.results import CONTEXT_SWEEP, MESSAGE_CONDITIONS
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
    plan: Plan = None
    dry_run: bool = False


@dataclass(frozen=True, slots=True)
class VerifyOptions:
    run_directory: Path
    plan: Plan = None


@runtime_checkable
class ParsedArguments(Protocol):
    message: list[str] | None
    context_windows: list[list[str]] | None
    plan: list[Path] | None
    dry_run: bool
    config: Path
    adapter: Path | None
    base: bool
    data_source: DatasetSource
    resume: bool
    verify_only: bool
    output: Path
    run_directory: Path | None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Evaluate Qwen3.6 base or PEFT adapter via Transformers")
    add_options(parser)
    _ = parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    _ = parser.add_argument("--adapter", type=Path)
    _ = parser.add_argument(
        "--base",
        action="store_true",
        help="evaluate the unadapted base model; mutually exclusive with --adapter",
    )
    _ = parser.add_argument("--data-source", "--data", choices=("local", "hub"), default="local")
    _ = parser.add_argument("--resume", action="store_true")
    _ = parser.add_argument("--run-directory", type=Path)
    _ = parser.add_argument("--verify-only", action="store_true")
    _ = parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help="results root, or the complete run directory with --verify-only",
    )
    return parser


def parse_command(arguments: Sequence[str] | None = None) -> EvaluationOptions | VerifyOptions:
    """Parse CLI input into immutable evaluation or verification options."""
    parser = _parser()
    parsed = parser.parse_args(arguments)
    if not isinstance(parsed, ParsedArguments):
        raise InferenceRunError("argparse did not return the configured option shape")
    plan = compile_plan(parser, parsed.message, parsed.context_windows, parsed.plan)
    if parsed.verify_only:
        if parsed.dry_run or parsed.resume or parsed.run_directory is not None or parsed.base or parsed.adapter is not None:
            parser.error("--verify-only takes --output and optional selection flags, not execution flags")
        return VerifyOptions(run_directory=parsed.output, plan=plan)
    # Require an explicit mode: a mistyped --adapter path must never degrade into a base run.
    if (parsed.adapter is not None) == parsed.base:
        raise InferenceRunError("exactly one of --adapter or --base is required unless --verify-only is used")
    if parsed.resume and parsed.run_directory is None:
        parser.error("--resume requires --run-directory")
    if parsed.run_directory is not None and not parsed.resume:
        parser.error("--run-directory requires --resume")
    if parsed.resume and parsed.dry_run:
        parser.error("--dry-run describes a fresh run, not a resume")
    if plan is not None and not parsed.dry_run:
        if parsed.run_directory is None:
            require_staging(parser, parsed.output)
        else:
            require_staging(parser, parsed.run_directory, resume=True)
            if parsed.output != DEFAULT_RESULTS_ROOT and parsed.output.resolve() != parsed.run_directory.resolve().parent.parent:
                parser.error("--output does not match the job root of --run-directory")
    return EvaluationOptions(
        plan=plan,
        dry_run=parsed.dry_run,
        config_path=parsed.config,
        adapter_path=parsed.adapter,
        data_source=parsed.data_source,
        data_dir=LOCAL_DATA_DIR,
        contexts=tuple(CONTEXT_SWEEP),
        message_conditions=MESSAGE_CONDITIONS,
        seed=42,
        temperature=0.3,
        max_new_tokens=MAX_NEW_TOKENS,
        limit=None,
        resume=parsed.resume,
        output_root=parsed.output,
        run_directory=parsed.run_directory,
    )
