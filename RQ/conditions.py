"""Message and token-budget selection shared by the two inference CLIs."""

import argparse
from itertools import product

CONTEXT_SWEEP = [12288, 8192, 4096, 2048, 1024]
MESSAGE_CONDITIONS = (False, True)
Conditions = tuple[tuple[bool, int], ...]
FULL = tuple(product(MESSAGE_CONDITIONS, CONTEXT_SWEEP))
PAPER = tuple((msg, size) for msg, size in FULL if msg or size == 12288)


class SweepArguments(argparse.Namespace):
    seed: int = 42
    commit_message: list[str] | None = None
    token_budget: list[list[int]] | None = None
    dry_run: bool = False
    limit: int | None = None

    def select(self, parser: argparse.ArgumentParser) -> Conditions:
        if not 0 <= self.seed < 2**63:
            parser.error("--seed must be between 0 and 2**63 - 1")
        budgets = self.token_budget or [CONTEXT_SWEEP]
        messages = self.commit_message
        if len(budgets) != (len(messages) if messages else 1):
            parser.error("repeat --commit-message and --token-budget together")
        if not messages:
            return tuple(product(MESSAGE_CONDITIONS, dict.fromkeys(budgets[0])))
        cells = {
            (message == "yes", size)
            for message, sizes in zip(messages, budgets, strict=True)
            for size in sizes
        }
        return tuple(sorted(cells, key=lambda cell: (cell[0], -cell[1])))


def add_sweep_arguments(parser: argparse.ArgumentParser, *, choices: list[int] | None = None) -> None:
    _ = parser.add_argument("--seed", type=int, help="Base seed plus the zero-based row index")
    _ = parser.add_argument(
        "--commit-message", choices=("yes", "no"), action="append",
        help="Include the commit message (default: both). Repeat with --token-budget for different budgets.",
    )
    _ = parser.add_argument(
        "--token-budget", type=int, nargs="+", action="append", choices=choices, metavar="N",
        help="Input tokens per condition (default: 12288 8192 4096 2048 1024)",
    )
    _ = parser.add_argument("--limit", type=int, help="Use only the first N test rows")
    _ = parser.add_argument("--dry-run", action="store_true", help="Show the selection without running inference")


def show_plan(model: str, seed: int, conditions: Conditions, limit: int | None) -> None:
    print(f"{model} · seed {seed} + row index · {limit if limit is not None else 'all'} rows per condition")
    for message, budget in conditions:
        print(f"  commit message {'yes' if message else 'no'} · {budget} tokens · msg{int(message)}/{budget}_zs.csv")
