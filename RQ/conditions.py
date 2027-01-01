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
    paper: bool = False
    with_message: list[int] | None = None
    without_message: list[int] | None = None
    dry_run: bool = False
    limit: int | None = None

    def select(self, parser: argparse.ArgumentParser) -> Conditions:
        if not 0 <= self.seed < 2**63:
            parser.error("--seed must be between 0 and 2**63 - 1")
        if not (self.with_message or self.without_message):
            return PAPER if self.paper else FULL
        if self.paper:
            parser.error("choose explicit budgets or --paper")
        budgets = (self.without_message or [], self.with_message or [])
        return tuple((msg, size) for msg, size in FULL if size in budgets[msg])


def add_sweep_arguments(parser: argparse.ArgumentParser) -> None:
    _ = parser.add_argument("--seed", type=int, help="Base seed plus the zero-based row index")
    _ = parser.add_argument("--with-message", type=int, nargs="+", choices=CONTEXT_SWEEP, metavar="TOKENS")
    _ = parser.add_argument("--without-message", type=int, nargs="+", choices=CONTEXT_SWEEP, metavar="TOKENS")
    _ = parser.add_argument("--paper", action="store_true", help="All budgets with a message, only 12288 without")
    _ = parser.add_argument("--limit", type=int, help="Use only the first N test rows")
    _ = parser.add_argument("--dry-run", action="store_true", help="Show the selection without running inference")


def show_plan(model: str, seed: int, conditions: Conditions, limit: int | None) -> None:
    print(f"{model} · seed {seed} + row index · {limit if limit is not None else 'all'} rows per condition")
    for message, budget in conditions:
        print(f"  msg{int(message)}/{budget}_zs.csv")
