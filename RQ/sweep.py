"""CLI selection is independent of model choice and traversal order."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeAlias, TypeGuard

BUDGETS = (12288, 8192, 4096, 2048, 1024)
ROWS = 350
Plan: TypeAlias = tuple[str, ...] | None


def cell(message: bool, budget: int) -> str:
    return f"msg{int(message)}/{budget}"


def add_options(parser: argparse.ArgumentParser) -> None:
    _ = parser.add_argument(
        "--message",
        choices=("on", "off"),
        action="append",
        help="One commit-message state. Requires explicit --context-windows.",
    )
    _ = parser.add_argument(
        "--context-windows",
        action="append",
        nargs="+",
        metavar="N",
        help=f"Numeric budgets for --message: {BUDGETS}.",
    )
    _ = parser.add_argument(
        "--plan",
        action="append",
        type=Path,
        metavar="FILE",
        help="JSON budget lists keyed by on/off, e.g. RQ/plans/paper.json. Replaces both selectors.",
    )
    _ = parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview only; no selectors means the legacy ten cells.",
    )


def _array(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _branches(pairs: list[tuple[str, object]]) -> dict[str, list[int]]:
    # object_pairs_hook sees duplicate JSON keys before a dict can overwrite them.
    result: dict[str, list[int]] = {}
    for key, values in pairs:
        if key not in ("on", "off") or key in result:
            raise ValueError("plan keys must be unique and exactly on or off")
        if not _array(values) or not values:
            raise ValueError("each branch must be a nonempty array of integer budgets")
        budgets = [n for n in values if type(n) is int and n in BUDGETS]
        if len(budgets) != len(values) or len(set(budgets)) != len(values):
            raise ValueError(f"expected distinct integers from {BUDGETS}")
        result[key] = budgets
    if not result:
        raise ValueError("empty plan")
    return result


def _load(path: Path) -> dict[str, list[int]]:
    found: list[dict[str, list[int]]] = []

    def decode(pairs: list[tuple[str, object]]) -> dict[str, list[int]]:
        data = _branches(pairs)
        found.append(data)
        return data

    def read_json(decode_text: Callable[[str], object]) -> object:
        return decode_text(path.read_text(encoding="utf-8"))

    value = read_json(json.JSONDecoder(object_pairs_hook=decode).decode)
    if len(found) != 1 or value is not found[0]:
        raise ValueError("plan must be one JSON object")
    return found[0]


def compile_plan(
    parser: argparse.ArgumentParser,
    messages: list[str] | None,
    windows: list[list[str]] | None,
    files: list[Path] | None,
) -> Plan:
    if messages is None and windows is None and files is None:
        return None
    if files is not None:
        if len(files) != 1 or messages is not None or windows is not None:
            parser.error("use one --plan OR one --message with --context-windows")
        try:
            branches = _load(files[0])
        except (OSError, ValueError, RecursionError) as exc:
            parser.error(f"invalid plan: {exc}")
    else:
        if not messages or len(messages) != 1 or not windows or len(windows) != 1:
            parser.error(
                "give --message on|off and --context-windows exactly once each"
            )
        values = windows[0]
        if (
            not values
            or len(set(values)) != len(values)
            or not set(values) <= {str(n) for n in BUDGETS}
        ):
            parser.error(f"expected distinct numeric budgets from {BUDGETS}")
        branches = {messages[0]: [int(value) for value in values]}
    return tuple(
        cell(key == "on", n)
        for key in ("off", "on")
        for n in BUDGETS
        if n in branches.get(key, ())
    )


def selected(plan: Plan, budget: int, message: bool) -> bool:
    return plan is None or cell(message, budget) in plan


def require_staging(
    parser: argparse.ArgumentParser, root: Path, *, resume: bool = False
) -> None:
    results = Path(__file__).resolve().parents[1] / "results"
    if root.resolve().is_relative_to(results.resolve()) or (
        not resume and root.exists()
    ):
        parser.error(
            "explicit selection needs a new job directory outside the repository results/ tree"
        )


def preview(cells: Sequence[str], rows: int = ROWS) -> None:
    for key in cells:
        flag, budget = key.split("/")
        print(
            f"message={'on' if flag == 'msg1' else 'off'} context={budget} -> {key}_zs.csv"
        )
    print(
        f"{len(cells)} cells x {rows} expected rows = {len(cells) * rows} planned evaluations (one run)"
    )
