"""Offline analysis. Original signatures come from the independent atomic pool."""

from __future__ import annotations

import itertools
import re
import statistics
from collections import Counter, defaultdict
from typing import TypedDict

from unidiff import PatchSet

from .common import (
    ARMS,
    MODELS,
    REPO,
    checksum,
    load,
    read_rows,
    require,
    save,
    validate_groups,
    write_rows,
)
from .prepare import table


class Relation(TypedDict):
    ri: float | None
    split_pairs: int
    merge_pairs: int
    oversplit: bool
    overmerge: bool


class Score(Relation):
    valid: bool
    q1: bool
    q2: bool
    q3: bool
    errors: list[str]


def partition(groups, typed=False):
    return sorted((tuple(sorted(g["ids"])), g["type"] if typed else "") for g in groups)


def pairs(n):
    return n * (n - 1) // 2


def relation(gold, pred) -> Relation:
    """Rand index and the two different kinds of pairwise disagreement."""
    true = {x: i for i, g in enumerate(gold) for x in g["ids"]}
    guess = {x: i for i, g in enumerate(pred) for x in g["ids"]}
    require(true.keys() == guess.keys(), "ID mismatch")
    n = pairs(len(true))
    together = sum(
        pairs(x) for x in Counter((true[i], guess[i]) for i in true).values()
    )
    split = sum(pairs(len(g["ids"])) for g in gold) - together
    merge = sum(pairs(len(g["ids"])) for g in pred) - together
    return {
        "ri": 1 - (split + merge) / n if n else 1.0,
        "split_pairs": split,
        "merge_pairs": merge,
        "oversplit": bool(split),
        "overmerge": bool(merge),
    }


def original(raw):
    return sorted(
        (
            f.source_file,
            f.target_file,
            h.source_start,
            h.source_length,
            h.target_start,
            h.target_length,
            tuple(str(l) for l in h if l.is_added or l.is_removed),
        )
        for f in PatchSet(raw)
        for h in f
    )


def assemble(user, group):
    files = defaultdict(list)
    for hid in group["ids"]:
        h = user["hunks"][hid]
        files[tuple(user["files"][h["file"]])].append(h["patch"])

    def position(h):
        match = re.match(r"@@ -(\d+)", h)
        if match is None:
            raise ValueError("missing hunk header")
        return int(match[1])

    return "".join(
        "--- " + a + "\n+++ " + b + "\n" + "".join(sorted(hs, key=position))
        for (a, b), hs in sorted(files.items())
    )


def reconstructed(patch):
    """Parse assembled patches independently; omitted range lengths mean one."""
    header = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
    lines = iter(patch.splitlines(keepends=True))
    out = []
    src = dst = None
    for l in lines:
        if l.startswith("--- "):
            src = l[4:].rstrip("\n")
            target = next(lines)
            require(target.startswith("+++ "), "patch header")
            dst = target[4:].rstrip("\n")
            continue
        if l.startswith("\\ "):
            continue
        match = header.match(l)
        if not match or not src or not dst:
            raise ValueError("patch position")
        a, b, c, d = [int(t or "1") for t in match.groups()]
        minus, plus = b, d
        changes = []
        while minus or plus:
            s = next(lines)
            if s.startswith("\\ "):
                continue
            require(s[0] in " +-", "patch line")
            minus -= int(s[0] != "+")
            plus -= int(s[0] != "-")
            require(minus >= 0 and plus >= 0, "patch overflow")
            if s[0] in "+-":
                changes.append(s)
        out.append((src, dst, a, b, c, d, tuple(changes)))
    return sorted(out)


def evaluate(user, truth, output, originals) -> Score:
    invalid = validate_groups(output, user["hunks"])
    if invalid:
        return {
            "valid": False,
            "q1": False,
            "q2": False,
            "q3": False,
            "ri": None,
            "errors": invalid,
            "split_pairs": 0,
            "merge_pairs": 0,
            "oversplit": False,
            "overmerge": False,
        }
    gold = truth["groups"]
    pr = output["groups"]
    q1 = partition(gold) == partition(pr)
    q2 = partition(gold, True) == partition(pr, True)
    try:
        q3 = sorted(reconstructed(assemble(user, g)) for g in pr) == sorted(originals)
    except (ValueError, RuntimeError, StopIteration, TypeError):
        q3 = False
    return {
        "valid": True,
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "errors": [],
        **relation(gold, pr),
    }


def file_groups(user):
    files = defaultdict(list)
    for hid, h in user["hunks"].items():
        files[h["file"]].append(hid)
    return [{"ids": v} for v in files.values()]


def cohort(local, root=REPO):
    meta = load(local / "census.json")
    for name in ("answers.jsonl", "cases.jsonl"):
        require(
            checksum(local / name) == meta["artifacts"][name], "altered local input"
        )
    p = "datasets/data/repo_grouped_pool.csv"
    require(checksum(root / p) == meta["evidence"][p], "original pool changed")
    pool = {r["sha"]: r["git_diff"] for r in table(root / p)}
    users = {
        r["id"]: r["user"] for r in read_rows(local / "cases.jsonl") if r["arm"] == "A"
    }
    cases = {}
    for r in read_rows(local / "answers.jsonl"):
        key = r["id"]
        cases[key] = (users[key], r, [original(pool[sha]) for sha in r["shas"]])
    require(len(cases) == 148, "fixed cohort")
    return cases


def baseline(local):
    cases = cohort(local)
    rows = []
    for cid, (u, g, o) in cases.items():
        truth = g["truth"]
        oracle = evaluate(u, truth, truth, o)
        require(all(oracle[k] for k in ("valid", "q1", "q2", "q3")), f"roundtrip {cid}")
        pred = file_groups(u)
        rows.append(
            dict(
                id=cid,
                category=g["category"],
                q1=partition(pred) == partition(truth["groups"]),
                **relation(truth["groups"], pred),
            )
        )
    base = {
        "q1": sum(x["q1"] for x in rows),
        "n": len(rows),
        "ri": statistics.mean(x["ri"] for x in rows),
        "roundtrip": len(rows),
    }
    require(
        base["q1"] == 16 and round(base["ri"], 5) == 0.71449, "file baseline mismatch"
    )
    write_rows(local / "baseline.jsonl", rows)
    save(local / "baseline.json", base)
    return base


class Aggregate(TypedDict):
    n: int
    counts: dict[str, int]
    rates: dict[str, float]
    ri_n: int
    ri: float | None
    oversplit: int
    overmerge: int
    errors: Counter[str]


def aggregate(rows) -> Aggregate:
    n = len(rows)
    valid = [x for x in rows if x["valid"]]
    rates = {k: sum(r[k] for r in rows) / n for k in ("valid", "q1", "q2", "q3")}
    return {
        "n": n,
        "counts": {k: sum(r[k] for r in rows) for k in rates},
        "rates": rates,
        "ri_n": len(valid),
        "ri": statistics.mean(r["ri"] for r in valid) if valid else None,
        "oversplit": sum(r["oversplit"] for r in valid),
        "overmerge": sum(r["overmerge"] for r in valid),
        "errors": Counter(e for r in rows for e in r.get("errors", [])),
    }


def contrast(a, b):
    require(a.keys() == b.keys(), "unpaired IDs")
    both = [i for i in a if a[i]["valid"] and b[i]["valid"]]
    summary: dict[str, object] = {"n": len(a), "ri_n": len(both)}
    for k in ["q1", "q2", "q3"]:
        ds = [int(a[i][k]) - int(b[i][k]) for i in a]
        summary[k] = {
            "delta": statistics.mean(ds),
            "improved": ds.count(1),
            "worse": ds.count(-1),
        }
    for name, side in [("left", a), ("right", b)]:
        summary[name + "_ri"] = (
            statistics.mean(side[i]["ri"] for i in both) if both else None
        )
    return summary


def report(local, records, out, models=MODELS):
    cases = cohort(local)
    cells = {m + "-" + a: {} for m, a in itertools.product(models, ARMS)}
    examples = load(local / "census.json")["selected"]
    example_rows = []
    for rec in records:
        cell = rec["model"] + "-" + rec["arm"]
        cid = rec["id"]
        require(
            cid in cases and cell in cells and cid not in cells[cell],
            "unrecognized or duplicate key",
        )
        user, r, orig = cases[cid]
        data = evaluate(user, r["truth"], rec["payload"], orig)
        require(data["valid"] == (rec["status"] == "valid"), "terminal status mismatch")
        if not data["valid"]:
            data["errors"] = rec["errors"]
        cells[cell][cid] = dict(
            id=cid, cell=cell, repo=r["repo"], category=r["category"], **data
        )
        if cid in examples:
            example_rows.append(
                dict(
                    row=r["row"], hunks=r["hunks"], files=r["files"], **cells[cell][cid]
                )
            )
    require(
        all(c.keys() == cases.keys() for c in cells.values()),
        "incomplete cells cannot be scored as complete",
    )
    results = {k: aggregate(list(c.values())) for k, c in cells.items()}
    comparisons = [
        (m + "-" + x, m + "-" + y)
        for m in models
        for x, y in [("B", "A"), ("C", "B"), ("C", "A")]
    ]
    if len(models) > 1:
        comparisons.extend((m + "-A", models[0] + "-A") for m in models[1:])

    def paired(subset):
        return {a + " vs " + b: contrast(subset[a], subset[b]) for a, b in comparisons}

    repos = sorted({r["repo"] for _, r, _ in cases.values()})
    sensitivity = {}
    for repo in repos:
        sub = {
            k: {i: x for i, x in c.items() if x["repo"] != repo}
            for k, c in cells.items()
        }
        sensitivity[repo] = {
            "cells": {k: aggregate(list(c.values())) for k, c in sub.items()},
            "paired": paired(sub),
        }
    summary = {
        "cells": results,
        "contrasts": paired(cells),
        "leave_one_repo_out": sensitivity,
        "same_cardinality": load(local / "census.json")["same_cardinality"],
    }
    save(out / "summary.json", summary)
    write_rows(out / "per_case.jsonl", (v for c in cells.values() for v in c.values()))
    write_rows(out / "examples.jsonl", example_rows)
    return summary
