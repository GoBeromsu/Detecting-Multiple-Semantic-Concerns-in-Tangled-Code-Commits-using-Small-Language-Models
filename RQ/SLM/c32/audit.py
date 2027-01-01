"""Summarise experimental design and reuse without exposing messages or patches."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from unidiff import PatchSet

from .common import REPO, checksum, files_hash, load, read_rows, require, save
from .infer import load_tasks
from .prepare import table


def file_kind(f):
    if f.is_binary_file:
        return "binary"
    header = str(f.patch_info or "")
    if "rename from " in header:
        return "rename"
    if "copy from " in header:
        return "copy"
    if "old mode " in header and "new mode " in header:
        return "mode"
    if "new file mode " in header or "deleted file mode " in header:
        return "empty_file"
    return "other_nontext"


def exclusions(local):
    groups = defaultdict(list)
    for split, i in load(local / "excluded.json"):
        groups[split].append(i)
    out = {}
    for split, indices in groups.items():
        rows = table(REPO / "datasets/data" / f"tangled_ccs_dataset_{split}.csv")
        why = Counter()
        files = Counter()
        partial = 0
        for i in indices:
            patches = [f for raw in json.loads(rows[i]["diff"]) for f in PatchSet(raw)]
            reasons = [file_kind(f) for f in patches if not f]
            require(reasons, "unexplained exclusion")
            why["+".join(sorted(set(reasons)))] += 1
            files.update(reasons)
            partial += int(any(len(f) for f in patches))
        out[split] = {
            "cases": len(indices),
            "case_reasons": why,
            "files": files,
            "also_has_text": partial,
        }
    return out


def audit(output):
    local = output / "local"
    census = load(local / "census.json")
    for p, value in census["evidence"].items():
        require(checksum(REPO / p) == value, "original changed")
    for p, value in census["artifacts"].items():
        require(checksum(local / p) == value, "private inputs changed")
    lengths = load(local / "lengths.json")
    require(
        files_hash(output / "inference") == lengths["package"],
        "transfer candidate drift",
    )
    require(
        checksum(local / "train_masked.jsonl") == lengths["train_hash"],
        "training drift",
    )
    tasks, budgets = load_tasks(output / "inference")
    truth = {r["id"]: r for r in read_rows(local / "answers.jsonl")}
    baseline = {r["id"]: r for r in read_rows(local / "baseline.jsonl")}
    require(truth.keys() == baseline.keys(), "baseline key mismatch")
    for t in tasks:
        a = truth[t["id"]]
        require(
            t["seed"] == 42 + a["row"] and list(t["user"]["hunks"]) == list(a["map"]),
            "blind linkage",
        )
        if t["arm"] == "B":
            require(t["user"]["original_group_count"] == len(a["shas"]), "count drift")
        if t["arm"] == "C":
            require(
                t["user"]["predicted_types"]
                == sorted(g["type"] for g in a["truth"]["groups"]),
                "type hint drift",
            )
    counts = Counter(sha for a in truth.values() for sha in a["shas"])
    by_repo = Counter(a["repo"] for a in truth.values())
    subset = defaultdict(list)
    for cid, a in truth.items():
        subset[a["category"]].append(baseline[cid])

    def report(rows):
        return {
            "n": len(rows),
            "exact": sum(r["q1"] for r in rows),
            "ri": statistics.mean(r["ri"] for r in rows),
            "oversplit": sum(r["oversplit"] for r in rows),
            "overmerge": sum(r["overmerge"] for r in rows),
        }

    def describe(a):
        return {k: a[k] for k in ("id", "category", "hunks", "files")} | {
            "groups": len(a["shas"]),
            "file_q1": baseline[a["id"]]["q1"],
        }

    def unique_work():
        for cid, a in truth.items():
            if all(counts[x] == 1 for x in a["shas"]):
                yield cid

    over = [r for r in budgets if r["I"] + r["O"] > 16384]
    summary = {
        "cases": len(truth),
        "hunks": sum(a["hunks"] for a in truth.values()),
        "sources": len(counts),
        "original_occurrences": counts.total(),
        "reused_sources": sum(v > 1 for v in counts.values()),
        "max_reuse": max(counts.values()),
        "cases_sharing_an_original": len(truth) - len(list(unique_work())),
        "repo_counts": sorted(by_repo.values(), reverse=True),
        "groups": Counter(len(a["shas"]) for a in truth.values()),
        "exclusions": exclusions(local),
        "by_structure": {k: report(rows) for k, rows in subset.items()},
        "file_baseline": report(list(baseline.values())),
        "example_plan": [describe(truth[k]) for k in census["selected"]],
        "above_16384": over,
        "overlength_cases": len({r["id"] for r in over}),
        "budgets_summed": sum(r["O"] for r in budgets),
        "paired_tasks": len(tasks),
        "actual_outputs": None,
    }
    save(local / "design_audit.json", summary)
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    d = audit(p.parse_args().output)
    print(
        json.dumps(
            {k: v for k, v in d.items() if k not in ("above_16384", "example_plan")}
        )
    )
