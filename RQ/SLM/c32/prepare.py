"""Local extraction only. Scoring keys and original provenance never enter the bundle."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from unidiff import PatchSet

from .common import (
    REPO,
    SEEDS,
    TYPES,
    Gold,
    Group,
    Hunk,
    Prompt,
    checksum,
    encode,
    load,
    read_rows,
    require,
    save,
    token,
    write_rows,
)

HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@[^\n]*(?:\n|$)", re.MULTILINE)
# Scan before export. A hit stays local for human review; never print its contents.
RULES = {
    "private_key": r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
    "credential": r"\b(?:AKIA[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{30,}|sk-(?:proj-)?[a-zA-Z0-9_-]{28,}|hf_[a-zA-Z0-9]{25,}|xox[baprs]-[\w-]{12,})\b",
    "secret_assignment": r"""(?i)\b(?:secret_access_key|api_?key|password|passwd|bearer|access_token)\s*[:=]\s*["']?[\w./+=-]{12,}""",
    "address": r"(?i)\b[\w.+%-]+@[\w.-]+\.[a-z]{2,}\b",
    "user_home": r"(?:/Users/|/home/|[A-Z]:\\Users\\)[A-Za-z0-9._-]+[/\\]",
    "url_auth": r"https?://[^/@\s:]+:[^/@\s]+@",
    "chat_delimiter": r"<\|(?:im_start|im_end|endoftext)\|>",
    "patch_header": r"(?m)^(?:diff --git |index [a-f0-9]{6,}\.\.[a-f0-9]{6,})",
}
PATTERNS = {k: re.compile(v) for k, v in RULES.items()}


def scan(user, shas):
    fields = {
        "message": user["message"],
        "paths": "\n".join(x for p in user["files"].values() for x in p),
        "body": "\n".join(x["patch"] for x in user["hunks"].values()),
    }
    issues = []
    for k, v in fields.items():
        for name, regex in PATTERNS.items():
            if regex.search(v):
                issues.append([k, name])
        if any(sha[:8] in v for sha in shas):
            issues.append([k, "source_sha"])
    return issues


def table(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest_diff(raw):
    return hashlib.sha256(raw.encode()).hexdigest()


def extract(diff):
    """Use unidiff for file boundaries and line counts; retain original header spelling."""
    parsed = PatchSet(diff)
    require(parsed, "unparseable diff")
    if any(not f for f in parsed):
        return None
    heads = list(HEADER.finditer(diff))
    require(len(heads) == sum(len(f) for f in parsed), "header count")
    out = []
    for f in parsed:
        for h in f:
            start = heads[len(out)]
            raw = start.group() + "".join(str(l) for l in h)
            require(diff.startswith(raw, start.start()), "hunk whitespace drift")
            out.append(((f.source_file, f.target_file), raw))
    return out


def source(row, pool):
    shas = json.loads(row["shas"])
    require(
        len(set(shas)) == len(shas) == int(row["concern_count"]), "SHA multiplicity"
    )
    parts = [pool[k] for k in shas]
    require(all(x["repo"] == row["repo"] for x in parts), "repo")
    require(
        [x["git_diff"] for x in parts] == json.loads(row["diff"]), "atomic diff order"
    )
    require(
        [x["annotated_type"] for x in parts] == json.loads(row["types"]), "type linkage"
    )
    require(
        ",".join(x["masked_commit_message"] for x in parts) == row["commit_message"],
        "message drift",
    )
    return parts


def exact_cohort(test, root):
    ordered = [json.loads(x["shas"]) for x in test]
    pos = {tuple(k): i for i, k in enumerate(ordered)}
    require(len(pos) == len(test) == 350, "test keys")
    predictions = []
    identities = set()
    for seed in SEEDS:
        folder = root / f"seed_{seed}"
        meta = load(folder / "run_identity.json")
        require(
            meta["seed"] == seed
            and meta["ordered_test_shas"] == ordered
            and meta["model"] == "Qwen3.6-27B-LoRA",
            "run identity",
        )
        identities.add((meta["adapter_sha256"], meta["config_sha256"]))
        found = {}
        for row in table(folder / "msg1/12288_zs.csv"):
            i = pos[tuple(json.loads(row["shas"]))]
            require(
                i not in found
                and row["with_message"].lower() == "true"
                and int(row["context_len"]) == 12288,
                "condition",
            )
            truth = set(json.loads(test[i]["types"]))
            require(
                set(json.loads(row["actual_types"])) == truth, "test label mismatch"
            )
            pred = json.loads(row["predicted_types"])
            require(
                len(pred) == len(set(pred)) > 0 and set(pred) <= set(TYPES),
                "invalid saved prediction",
            )
            require(
                row["exact_match"].lower() == str(set(pred) == truth).lower(),
                "saved exact_match mismatch",
            )
            found[i] = set(pred)
        rejected = [
            r["row_index"]
            for r in read_rows(folder / "failures.jsonl")
            if r["with_message"]
            and r["context_len"] == 12288
            and r["shas"] == ordered[r["row_index"]]
        ]
        require(
            sorted(rejected) == sorted(set(range(len(test))) - found.keys()),
            "unaccounted missing detection",
        )
        predictions.append(found)
    require(len(identities) == 1, "adapter/config mismatch")
    multi = [i for i, row in enumerate(test) if int(row["concern_count"]) > 1]
    eligible = {
        i: sorted(predictions[0][i])
        for i in multi
        if all(x.get(i) == set(json.loads(test[i]["types"])) for x in predictions)
    }
    require((len(multi), len(eligible)) == (280, 162), "cohort size")
    return eligible, identities.pop()


def transform(row, pool, i, split):
    parts = source(row, pool)
    cid = token(["c32-msg1-v1", split, i])[:16]
    entries = []
    for x in parts:
        hs = extract(x["git_diff"])
        if hs is None:
            return None
        entries.extend((path, h, x["sha"]) for path, h in hs)
    combined = [extract(d) for d in json.loads(row["diff"])]
    if any(x is None for x in combined):
        raise ValueError("inconsistent text hunk extraction")
    flat = [p for x in combined if x is not None for p in x]
    require(
        Counter(flat) == Counter((p, h) for p, h, _ in entries), "composite multiset"
    )
    require(len(set(flat)) == len(flat), "ambiguous hunk mapping")
    # A fixed per-case permutation prevents accidental dependence on the original grouping.
    rng = random.Random("c32-msg1-v1/" + cid)
    rng.shuffle(entries)
    files = {}
    hunks: dict[str, Hunk] = {}
    keys = {}
    by_file = defaultdict(set)
    by_source = defaultdict(list)
    for n, (path, patch, sha) in enumerate(entries, 1):
        fid = files.setdefault(path, f"F{len(files) + 1}")
        hid = f"H{n:03d}"
        hunks[hid] = {"file": fid, "patch": patch}
        keys[hid] = sha
        by_source[sha].append(hid)
        by_file[fid].add(sha)
    user: Prompt = {
        "message": row["commit_message"],
        "files": {v: list(k) for k, v in files.items()},
        "hunks": hunks,
    }
    require(
        Counter((tuple(user["files"][h["file"]]), h["patch"]) for h in hunks.values())
        == Counter(flat),
        "ID round trip",
    )
    groups: list[Group] = [
        {"ids": hs, "type": pool[k]["annotated_type"]} for k, hs in by_source.items()
    ]
    category = (
        "overlap"
        if any(len(v) > 1 for v in by_file.values())
        else ("file" if len(files) == len(parts) else "multi")
    )
    private: Gold = {
        "id": cid,
        "row": i,
        "repo": row["repo"],
        "map": keys,
        "truth": {"groups": groups},
        "category": category,
        "shas": json.loads(row["shas"]),
        "hunks": len(hunks),
        "files": len(files),
    }
    return user, private, scan(user, by_source)


def variations(user: Prompt, group_count: int, pred: list[str]) -> dict[str, Prompt]:
    return {
        "A": user,
        "B": {**user, "original_group_count": group_count},
        "C": {**user, "predicted_types": sorted(pred)},
    }


def choose(rows):
    """Predeclare structural examples before observing any model answers."""
    taken = set()
    result = []
    for cat, n in [("overlap", 3), ("multi", 3), ("file", 2)]:
        candidates = sorted(
            [a for a in rows if a["category"] == cat],
            key=lambda a: (a["hunks"], a["id"]),
        )
        for j in range(n):
            target = (j + 0.5) * len(candidates) / n
            ranked = sorted(
                enumerate(candidates),
                key=lambda z: (
                    bool(taken.intersection(z[1]["shas"])),
                    abs(z[0] - target),
                    z[1]["id"],
                ),
            )
            x = next(z for _, z in ranked if z["id"] not in result)
            result.append(x["id"])
            taken.update(x["shas"])
    require(len(set(result)) == 8, "case selection")
    return result


def prepare(out, root=REPO):
    data = root / "datasets/data"
    poolrows = table(data / "repo_grouped_pool.csv")
    pool = {r["sha"]: r for r in poolrows}
    require(len(pool) == len(poolrows), "pool key collision")
    test, train = [
        table(data / f"tangled_ccs_dataset_{s}.csv") for s in ["test", "train"]
    ]
    require(len(train) == 1400, "training census")
    results = root / "results/Qwen3.6-27B-LoRA"
    exact, identity = exact_cohort(test, results)
    require(
        checksum(root / "RQ/SLM/unsloth/configs/qwen3_6_27b.yml") == identity[1],
        "training config differs",
    )
    sets = []
    for rows in [test, train]:
        origins = [source(r, pool) for r in rows]
        sets.append(
            [
                {
                    r[k] if k != "git_diff" else digest_diff(r[k])
                    for group in origins
                    for r in group
                }
                for k in ("repo", "sha", "git_diff")
            ]
        )
    overlaps = [len(a & b) for a, b in zip(*sets)]
    require(overlaps == [0, 0, 0], "train/test overlap")
    tasks = []
    private = []
    training = []
    flags = []
    exclusions = []
    equal = 0
    for split, indices, rows in [
        ("test", exact, test),
        ("train", range(len(train)), train),
    ]:
        for i in indices:
            res = transform(rows[i], pool, i, split)
            if res is None:
                exclusions.append([split, i])
                continue
            u, truth, issues = res
            for field, reason in issues:
                flags.append([split, truth["id"], field, reason])
            if split == "train":
                training.append(
                    {"id": truth["id"], "user": u, "response": truth["truth"]}
                )
                continue
            private.append(truth)
            equal += int(len(exact[i]) == len(truth["shas"]))
            for arm, content in variations(u, len(truth["shas"]), exact[i]).items():
                tasks.append(
                    {"id": truth["id"], "arm": arm, "seed": 42 + i, "user": content}
                )
    counts = (
        len(tasks),
        len(private),
        sum(r["hunks"] for r in private),
        len(training),
        sum(len(r["user"]["hunks"]) for r in training),
    )
    require(counts == (444, 148, 3241, 1371, 18862), f"census mismatch {counts}")
    require(len({(r["id"], r["arm"]) for r in tasks}) == 444, "case ID collision")
    meta: dict[str, object] = {
        "tasks": counts[0],
        "cases": counts[1],
        "hunks": counts[2],
        "train": counts[3],
        "train_hunks": counts[4],
        "same_cardinality": equal,
        "categories": Counter(r["category"] for r in private),
        "selected": choose(private),
        "excluded": Counter(r[0] for r in exclusions),
        "overlaps": overlaps,
        "issues": Counter((s + "/" + k + "/" + r) for s, _, k, r in flags),
        "adapter": identity[0],
        "config": identity[1],
        "distinct_shas": len({x for r in private for x in r["shas"]}),
        "repos": len({r["repo"] for r in private}),
    }
    paths = [
        data / f
        for f in (
            "repo_grouped_pool.csv",
            "tangled_ccs_dataset_test.csv",
            "tangled_ccs_dataset_train.csv",
        )
    ]
    paths.extend(
        results / f"seed_{s}" / f
        for s in SEEDS
        for f in ("run_identity.json", "msg1/12288_zs.csv", "failures.jsonl")
    )
    meta["evidence"] = {str(p.relative_to(root)): checksum(p) for p in paths}
    secured = out / "local"
    for k, v in [("answers", private), ("training", training), ("cases", tasks)]:
        write_rows(secured / (k + ".jsonl"), v)
    save(secured / "flags.json", flags)
    save(secured / "excluded.json", exclusions)
    meta["artifacts"] = {p.name: checksum(p) for p in sorted(secured.glob("*.jsonl"))}
    save(secured / "census.json", meta)
    return meta


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    require(
        not (out / "local/census.json").exists(),
        "existing census; choose a new output root",
    )
    print(
        encode(
            {
                k: v
                for k, v in prepare(out).items()
                if k not in ("evidence", "artifacts", "selected")
            }
        )
    )
