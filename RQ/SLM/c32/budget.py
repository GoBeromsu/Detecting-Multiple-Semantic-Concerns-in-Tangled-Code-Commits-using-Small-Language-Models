"""CPU preparation. Originals, mappings, audit and training remain local."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

from .common import (
    REPO,
    Prompt,
    checksum,
    encode,
    files_hash,
    load,
    read_rows,
    require,
    save,
    write_rows,
)
from .contract import CONFIG, SCHEMA, SYSTEM, frontier, measure, training_pair
from .prepare import PATTERNS, scan, table

SIGN = re.compile(
    r"(?i)((?:co-authored|signed-off|reviewed|reported|tested|acked)-by:\s*)[^<\n]*<[^<>\n]*@[^<>\n]*>"
)
HOMES = PATTERNS["user_home"]
BYLINE = re.compile(
    r"(?im)^([ +\-][ \t]*(?:[#/*]+[ \t]*)?(?:author|committer|maintainer|contributor)[ \t]*[:=][ \t]+)([^\W\d_][\w.'-]*(?:[ \t]+[^\W\d_][\w.'-]*)+)[ \t]*$"
)
CREDIT = re.compile(
    r"(?im)^([ +\-][ \t]*(?:[#/*]+[ \t]*)?copyright[ \t]+(?:\(c\)|©)[ \t]+[\d, \-]+)[^\n]*$"
)
HANDLE = re.compile(r"(?<![\w./])@[\w-]{2,}")
SHA_FRAGMENT = re.compile(r"(?i)\b([a-f0-9]{8})[a-f0-9]{0,32}\b")


def check_sources(user, source_prefixes):
    found = {part.lower() for part in SHA_FRAGMENT.findall(encode(user))}
    require(not found & source_prefixes, "source hash fragment in transfer candidate")


def mask(text, is_message=False):
    if is_message:
        text = SIGN.sub(r"\1[contributor]", text)
        text = HANDLE.sub("[handle]", text)
    else:
        text = BYLINE.sub(r"\1[contributor]", text)
        text = CREDIT.sub(r"\1[attribution]", text)
    if PATTERNS["address"].search(text):
        result = []
        for line in text.splitlines(keepends=True):
            if PATTERNS["address"].search(line):
                require(not is_message, "unexpected contact in message")
                # Remove the full attribution on comment/credit lines, not just the address.
                if "<" in line or re.search(r"copyright|author", line, re.IGNORECASE):
                    line = (
                        line[:1]
                        + re.findall(r"^[ \t]*", line[1:])[0]
                        + "[attribution]"
                        + ("\n" if line.endswith("\n") else "")
                    )
                else:
                    line = PATTERNS["address"].sub("[email]", line)
            result.append(line)
        text = "".join(result)
    text = HOMES.sub("[home]/", text)
    text = PATTERNS["secret_assignment"].sub(
        lambda m: re.split("[:=]", m.group())[0] + "=[redacted]", text
    )
    return text


def public_copy(user: Prompt) -> Prompt:
    result: Prompt = {
        **user,
        "message": mask(user["message"], True),
        "files": {k: [mask(p) for p in v] for k, v in user["files"].items()},
        "hunks": {
            k: {"file": v["file"], "patch": mask(v["patch"])}
            for k, v in user["hunks"].items()
        },
    }
    require(list(result["hunks"]) == list(user["hunks"]), "ID drift")
    for k, h in result["hunks"].items():
        raw = user["hunks"][k]["patch"]
        require(
            [l[:1] for l in h["patch"].split("\n")] == [l[:1] for l in raw.split("\n")],
            "line structure drift",
        )
    require(not scan(result, []), "sensitive marker remains in derived input")
    return result


def build(output, tokenizer):
    from transformers import AutoTokenizer, __version__

    require(__version__ == "5.5.0", "tokenizer runtime mismatch")
    local = output / "local"
    require(not (output / "identity.json").exists(), "frozen run")
    meta = load(local / "census.json")
    source_prefixes = {
        r["sha"][:8].lower()
        for r in table(REPO / "datasets/data/repo_grouped_pool.csv")
    }
    for f, expected in meta["artifacts"].items():
        require(checksum(local / f) == expected, "input drift")
    t = AutoTokenizer.from_pretrained(
        str(tokenizer), local_files_only=True, trust_remote_code=False
    )
    require(
        t.pad_token_id is not None and t.pad_token_id != t.eos_token_id,
        "pad/eos mismatch",
    )
    limit = load(tokenizer / "config.json")["text_config"]["max_position_embeddings"]
    require(limit == 262144, "model revision drift")
    tasks = []
    measures = []
    first = {}
    changed = Counter()
    shas = {r["id"]: r["shas"] for r in read_rows(local / "answers.jsonl")}
    for task in read_rows(local / "cases.jsonl"):
        u = public_copy(task["user"])
        check_sources(u, source_prefixes)
        require(not scan(u, shas[task["id"]]), "source marker in prompt")
        fixed = {k: u[k] for k in ("message", "files", "hunks")}
        require(fixed == first.setdefault(task["id"], fixed), "cross-arm mismatch")
        if task["arm"] == "A":
            for k, v in fixed.items():
                changed[k] += int(v != task["user"][k])
        x = dict(task, user=u)
        tasks.append(x)
        m = measure(t, x)
        require(m["I"] + m["O"] <= limit, "model context overrun")
        measures.append(m)
    require(len(tasks) == 444 and len(first) == 148, "missing input")
    # Separate training-only dev candidates. Never score them on the test cohort.
    train_lengths = []
    train = []
    dev_candidates = []
    train_changed = 0
    for r in read_rows(local / "training.jsonl"):
        u = public_copy(r["user"])
        check_sources(u, source_prefixes)
        train_changed += int(r["user"] != u)
        seq, offset = training_pair(t, u, r["response"])
        train_lengths.append(len(seq))
        train.append(dict(r, user=u))
        d = {"id": r["id"], "arm": "A", "user": u, "seed": 42}
        dev_candidates.append((d, offset, len(u["hunks"])))
    require(len(train_lengths) == 1371, "train census")
    candidates = sorted(dev_candidates, key=lambda x: (x[1], x[0]["id"]))
    dev = list(
        {
            x[0]["id"]: x[0]
            for x in (
                candidates[len(candidates) // 2],
                candidates[-1],
                max(candidates, key=lambda x: x[2]),
            )
        }.values()
    )
    require(not set(first) & {r["id"] for r in dev}, "dev ID overlap")
    bundle = output / "inference"
    write_rows(bundle / "cases.jsonl", tasks)
    write_rows(bundle / "dev.jsonl", dev)
    save(bundle / "budgets.json", measures)
    save(
        bundle / "contract.json", {"system": SYSTEM, "schema": SCHEMA, "config": CONFIG}
    )
    write_rows(local / "train_masked.jsonl", train)
    maxsum = max(r["I"] + r["O"] for r in measures)
    summary = {
        "max_input": max(r["I"] for r in measures),
        "max_output": max(r["O"] for r in measures),
        "max_sum": maxsum,
        "over_16384": sum(r["I"] + r["O"] > 16384 for r in measures),
        "model_limit": limit,
        "frontier": frontier(measures),
        "train_max": max(train_lengths),
        "train_over": sum(v > 16384 for v in train_lengths),
        "redacted": changed,
        "train_masked": train_changed,
        "dev": [measure(t, r) for r in dev],
        "tokenizer": files_hash(tokenizer),
        "package": files_hash(bundle),
        "train_hash": checksum(local / "train_masked.jsonl"),
    }
    save(local / "lengths.json", summary)
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("tokenizer", type=Path)
    a = p.parse_args()
    m = build(a.output, a.tokenizer)
    print(
        json.dumps(
            {
                k: v
                for k, v in m.items()
                if k not in ("tokenizer", "package", "dev", "train_hash")
            }
        )
    )
