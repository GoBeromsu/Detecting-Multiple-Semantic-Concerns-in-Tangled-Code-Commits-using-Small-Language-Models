"""One writer. Journal attempts separately from atomic, immutable outcomes."""

from __future__ import annotations

import fcntl
import itertools
import json
import sqlite3
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypedDict

from .common import (
    ARMS,
    MODELS,
    checksum,
    encode,
    parse_output,
    read_rows,
    require,
    save,
    token,
    write_rows,
)
from .continuation import Prefix, event_rows, import_prior, inspect_prior, verify_prior


@contextmanager
def exclusive(root):
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (root / "writer.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def key(model, r):
    return model, r["arm"], r["id"]


def verify(record):
    payload, errors = parse_output(
        record["raw"], record["ids"], record["end"] == "limit"
    )
    require(
        record["end"] in ("limit", "eos")
        and 0 < record["tokens"] <= record["O"]
        and record["I"] > 0
        and record["seconds"] >= 0
        and (record["end"] == "eos" or record["tokens"] == record["O"]),
        "bad stop",
    )
    require(
        record["payload"] == payload
        and record["errors"] == errors
        and record["status"] == ("failed" if errors else "valid"),
        "invalid outcome",
    )


def outcome(model, task, obs):
    ids = list(task["user"]["hunks"])
    data, errors = parse_output(obs["raw"], ids, obs["end"] == "limit")
    result = dict(
        obs,
        model=model,
        arm=task["arm"],
        id=task["id"],
        ids=ids,
        seed=task["seed"],
        task_hash=token(task),
        status="failed" if errors else "valid",
        payload=data,
        errors=errors,
    )
    verify(result)
    return result


def review_prior(
    source: Path,
    target: dict[str, Any],
    tasks: list[dict[str, Any]],
    budgets: Sequence[Mapping[str, object]],
) -> Prefix:
    """Check every historical attempt against the frozen input order, including the interruption."""
    prefix, results, events = inspect_prior(source, target)
    for index, (begin, end) in enumerate(zip(events[::2], events[1::2], strict=True)):
        task, b = tasks[index], budgets[index]
        k = key("base", task)
        require(
            begin["n"] == 2 * index + 1
            and end["n"] == begin["n"] + 1
            and begin["kind"] == "begin"
            and k == key(begin["model"], begin) == key(end["model"], end),
            "prior attempt order",
        )
        if index == prefix["n"]:
            break
        r = json.loads(results[index][4])
        verify(r)
        require(
            k == key(r["model"], r)
            and end["kind"] == "terminal"
            and r["status"] == end["reason"]
            and r["task_hash"] == token(task)
            and r["ids"] == list(task["user"]["hunks"])
            and r["seed"] == task["seed"]
            and (r["I"], r["O"]) == (b["I"], b["O"]),
            "prior task or budget drift",
        )
    return prefix


class Ledger:
    def __init__(self, root, identity, *, prior=None):
        self.root = root
        self.identity = identity
        self.run = identity["run_id"]
        require(self.run == root.name, "run path drift")
        if prior is not None:
            require(
                "continuation" in identity and not (root / "ledger.sqlite").exists(),
                "fresh target required",
            )
        self.db = sqlite3.connect(root / "ledger.sqlite", timeout=3)
        try:
            self.db.execute("pragma synchronous=FULL")
            self.db.execute("pragma fullfsync=ON")
            self.db.execute("pragma foreign_keys=ON")
            self.db.executescript("""
            CREATE TABLE IF NOT EXISTS metadata (singleton INTEGER PRIMARY KEY CHECK(singleton=1), body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events (n INTEGER PRIMARY KEY, stamp REAL NOT NULL, model TEXT, arm TEXT, sample TEXT, kind TEXT NOT NULL, reason TEXT);
            CREATE TABLE IF NOT EXISTS results (run_id TEXT, model TEXT, arm TEXT, sample TEXT, body TEXT NOT NULL, digest TEXT NOT NULL,
                PRIMARY KEY(run_id,model,arm,sample));
            """)
            with self.db:
                self.db.execute(
                    "insert or ignore into metadata values(1,?)", (encode(identity),)
                )
                if prior is not None:
                    import_prior(self.db, prior, identity)
            require(
                self.db.execute("select body from metadata").fetchone()[0]
                == encode(identity),
                "identity drift",
            )
            require(
                self.db.execute("pragma integrity_check").fetchall() == [("ok",)],
                "sqlite integrity failure",
            )
            self.verified = list(self.records())
            if "continuation" in identity:
                verify_prior(
                    identity["continuation"], self.verified, event_rows(self.db)
                )
            committed = {
                tuple(r)
                for r in self.db.execute(
                    "select model,arm,sample from events where kind='terminal'"
                )
            }
            require(
                committed == {key(r["model"], r) for r in self.verified},
                "missing terminal or commit event",
            )
        except BaseException:
            self.db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.db.close()

    def records(self):
        for run, m, a, i, body, digest in self.db.execute(
            "SELECT * FROM results ORDER BY rowid"
        ):
            r = json.loads(body)
            require(
                run == self.run
                and token(r) == digest
                and (m, a, i) == key(m, r)
                and r["model"] == m,
                "corrupt result",
            )
            verify(r)
            yield r

    def event(self, k, kind, reason=None):
        self.db.execute(
            "insert into events(stamp,model,arm,sample,kind,reason) values(?,?,?,?,?,?)",
            (time.time(), *k, kind, reason),
        )

    def interrupt(self, k, reason):
        with self.db:
            last = self.db.execute(
                "select kind from events where model=? and arm=? and sample=? order by n desc limit 1",
                k,
            ).fetchone()
            if last == ("begin",):
                self.event(k, "interrupt", reason)

    def begin(self, k):
        with self.db:
            exists = self.db.execute(
                "SELECT 1 FROM results WHERE run_id=? AND model=? AND arm=? AND sample=?",
                (self.run, *k),
            ).fetchone()
            require(not exists, "terminal keys cannot be retried")
            row = self.db.execute(
                "select kind from events where model=? and arm=? and sample=? order by n desc limit 1",
                k,
            ).fetchone()
            if row and row[0] == "begin":
                self.event(k, "interrupt", "uncommitted attempt on recovery")
            self.event(k, "begin")

    def commit(self, record, before=None):
        verify(record)
        k = key(record["model"], record)
        with self.db:
            require(
                self.db.execute(
                    "select kind from events where model=? and arm=? and sample=? order by n desc limit 1",
                    k,
                ).fetchone()
                == ("begin",),
                "no live attempt",
            )
            self.db.execute(
                "insert into results values(?,?,?,?,?,?)",
                (self.run, *k, encode(record), token(record)),
            )
            self.event(k, "terminal", record["status"])
            if before:
                before()

    def receipt(self, folder):
        rows = list(self.records())
        events = event_rows(self.db)
        write_rows(folder / "records.jsonl", rows)
        write_rows(folder / "events.jsonl", events)
        save(folder / "identity.json", self.identity)
        paths = ["records.jsonl", "events.jsonl", "identity.json"]
        receipt = {
            "run_id": self.run,
            "keys": len(rows),
            "files": {p: checksum(folder / p) for p in paths},
        }
        save(folder / "receipt.json", receipt)
        return receipt


class Completion(TypedDict):
    recovered: int
    cells: dict[str, int]
    incomplete: int
    unstarted: int
    complete: bool
    optional_training_eligible: bool


def recover(folder, identity, tasks, models=MODELS):
    from .common import load

    receipt = load(folder / "receipt.json")
    require(
        set(receipt["files"]) == {"records.jsonl", "events.jsonl", "identity.json"},
        "receipt files",
    )
    for name, digest in receipt["files"].items():
        require(checksum(folder / name) == digest, "recovery hash mismatch")
    require(
        load(folder / "identity.json") == identity
        and receipt["run_id"] == identity["run_id"],
        "wrong run",
    )
    require(
        isinstance(tasks, (list, tuple)) and all(r["arm"] in ARMS for r in tasks),
        "invalid tasks",
    )
    expected = {key(m, r): r for m, r in itertools.product(models, tasks)}
    require(len(expected) == len(models) * len(tasks), "duplicate expected key")
    records = list(read_rows(folder / "records.jsonl"))
    require(receipt["keys"] == len(records), "receipt count mismatch")
    seen = set()
    states = {}
    events = list(read_rows(folder / "events.jsonl"))
    if "continuation" in identity:
        verify_prior(identity["continuation"], records, events)
    for n, e in enumerate(events, 1):
        require(
            e["n"] == n and e["kind"] in ("begin", "interrupt", "terminal"),
            "attempt ledger discontinuity",
        )
        k = key(e["model"], e)
        require(k in expected and states.get(k) != "terminal", "event order")
        if e["kind"] in ("terminal", "interrupt"):
            require(states.get(k) == "begin", "unpaired terminal")
        else:
            require(states.get(k) in (None, "interrupt"), "duplicate begin")
        states[k] = e["kind"]
    for r in records:
        k = key(r["model"], r)
        require(k in expected and k not in seen, "duplicate or unexpected key")
        task = expected[k]
        require(
            token(task) == r["task_hash"]
            and r["ids"] == list(task["user"]["hunks"])
            and r["seed"] == task["seed"],
            "task drift",
        )
        verify(r)
        seen.add(k)
    require(seen == {k for k, v in states.items() if v == "terminal"}, "event mismatch")
    require(
        set(models) and all(m in ("base", "detect", "group") for m in models),
        "unknown model",
    )
    cells = {
        m + "-" + a: sum(k[:2] == (m, a) for k in seen) for m in models for a in ARMS
    }
    missing = set(expected) - seen
    completion: Completion = {
        "recovered": len(records),
        "cells": cells,
        "incomplete": len(missing & states.keys()),
        "unstarted": len(missing - states.keys()),
        "complete": bool(not missing and all(n == 148 for n in cells.values())),
        "optional_training_eligible": bool(
            tuple(models) == MODELS
            and not missing
            and len(seen) == 888
            and all(n == 148 for n in cells.values())
        ),
    }
    save(folder / "recovery.json", completion)
    return records, completion
