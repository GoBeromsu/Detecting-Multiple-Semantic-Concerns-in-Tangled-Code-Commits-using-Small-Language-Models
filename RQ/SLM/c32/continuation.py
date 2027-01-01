"""Bind a manually reviewed, immutable attempt history to a successor release."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, TypedDict

from .common import checksum, encode, load, require, token


class Prefix(TypedDict):
    run: str
    identity: str
    release: str
    database: str
    n: int
    events: int
    rows_hash: str
    events_hash: str


def event_rows(db: sqlite3.Connection) -> list[dict[str, Any]]:
    columns = ("n", "time", "model", "arm", "id", "kind", "reason")
    return [
        dict(zip(columns, r, strict=True))
        for r in db.execute("select * from events order by n")
    ]


def inspect_prior(source: Path, target: dict[str, Any]):
    """Read an inactive run only. Old qualification and guard approvals never carry."""
    prior = load(source / "identity.json")
    exclude = {"run_id", "code", "continuation"}
    require(
        prior["run_id"] != target["run_id"]
        and "continuation" not in prior
        and {k: v for k, v in prior.items() if k not in exclude}
        == {k: v for k, v in target.items() if k not in exclude},
        "prior experiment differs",
    )
    for path in (
        "generation.py",
        "contract.py",
        "common.py",
        "prepare.py",
        "budget.py",
        "score.py",
    ):
        name = "RQ/SLM/c32/" + path
        require(
            prior["code"][name] == target["code"][name],
            "prior measurement code differs",
        )
    alert = load(source / "ALERT.json")
    require(
        alert["ok"] is True
        and alert["exit"] == 1
        and alert["reason"] == "worker failure"
        and alert["run"] == {"identity": token(prior), "stage": "run-base"}
        and alert["free"] >= alert["baseline"]
        and 0 <= alert["returned"] - alert["decision"] <= 10
        and alert == load(source / f"release-{alert['session']}.json")
        and not (source / "BLOCKED").exists(),
        "unverified prior release",
    )
    file = source / "ledger.sqlite"
    require(not any(source.glob("ledger.sqlite-*")), "prior database is live")
    digest = checksum(file)
    with closing(sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        require(
            db.execute("pragma integrity_check").fetchall() == [("ok",)]
            and db.execute("select body from metadata").fetchall()
            == [(encode(prior),)],
            "invalid prior ledger",
        )
        results = db.execute("select * from results order by rowid").fetchall()
        events = event_rows(db)
    rows = [json.loads(x[4]) for x in results]
    require(
        checksum(file) == digest
        and 0 < len(rows) < 444
        and len(events) == 2 * (len(rows) + 1)
        and events[-1]["kind"] == "interrupt"
        and events[-1]["reason"] == "FailOnRecompileLimitHit",
        "invalid compiler interruption",
    )
    for old, row in zip(results, rows, strict=True):
        require(
            old[:4] == (prior["run_id"], "base", row["arm"], row["id"])
            and row["model"] == "base"
            and token(row) == old[5],
            "prior record drift",
        )
    prefix = Prefix(
        run=prior["run_id"],
        identity=token(prior),
        release=token(alert),
        database=digest,
        n=len(rows),
        events=len(events),
        rows_hash=token(rows),
        events_hash=token(events),
    )
    return prefix, results, events


def import_prior(
    db: sqlite3.Connection, source: Path, identity: dict[str, Any]
) -> None:
    prefix, results, events = inspect_prior(source, identity)
    require(identity["continuation"] == prefix, "unreviewed prior ledger")
    # The enclosing transaction is for a brand new ledger. Keep the original bodies,
    # timestamps, result digests, and interrupted attempt under the new composite key.
    db.executemany(
        "insert into events values(?,?,?,?,?,?,?)", (tuple(e.values()) for e in events)
    )
    db.executemany(
        "insert into results values(?,?,?,?,?,?)",
        ((identity["run_id"], *r[1:]) for r in results),
    )


def verify_prior(
    prefix: Prefix, rows: list[dict[str, Any]], events: list[dict[str, Any]]
) -> None:
    require(
        token(rows[: prefix["n"]]) == prefix["rows_hash"]
        and token(events[: prefix["events"]]) == prefix["events_hash"],
        "prior rows or events changed",
    )
