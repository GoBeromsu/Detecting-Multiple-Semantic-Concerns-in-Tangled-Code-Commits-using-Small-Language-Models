import sqlite3

import pytest

from RQ.SLM.c32.budget import public_copy
from RQ.SLM.c32.common import IntegrityError, encode, read_rows, token
from RQ.SLM.c32.infer import run_tasks
from RQ.SLM.c32.ledger import Ledger, exclusive, key, outcome, recover
from RQ.SLM.c32.prepare import extract, scan, variations
from RQ.SLM.c32.score import evaluate

from .test_score import example


def fixture():
    u, g, o = example()
    u["message"] += "\nCo-authored-by: Tester <tester@example.com>"
    assert scan(u, []) == [["message", "address"]]
    p = public_copy(u)
    assert not scan(p, []) and "tester@" not in encode(p)
    assert "fix first,test second" in p["message"]
    tasks = [
        {"id": g["id"], "user": user, "arm": arm, "seed": 47}
        for arm, user in variations(p, 2, ["fix", "test"]).items()
    ]
    obs = {
        "raw": encode(g["truth"]),
        "end": "eos",
        "seconds": 0.1,
        "tokens": 5,
        "I": 64,
        "O": 10,
    }
    return u, g, o, tasks, obs


def test_resume(tmp_path):
    u, g, o, tasks, obs = fixture()
    assert (
        extract(
            "diff --git a/f b/g\nsimilarity index 100%\nrename from f\nrename to g\n"
        )
        is None
    )
    ident = {"run_id": tmp_path.name, "code": token(["code"])}
    k = key("base", tasks[0])
    receipt = tmp_path / "receipt"

    def crash():
        raise KeyboardInterrupt

    with exclusive(tmp_path), Ledger(tmp_path, ident) as db:
        with pytest.raises(BlockingIOError), exclusive(tmp_path):
            pass
        db.begin(k)
        with pytest.raises(KeyboardInterrupt):
            db.commit(outcome("base", tasks[0], obs), before=crash)
    with Ledger(tmp_path, ident) as db:
        assert list(db.records()) == []
        calls = []

        def call(item, b):
            calls.append(item["arm"])
            return dict(obs, raw="bad") if item["arm"] == "B" else obs

        def stop(**args):
            if not args["before"]:
                crash()

        budgets = [{"I": 64, "O": 10}] * 3
        with pytest.raises(KeyboardInterrupt):
            run_tasks(db, "base", tasks, budgets, call, stop)
        assert calls == ["A"] and len(list(db.records())) == 1
        with pytest.raises(IntegrityError):
            db.begin(k)
    with pytest.raises(IntegrityError), Ledger(tmp_path, dict(ident, code="other")):
        pass
    with Ledger(tmp_path, ident) as db:
        out = run_tasks(db, "base", tasks, budgets, call)
        assert calls == ["A", "B", "C"]
        assert out == run_tasks(db, "base", tasks, budgets, call)
        assert len(calls) == 3 and out[1]["status"] == "failed"
        db.receipt(receipt)
    rec, stats = recover(receipt, ident, tasks, models=("base",))
    assert (
        len(rec) == 3
        and not stats["complete"]
        and not stats["optional_training_eligible"]
    )
    assert (
        sum(e["kind"] == "interrupt" for e in read_rows(receipt / "events.jsonl")) == 1
    )
    scores = [evaluate(u, g["truth"], r["payload"], o) for r in rec]
    assert [s["q1"] for s in scores] == [True, False, True] and scores[0]["q3"]
    with (receipt / "records.jsonl").open("a") as f:
        f.write(" ")
    with pytest.raises(IntegrityError):
        recover(receipt, ident, tasks, models=("base",))
    with sqlite3.connect(tmp_path / "ledger.sqlite") as db:
        db.execute("update results set digest='tampered'")
    with pytest.raises(IntegrityError), Ledger(tmp_path, ident):
        pass


def test_engine_failure_is_not_an_outcome(tmp_path):
    _, _, _, tasks, _obs = fixture()
    ident = {"run_id": tmp_path.name, "code": "v"}

    def fault(*args):
        raise OSError("synthetic engine failure")

    export = tmp_path / "out"
    with Ledger(tmp_path, ident) as db:
        with pytest.raises(OSError):
            run_tasks(db, "base", tasks, [{"I": 64, "O": 10}] * 3, fault)
        assert db.receipt(export)["keys"] == 0
    rows, stats = recover(export, ident, tasks)
    assert (
        not rows and not stats["complete"] and not stats["optional_training_eligible"]
    )
    assert stats["incomplete"] == 1 and stats["unstarted"] == 5


def test_six_cells_must_be_present(tmp_path):
    _, _, _, three, obs = fixture()
    tasks = [dict(t, id=f"case-{i}", seed=42 + i) for i in range(148) for t in three]
    identity = {"run_id": tmp_path.name, "code": "fixture"}
    # Use logical export records here; actual crash and fsync are exercised above.
    from RQ.SLM.c32.common import checksum, save, write_rows

    records = []
    events = []
    for model in ("base", "detect"):
        for t in tasks:
            record = outcome(model, t, obs)
            records.append(record)
            for kind in ("begin", "terminal"):
                events.append(
                    {
                        "n": len(events) + 1,
                        "model": model,
                        "arm": t["arm"],
                        "id": t["id"],
                        "kind": kind,
                    }
                )
    write_rows(tmp_path / "events.jsonl", events)
    write_rows(tmp_path / "records.jsonl", records)
    save(tmp_path / "identity.json", identity)
    files = {
        f: checksum(tmp_path / f)
        for f in ("identity.json", "events.jsonl", "records.jsonl")
    }
    save(
        tmp_path / "receipt.json",
        {"run_id": identity["run_id"], "keys": len(records), "files": files},
    )
    _, status = recover(tmp_path, identity, tasks)
    assert status["complete"] and status["optional_training_eligible"]
    tasks[0] = dict(tasks[0], seed=43)
    with pytest.raises(IntegrityError):
        recover(tmp_path, identity, tasks)
