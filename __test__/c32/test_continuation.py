"""Exercise the single, reviewed cross-release recovery using a synthetic ledger."""

import sqlite3

import pytest

from RQ.SLM.c32.common import IntegrityError, checksum, load, save, token
from RQ.SLM.c32.continuation import event_rows
from RQ.SLM.c32.infer import run_tasks
from RQ.SLM.c32.ledger import Ledger, exclusive, key, outcome, recover, review_prior

from .test_pipeline import fixture


@pytest.fixture
def interrupted(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    code = {
        f"RQ/SLM/c32/{n}.py": n
        for n in ("generation", "contract", "common", "prepare", "budget", "score")
    }
    original = {"run_id": old.name, "code": code, "adapter": "unchanged"}
    target = dict(original, run_id=new.name, code={**code, "ledger": "changed"})
    _, _, _, tasks, obs = fixture()
    stats = [{"I": 64, "O": 10}] * 3
    with exclusive(old), Ledger(old, original) as db:
        db.begin(key("base", tasks[0]))
        db.commit(outcome("base", tasks[0], dict(obs, raw="invalid")))
        k = key("base", tasks[1])
        db.begin(k)
        db.interrupt(k, "FailOnRecompileLimitHit")
    receipt = {
        "session": "test",
        "exit": 1,
        "ok": True,
        "reason": "worker failure",
        "free": 99,
        "baseline": 99,
        "returned": 3,
        "decision": 1,
        "run": {"identity": token(original), "stage": "run-base"},
    }
    save(old / "identity.json", original)
    for f in ("ALERT.json", "release-test.json"):
        save(old / f, receipt)
    return old, new, target, tasks, stats, obs


def test_resume_cross_release(interrupted):
    old, new, target, tasks, stats, obs = interrupted
    original_digest = checksum(old / "ledger.sqlite")
    prefix = review_prior(old, target, tasks, stats)
    target["continuation"] = prefix
    calls = []

    def call(t, _):
        calls.append(t["arm"])
        return obs

    with exclusive(new), Ledger(new, target, prior=old) as db:
        assert db.verified[0]["status"] == "failed"
        assert token(event_rows(db.db)) == prefix["events_hash"]
        rows = run_tasks(db, "base", tasks, stats, call)
        db.receipt(new / "export")
    assert calls == ["B", "C"] and len(rows) == 3
    assert recover(new / "export", target, tasks, models=("base",))[0] == rows
    assert checksum(old / "ledger.sqlite") == original_digest
    with (
        pytest.raises(IntegrityError, match="fresh target"),
        Ledger(new, target, prior=old),
    ):
        pass
    with Ledger(new, target) as db, db.db:
        db.db.execute("UPDATE events SET stamp=0 WHERE n=1")
    with pytest.raises(IntegrityError, match="prior rows"), Ledger(new, target):
        pass


def test_prior_drift_refused(interrupted):
    old, new, target, tasks, stats, _ = interrupted
    target["continuation"] = review_prior(old, target, tasks, stats)
    with pytest.raises(IntegrityError, match="experiment differs"):
        review_prior(old, dict(target, adapter="other"), tasks, stats)
    with pytest.raises(IntegrityError, match="measurement code differs"):
        review_prior(
            old,
            dict(target, code={**target["code"], "RQ/SLM/c32/contract.py": "other"}),
            tasks,
            stats,
        )
    with pytest.raises(IntegrityError, match="budget drift"):
        changed = [{"I": 64, "O": 11}] * 3
        review_prior(old, target, tasks, changed)
    with pytest.raises(IntegrityError, match="attempt order"):
        review_prior(old, target, tasks[::-1], stats)
    alert = load(old / "ALERT.json")
    save(old / "ALERT.json", dict(alert, ok=False))
    with pytest.raises(IntegrityError, match="unverified prior release"):
        review_prior(old, target, tasks, stats)
    save(old / "ALERT.json", alert)
    with sqlite3.connect(old / "ledger.sqlite") as db:
        db.execute("UPDATE events SET stamp=0 WHERE n=1")
    with (
        pytest.raises(IntegrityError, match="unreviewed"),
        exclusive(new),
        Ledger(new, target, prior=old),
    ):
        pass
