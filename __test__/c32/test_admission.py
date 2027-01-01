"""Stage boundaries exercised with synthetic proof files confined to pytest tmp_path."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from RQ.SLM.c32 import control
from RQ.SLM.c32.common import REPO, IntegrityError, checksum, load, save, token
from RQ.SLM.c32.infer import estimate_seconds
from RQ.SLM.c32.manifest import HOST, PROFILE, SETTINGS

IDENTITY = {"run_id": "fixture"}
INVOCATION = "a" * 32
SESSION = "b" * 32


def completed(root: Path, stage: str) -> None:
    release = {
        "session": stage,
        "run": {"stage": stage, "identity": token(IDENTITY)},
        "exit": 0,
        "ok": True,
        "reason": "completed",
        "decision": 1.0,
        "returned": 1.20,
    }
    save(root / "proof" / f"{stage}.json", release)
    save(root / f"release-{stage}.json", release)


def test_review_requires_matching_orca_alert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "outputs/c32/fixture"
    completed(root, "probe")
    save(
        root / "preflight.json",
        {
            "identity": token(IDENTITY),
            "result": {"valid": True},
            "profile": checksum(REPO / PROFILE),
            "config": checksum(REPO / SETTINGS),
        },
    )
    alert = {
        "session": SESSION,
        "run": {"stage": "test-release", "identity": token(IDENTITY)},
        "reason": "operator stop",
        "ok": True,
        "contexts": [72],
        "baseline": 97000,
        "free": 97000,
        "decision": 12.1,
        "SIGTERM": 12.2,
        "SIGKILL": 14.2,
        "returned": 14.3,
    }
    save(root / "ALERT.json", alert)
    save(root / f"release-{SESSION}.json", alert)
    save(
        root / f"signal-{SESSION}.json",
        {
            "session": SESSION,
            "stage": "test-release",
            "service": "fixture",
            "unit_invocation": INVOCATION,
            "sent_monotonic": 12.0,
            "context_pid": 72,
            "free_mib": 96000,
            "baseline": 97000,
        },
    )
    monkeypatch.setattr(control, "service_id", lambda: "fixture")

    def show(session: str, age: float) -> None:
        save(
            tmp_path / "monitor/display.json",
            {
                "state": {"run_id": root.name, "incident": session},
                "at": time.time() - age,
            },
        )

    def ack(invocation: str = INVOCATION) -> None:
        control.acknowledge(root, IDENTITY, "test-release", SESSION, invocation)

    show(SESSION, 9)
    with pytest.raises(IntegrityError, match="Orca"):
        ack()
    show("unrelated", 0)
    with pytest.raises(IntegrityError, match="Orca"):
        ack()
    show(SESSION, 0)
    with pytest.raises(IntegrityError, match="Orca"):
        ack("wrong")
    assert load(root / "ALERT.json") == alert
    assert not (root / "proof/test-release.json").exists()
    ack()
    assert load(root / "proof/test-release-alert.json") == alert
    assert not (root / "ALERT.json").exists()
    control.check_drills(root, IDENTITY, "test-sensor")
    monkeypatch.setattr(control, "service_id", lambda: "changed")
    with pytest.raises(IntegrityError, match="evidence"):
        control.check_drills(root, IDENTITY, "test-sensor")


def test_qualification_is_model_specific(tmp_path: Path) -> None:
    completed(tmp_path, "qualify-base")
    dev = [
        {
            "id": str(n),
            "free_mib": 19000,
            "tokens": 10,
            "O": 10,
            "end": "eos",
            "seconds": 2.0,
            "prefill_seconds": 1.0,
        }
        for n in range(3)
    ]
    trials = [{"I": 8, "O": 4}, {"I": 4, "O": 8}]
    proof = [
        {
            **b,
            "seconds": 4.0,
            "end": "forced_budget",
            "free_mib": 20000,
            "produced": b["O"],
        }
        for b in trials
    ]
    replay = {"automatic": False, "events": ["begin", "interrupt", "begin", "terminal"]}
    save(tmp_path / "base-replay.json", replay)
    verified = {
        "identity": token(IDENTITY),
        "session": "qualify-base",
        "development": dev,
        "stress": proof,
        "restore": replay,
    }
    plan = {**verified, "estimate": estimate_seconds(verified, trials)}
    artifact = tmp_path / "qualify-base.json"
    save(artifact, plan)
    assert (
        control.verified_qualification(tmp_path, IDENTITY, "base", trials, dev) == plan
    )
    with pytest.raises(FileNotFoundError):
        control.verified_qualification(tmp_path, IDENTITY, "detect", trials, dev)
    for invalid in (
        {"stress": proof[:1]},
        {"session": "different"},
        {"estimate": 1},
        {"development": [{**dev[0], "end": "limit"}, *dev[1:]]},
        {"development": [{**dev[0], "free_mib": 18000}, *dev[1:]]},
        {"restore": {**replay, "automatic": True}},
    ):
        save(artifact, {**plan, **invalid})
        with pytest.raises(IntegrityError):
            control.verified_qualification(tmp_path, IDENTITY, "base", trials, dev)


def test_reservation_binds_time_identity_and_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(time, "time", lambda: 100.0)
    save(
        tmp_path / "reservation.json",
        {
            "clear": True,
            "host": HOST,
            "identity": token(IDENTITY),
            "stage": "probe",
            "checked_at": 99.0,
            "valid_until": 150.0,
        },
    )
    assert control.reserve(tmp_path, IDENTITY, "probe", 50.0)
    assert not control.reserve(tmp_path, IDENTITY, "probe", 50.1)
    assert not control.reserve(tmp_path, IDENTITY, "test-release", 1)
    assert not control.reserve(tmp_path, {"run_id": "changed"}, "probe", 1)
