"""Negative admissions, live-proof binding and post-transfer accounting."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

from RQ.SLM.c32 import control
from RQ.SLM.c32.budget import public_copy
from RQ.SLM.c32.common import IntegrityError, save, token
from RQ.SLM.c32.infer import cell_stats
from RQ.SLM.c32.manifest import ACTIONS
from RQ.SLM.c32.recover import validate_budgets
from RQ.SLM.c32.telemetry import TCPState


@pytest.mark.parametrize(
    "state", [TCPState(0, 0, 0), TCPState(1, 1, 0), TCPState(1, 0, 1)]
)
def test_reject_before_cuda(tmp_path, monkeypatch, state):
    monkeypatch.setattr(control, "sockets", lambda: state)
    monkeypatch.setattr(
        control, "supervise", lambda *a, **kw: pytest.fail("worker launch")
    )
    with pytest.raises(IntegrityError, match="Ollama TCP"):
        control.run(tmp_path, "probe", {"stages": list(ACTIONS)})


def test_reject_unproven_or_late_tcp(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "service_id", lambda: "stable")
    signal = {
        "stage": "test-tcp",
        "session": "x",
        "unit_invocation": "x" * 32,
        "own_tcp": True,
        "context_pid": 99,
        "baseline": 97000,
        "free_mib": 96500,
        "sent_monotonic": 4.0,
        "service": "stable",
    }
    save(tmp_path / "signal-x.json", signal)
    alert = {
        "reason": "TCP connection",
        "session": "x",
        "contexts": [99],
        "baseline": 97000,
        "free": 97000,
        "decision": 4.5,
        "SIGTERM": 4.6,
    }
    detail = {
        "session": "x",
        "signal": signal,
        "alert_received": True,
        "ssh_independent": True,
    }
    control.check_signal(tmp_path, "test-tcp", alert, detail)
    for bad in (
        {"free": 96999},
        {"contexts": []},
        {"decision": 6.01, "SIGTERM": 6.05},
        {"reason": "other GPU context"},
    ):
        with pytest.raises(IntegrityError):
            control.check_signal(tmp_path, "test-tcp", dict(alert, **bad), detail)
    for bad in (
        {"alert_received": False},
        {"ssh_independent": False},
        {"signal": dict(signal, own_tcp=False)},
    ):
        with pytest.raises(IntegrityError):
            control.check_signal(tmp_path, "test-tcp", alert, dict(detail, **bad))


def test_recovery_budget_and_panel():
    t = {"id": "opaque", "arm": "B"}
    r = dict(
        **t,
        model="base",
        I=12,
        O=13,
        tokens=13,
        task_hash=token(t),
        seconds=1,
        peak_mib=800,
        status="failed",
        errors=["token_limit", "missing"],
    )
    validate_budgets([r], [t], [{"I": 12, "O": 13}])
    with pytest.raises(IntegrityError):
        validate_budgets([r], [t], [{"I": 12, "O": 14}])
    s = cell_stats([r])["Base B"]
    assert s["n"] == s["limit"] == s["fail"] == s["missing"] == 1 and s["valid"] == 0


def test_mask_removes_byline_without_altering_structure():
    p = public_copy(
        {
            "message": "change",
            "files": {"f": ["a/f", "b/f"]},
            "hunks": {
                "x": {
                    "file": "f",
                    "patch": "@@ -1 +1 @@\n-Author: Name <a@example.org>\n+abc\n",
                }
            },
        }
    )
    h = p["hunks"]["x"]["patch"]
    assert "example.org" not in h and "Name" not in h and h.endswith("\n+abc\n")


def test_development_replay(tmp_path):
    from RQ.SLM.c32.infer import check_restore, estimate_seconds

    task = {"id": "dev", "arm": "A", "user": {"hunks": {"h": {}}}, "seed": 42}
    obs = {
        "raw": '{"groups":[{"ids":["h"],"type":"docs"}]}',
        "tokens": 15,
        "end": "eos",
    }
    b = {"I": 100, "O": 32}
    for label, reply in (("identical", obs), ("changed", dict(obs, raw="{}"))):
        result = check_restore(tmp_path / label, "base", task, b, obs, reply)
        assert (
            result["same_output"] == (label == "identical")
            and result["automatic"] is False
        )
        assert result["events"] == ["begin", "interrupt", "begin", "terminal"]
    proof = {
        "development": [{"seconds": 7.0, "prefill_seconds": 2.0, "tokens": 10}],
        "stress": [{"seconds": 3.0, "produced": 10}],
    }
    assert estimate_seconds(proof, [b]) == 300 + 1.25 * (2 + 0.5 * 32)


def test_checkpoint_next_step(tmp_path):
    # Use real CPU torch in a clean process, independent of the repository mocks.
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            sys.executable,
            "-IB",
            "-c",
            "import sys,runpy;sys.path.insert(0,sys.argv[1]);runpy.run_path(sys.argv[2])['_resume'](sys.argv[3])",
            str(root),
            str(Path(__file__).resolve()),
            str(tmp_path),
        ],
        check=True,
        timeout=75,
        cwd=root,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1"),
    )


def _resume(folder):
    import torch
    from safetensors.torch import load_file, save_file

    from RQ.SLM.c32.train import STEPS, publish_checkpoint, verify_checkpoint

    def make():
        model = torch.nn.Linear(2, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
        sched = torch.optim.lr_scheduler.LinearLR(opt, total_iters=STEPS)
        return model, opt, sched

    def step(m, o, s):
        o.zero_grad()
        m(torch.rand(2, 2)).square().sum().backward()
        o.step()
        s.step()

    def same(a, b):
        if isinstance(a, Mapping):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if torch.is_tensor(a):
            return torch.equal(a, b)
        return a == b

    torch.manual_seed(42)
    root = Path(folder)
    epoch = STEPS // 5
    path = root / "staging" / f"checkpoint-{epoch}"
    path.mkdir(parents=True)
    one = make()
    for _ in range(epoch):
        step(*one)
    m, o, s = one
    save_file(m.state_dict(), str(path / "adapter_model.safetensors"))
    save(path / "adapter_config.json", {"fixture": True})
    save(path / "trainer_state.json", {"global_step": epoch, "max_steps": STEPS})
    torch.save(o.state_dict(), path / "optimizer.pt")
    torch.save(s.state_dict(), path / "scheduler.pt")
    torch.save(torch.get_rng_state(), path / "rng_state.pth")
    cp = publish_checkpoint(path, root, {"fixture": True}, epoch)
    step(*one)
    rng = torch.get_rng_state()
    verify_checkpoint(cp, {"fixture": True})
    two = make()
    m2, o2, s2 = two
    m2.load_state_dict(load_file(str(cp / "adapter_model.safetensors")))
    o2.load_state_dict(torch.load(cp / "optimizer.pt", weights_only=True))
    s2.load_state_dict(torch.load(cp / "scheduler.pt", weights_only=True))
    torch.set_rng_state(torch.load(cp / "rng_state.pth", weights_only=True))
    step(*two)
    assert same(m.state_dict(), m2.state_dict()) and same(
        o.state_dict(), o2.state_dict()
    )
    assert same(s.state_dict(), s2.state_dict()) and torch.equal(
        rng, torch.get_rng_state()
    )


def test_remaining_includes_only_unfinished_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from RQ.SLM.c32.common import write_rows
    from RQ.SLM.c32.ledger import Ledger, key, outcome

    from .test_pipeline import fixture

    _, _, _, variants, observation = fixture()
    tasks = [dict(t, id=f"case-{i}", seed=42 + i) for i in range(148) for t in variants]
    budgets = [{"I": observation["I"], "O": observation["O"]} for _ in tasks]
    identity = {"run_id": tmp_path.name}
    write_rows(tmp_path / "inference/dev.jsonl", [])
    with Ledger(tmp_path, identity) as ledger:
        for t in tasks[:20]:
            ledger.begin(key("base", t))
            ledger.commit(outcome("base", t, observation))
        interrupted = key("base", tasks[20])
        ledger.begin(interrupted)
        ledger.interrupt(interrupted, "engine")

    monkeypatch.setattr(control, "check_drills", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(control, "verified_qualification", lambda *_: {})
    monkeypatch.setattr(control, "estimate_seconds", lambda _proof, rows: len(rows))
    assert control.remaining(tmp_path, identity, tasks, budgets, "run-base") == (
        868,
        True,
    )
    with pytest.raises(IntegrityError, match="detection stage order"):
        control.remaining(tmp_path, identity, tasks, budgets, "run-detect")
    budgets[0]["O"] = 0
    with pytest.raises(IntegrityError, match="ledger/input mismatch"):
        control.remaining(tmp_path, identity, tasks, budgets, "run-base")
