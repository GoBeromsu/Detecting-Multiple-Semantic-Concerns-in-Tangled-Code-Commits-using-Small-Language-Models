"""Manually bounded stage sequences. No training, upload, service change or automatic restart."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .common import (
    MODELS,
    REPO,
    IntegrityError,
    checksum,
    load,
    read_rows,
    require,
    save,
    token,
)
from .contract import verify_stress
from .guard import COMPUTE_END, gpu, service_id
from .infer import estimate_seconds, load_tasks, pulse
from .ledger import Ledger, exclusive, key
from .manifest import (
    ACTIONS,
    DETECTION,
    HOST,
    MODEL,
    PROFILE,
    SETTINGS,
    bind_weights,
    verify_environment,
)
from .supervisor import LiveWindow, child_exec, member, notify, supervise
from .telemetry import socket_watch, sockets


def check_release(root, ident, stage, completed=True):
    path = root / "proof" / f"{stage}.json"
    data = load(path)
    expected = {"stage": stage, "identity": token(ident)}
    require(
        data["run"] == expected
        and data["ok"] is True
        and 0 <= data["returned"] - data["decision"] <= 10,
        "invalid release proof",
    )
    require(
        data == load(root / f"release-{data['session']}.json"),
        "release receipt mismatch",
    )
    if completed:
        require(
            data.get("exit") == 0 and data["reason"] == "completed",
            "failed release stage",
        )
    return data


DRILLS = ("test-release", "test-sensor", "test-tcp")


def check_signal(root: Path, stage: str, release, detail) -> None:
    """Validate the recorded trigger against the independent supervisor receipt."""
    signal = load(root / f"signal-{release['session']}.json")
    require(
        stage in DRILLS
        and signal["stage"] == stage
        and signal["session"] == release["session"] == detail["session"]
        and signal == detail["signal"]
        and len(signal["unit_invocation"]) == 32
        and signal["context_pid"] in release["contexts"]
        and signal["free_mib"]
        < signal["baseline"]
        == release["baseline"]
        <= release["free"]
        and signal["service"] == service_id()
        and detail["ssh_independent"] is True
        and detail["alert_received"] is True
        and 0 <= release["decision"] - signal["sent_monotonic"] <= 2
        and 0 <= release["SIGTERM"] - release["decision"] <= 2,
        "drill evidence missing",
    )
    if stage == "test-release":
        require(
            release["reason"] == "operator stop"
            and release["SIGKILL"] >= release["SIGTERM"] + 2,
            "forced stop unproven",
        )
    elif stage == "test-sensor":
        require(release["reason"] == "sensor heartbeat lost", "sensor loss unproven")
    else:
        require(
            release["reason"] in ("TCP socket event", "TCP connection")
            and signal["own_tcp"] is True,
            "own loopback TCP proof missing",
        )


def check_drills(root: Path, ident, before: str | None = None) -> None:
    check_release(root, ident, "probe")
    proof = load(root / "preflight.json")
    require(
        proof["identity"] == token(ident)
        and proof["result"]["valid"]
        and proof["config"] == checksum(REPO / SETTINGS)
        and proof["profile"] == checksum(REPO / PROFILE),
        "preflight required",
    )
    for stage in DRILLS:
        if stage == before:
            return
        release = check_release(root, ident, stage, False)
        check_signal(
            root, stage, release, load(root / "proof" / f"{stage}-observed.json")
        )


def acknowledge(root: Path, ident, stage: str, session: str, invocation: str) -> None:
    """Manual after reconnect. No general alert acknowledgement or automatic restart."""
    require(
        stage in DRILLS and session.isalnum() and len(session) == 32,
        "drill session required",
    )
    with exclusive(root.parent / "equipment"):
        require(
            not (root / "BLOCKED").exists() and not (root / "STOP").exists(),
            "operator review required",
        )
        check_drills(root, ident, stage)
        alert = root / "ALERT.json"
        release = load(alert)
        signal = load(root / f"signal-{session}.json")
        display = load(root.parents[2] / "monitor/display.json")
        require(
            release == load(root / f"release-{session}.json")
            and release["session"] == session
            and release["ok"] is True
            and 0 <= release["returned"] - release["decision"] <= 10
            and release["run"] == {"stage": stage, "identity": token(ident)}
            and signal["unit_invocation"] == invocation
            and display["state"].get("incident") == session
            and display["state"].get("run_id") == root.name
            and 0 <= time.time() - display["at"] < 8,
            "independent release and Orca alert required",
        )
        detail = {
            "session": session,
            "signal": signal,
            "alert_received": True,
            "ssh_independent": True,
            "observed_at": display["at"],
            "reviewed_at": time.time(),
        }
        check_signal(root, stage, release, detail)
        require(not (root / "proof" / f"{stage}.json").exists(), "existing drill")
        save(root / "proof" / f"{stage}-observed.json", detail)
        save(root / "proof" / f"{stage}.json", release)
        save(root / "latest-release.json", release)
        alert.rename(root / "proof" / f"{stage}-alert.json")


def verified_qualification(root, identity, name, stats, dev):
    release = check_release(root, identity, "qualify-" + name)
    p = load(root / f"qualify-{name}.json")
    require(
        p["identity"] == token(identity) and p["session"] == release["session"],
        "qualification identity drift",
    )
    require(
        len(p["development"]) == 3
        and [r["id"] for r in p["development"]] == [r["id"] for r in dev],
        "development coverage",
    )
    require(
        all(
            r["free_mib"] > 18000
            and r["seconds"] > 0
            and r["end"] == "eos"
            and 0 < r["tokens"] <= r["O"]
            for r in p["development"]
        ),
        "development proof incomplete",
    )
    require(
        p["restore"] == load(root / f"{name}-replay.json")
        and p["restore"]["events"] == ["begin", "interrupt", "begin", "terminal"]
        and p["restore"]["automatic"] is False,
        "unverified development restart",
    )
    verify_stress(stats, p["stress"])
    require(all(r["seconds"] > 0 for r in p["stress"]), "unmeasured stress")
    require(p["estimate"] == estimate_seconds(p, stats), "estimate drift")
    return p


def remaining(root, identity, tasks, stats, stage):
    if stage == "probe":
        return 120, False
    check_drills(root, identity, before=stage)
    if stage in DRILLS:
        return 120, False
    if stage.startswith("qualify-"):
        if stage == "qualify-detect":
            verified_qualification(
                root,
                identity,
                "base",
                stats,
                list(read_rows(root / "inference/dev.jsonl")),
            )
        return 7200, False
    dev = list(read_rows(root / "inference/dev.jsonl"))
    proofs = {m: verified_qualification(root, identity, m, stats, dev) for m in MODELS}
    expected = {key(m, t): (t, b) for m in MODELS for t, b in zip(tasks, stats)}
    require((root / "ledger.sqlite").is_file(), "missing qualification ledger")
    with exclusive(root), Ledger(root, identity) as db:
        done = {key(r["model"], r): r for r in db.verified}
        started = (
            db.db.execute(
                "select count(*) from events where model=? and kind='begin'",
                (stage.split("-")[-1],),
            ).fetchone()[0]
            > 0
        )
    require(done.keys() <= expected.keys(), "unexpected ledger key")
    for k, r in done.items():
        t, b = expected[k]
        require(
            token(t) == r["task_hash"] and (r["I"], r["O"]) == (b["I"], b["O"]),
            "ledger/input mismatch",
        )
    rest = {
        m: [
            b
            for task_key, (_, b) in expected.items()
            if task_key[0] == m and task_key not in done
        ]
        for m in MODELS
    }
    if stage == "run-base":
        require(rest["base"] and len(rest["detect"]) == 444, "base stage order")
    elif stage == "run-detect":
        require(not rest["base"] and rest["detect"], "detection stage order")
        check_release(root, identity, "run-base")
    else:
        raise ValueError("unknown stage")
    total = sum(estimate_seconds(proofs[m], rest[m]) for m in MODELS if rest[m])
    return total, started


def reserve(root, ident, stage, total):
    review = load(root / "reservation.json")
    return bool(
        review.get("clear") is True
        and review["identity"] == token(ident)
        and stage in review.get("stages", [review["stage"]])
        and review["host"] == HOST
        and review["checked_at"] <= time.time()
        and time.time() + total <= min(review["valid_until"], COMPUTE_END)
    )


def probe_worker(root, identity):
    """The torch capability call may create a CUDA context. Isolate it in a supervised child."""
    from RQ.SLM.unsloth import preflight, probe
    from RQ.SLM.unsloth._types import PreflightInputs
    from RQ.SLM.unsloth.config import load_config, load_host_profile

    require(not gpu()[0], "busy before capability check")
    raw = subprocess.check_output(
        [
            sys.executable,
            "-Bs",
            "-c",
            "from RQ.SLM.unsloth.probe import _collect_torch; import json; print(json.dumps(_collect_torch()))",
        ],
        cwd=REPO,
        text=True,
        timeout=40,
    )
    cuda, bf16 = json.loads(raw)
    until = time.monotonic() + 10
    while gpu()[0] and time.monotonic() < until:
        time.sleep(0.1)
    require(not gpu()[0], "capability context still resident")
    gpu_facts = probe._collect_gpu()
    facts = probe.CapturedFacts(
        platform.node(),
        gpu_facts,
        *probe._collect_memory(),
        shutil.disk_usage("/").free,
        shutil.disk_usage(Path.home()).free,
        probe._collect_process_names(),
        (),
        cuda,
        bf16,
    )
    document = probe.build_probe_document(facts)
    cached = sum(p.stat().st_size for p in MODEL.glob("*.safetensors"))
    inputs = PreflightInputs(
        load_config(REPO / SETTINGS),
        load_host_profile(REPO / PROFILE),
        preflight._parse_probe(document),
        cached,
    )
    result = preflight.validate_preflight(inputs)
    save(
        root / "preflight.json",
        {
            "identity": token(identity),
            "probe": document,
            "result": result.as_json(),
            "profile": checksum(REPO / PROFILE),
            "config": checksum(REPO / SETTINGS),
        },
    )


def safety_worker(root, stage):
    # Only an owned context. No traffic generator or access to other users' requests.
    import signal

    import torch

    marker = torch.zeros((1024,), device="cuda:0")
    torch.cuda.synchronize()
    require(os.getpid() in gpu()[0], "no visible GPU context")
    if stage == "test-release":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    pulse(root, stage, context_visible=True)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        require(marker.is_cuda, "lost context")
        time.sleep(0.1)
    raise TimeoutError("no verified drill signal in test window")


def invoke(root, stage, ident):
    run = {"stage": stage, "identity": token(ident)}
    child_exec(int(os.environ["C32_PARENT_PID"]))
    arm = load(root / "armed.json")
    require(
        arm["run"] == run
        and arm["parent"] == os.getppid()
        and 0 <= time.monotonic() - arm["started"] < 3
        and member(os.getpid(), os.getpid(), arm["session"])
        and os.environ.get("HF_HUB_OFFLINE") == "1",
        "supervised worker required",
    )
    require(verify_environment(root, ident, root / "inference"), "identity mismatch")
    if stage == "probe":
        return probe_worker(root, ident)
    if stage.startswith("test-"):
        return safety_worker(root, stage)
    from .infer import worker

    worker(
        root,
        root / "inference",
        ident,
        stage,
        DETECTION if stage.endswith("-detect") else None,
    )


def sequence(first: str, last: str | None = None) -> tuple[str, ...]:
    """Keep the approved order and isolate tests that necessarily break the sensor stream."""
    start = ACTIONS.index(first)
    end = ACTIONS.index(last or first)
    require(start <= end, "invalid stage order")
    stages = ACTIONS[start : end + 1]
    require(
        not set(stages[:-1]).intersection({"test-sensor", "test-tcp"}),
        "fresh observation required after a forced interruption",
    )
    return stages


def reservation_clear(root: Path) -> bool:
    return (
        not (root.parents[2] / "STOP").exists()
        and not any(
            Path(name).exists()
            for name in ("/run/slurm", "/etc/slurm", "/etc/pbs.conf")
        )
        and not any(
            shutil.which(tool)
            for tool in ("squeue", "scontrol", "qstat", "condor_q", "bjobs")
        )
    )


def run(root, stage, ident, line: LiveWindow | None = None):
    require(stage in ACTIONS and ident["stages"] == list(ACTIONS), "unrecognized stage")
    # A failed capability never gets as far as a CUDA import.
    require(sockets().quiet, "Ollama TCP listening state is missing or occupied")
    if line is None:
        raise IntegrityError("live sensor required")
    require(verify_environment(root, ident, root / "inference"), "preflight drift")
    tasks, stats = load_tasks(root / "inference")
    seconds, restored = remaining(root, ident, tasks, stats, stage)

    def preflight():
        return (
            verify_environment(root, ident, root / "inference")
            and reservation_clear(root)
            and reserve(root, ident, stage, seconds)
            and remaining(root, ident, tasks, stats, stage) == (seconds, restored)
            and not (root / "proof" / f"{stage}.json").exists()
        )

    cmd = [
        sys.executable,
        "-Bs",
        "-m",
        "RQ.SLM.c32.control",
        "worker",
        str(root),
        stage,
    ]
    identity = {"stage": stage, "identity": token(ident)}
    save(
        root / "invocation.json",
        {
            "command": cmd,
            "run": identity,
            "stamp": time.time(),
            "estimated_seconds": seconds,
            "restored": restored,
        },
    )
    save(
        root / "invocations" / f"{stage}-{line.key}.json",
        load(root / "invocation.json"),
    )
    supervise(root, cmd, preflight, identity, seconds, restored=restored, line=line)
    receipt = load(root / "latest-release.json")
    require(
        receipt["run"] == identity and receipt["ok"] and receipt["window"] == line.key,
        "wrong receipt",
    )
    save(root / "proof" / f"{stage}.json", receipt)


def wait_review(root: Path, ident, line: LiveWindow) -> None:
    """The deliberate TERM/KILL check is the only review that can retain a live observer."""
    alert = load(root / "ALERT.json")
    require(
        alert["run"] == {"stage": "test-release", "identity": token(ident)}
        and alert["window"] == line.key
        and alert["ok"]
        and alert["reason"] == "operator stop"
        and "SIGKILL" in alert
        and not line.failure,
        "unexpected interruption",
    )
    end = time.monotonic() + 300
    while (root / "ALERT.json").exists():
        require(
            time.monotonic() < end and not (root / "BLOCKED").exists(),
            "manual review pending",
        )
        sample = line.next()
        require(not sample.owner_pids, "unexpected residual GPU owner")
        save(
            root / "review-wait.json",
            {
                "window": line.key,
                "stage": "test-release",
                "stamp": time.time(),
                "samples": line.samples,
                "session": alert["session"],
            },
        )
    require(load(root / "proof/test-release.json") == alert, "release evidence changed")
    check_drills(root, ident, "test-sensor")


def execute(root: Path, stages: tuple[str, ...], ident) -> None:
    review = load(root / "reservation.json")
    require(
        review["stage"] == stages[0]
        and review.get("stages", [stages[0]]) == list(stages),
        "reservation scope mismatch",
    )
    require(
        os.environ.get("NOTIFY_SOCKET")
        and os.environ.get("INVOCATION_ID")
        and 0 < int(os.environ.get("WATCHDOG_USEC", "0")) <= 6000000,
        "supervised invocation required",
    )
    with (
        exclusive(root.parent / "sequence"),
        socket_watch() as watch,
        LiveWindow(root, watch) as line,
    ):
        notify("READY=1")
        for index, stage in enumerate(stages):
            if index:
                prior = stages[index - 1]
                receipt = check_release(
                    root, ident, prior, completed=prior != "test-release"
                )
                require(
                    receipt["window"] == line.key
                    and not line.failure
                    and line.sensor.is_alive()
                    and line.stages[-1] == prior
                    and not line.pgid.value,
                    "observation interval changed",
                )
            try:
                run(root, stage, ident, line)
            except IntegrityError:
                if (
                    stage != "test-release"
                    or index + 1 == len(stages)
                    or not (root / "ALERT.json").exists()
                ):
                    raise
                wait_review(root, ident, line)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=["validate-cache", "worker", "start", "accept-drill"]
    )
    p.add_argument("--through", choices=ACTIONS)
    p.add_argument("--session")
    p.add_argument("--unit-invocation")
    p.add_argument("root", type=Path)
    p.add_argument("stage", nargs="?", choices=ACTIONS)
    a = p.parse_args()
    root = a.root.resolve()
    require(
        platform.node() == HOST
        and Path.cwd() == REPO
        and root.parent == Path.home() / "emse-c32/outputs/c32",
        "unexpected location",
    )
    ident = load(root / "identity.json")
    if a.action == "worker":
        return invoke(root, a.stage, ident)
    if a.action == "validate-cache":
        return bind_weights(root, ident)
    require(a.stage in ACTIONS, "one explicit stage required")
    if a.action == "accept-drill":
        require(
            a.session
            and a.unit_invocation
            and verify_environment(root, ident, root / "inference"),
            "explicit session review required",
        )
        return acknowledge(root, ident, a.stage, a.session, a.unit_invocation)
    try:
        execute(root, sequence(a.stage, a.through), ident)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        if (root / "ALERT.json").is_file():
            raise
        save(
            root / "hold.json",
            {
                "stage": load(root / "invocation.json")["run"]["stage"]
                if (root / "invocation.json").exists()
                else a.stage,
                "stamp": time.time(),
                "reason": type(error).__name__,
                "detail": str(error)[:100]
                if isinstance(error, RuntimeError)
                else "inspect supervisor",
            },
        )
        raise


if __name__ == "__main__":
    main()
