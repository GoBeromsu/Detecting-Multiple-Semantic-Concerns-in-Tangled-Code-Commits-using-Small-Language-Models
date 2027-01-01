"""One-shot Linux user-unit supervisor. Stops only its verified, private process group."""

from __future__ import annotations

import ctypes
import json
import multiprocessing
import os
import select
import signal
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Self

from .common import encode, load, require, save
from .guard import (
    COMPUTE_END,
    IDLE_SECONDS,
    TELEMETRY_ERRORS,
    Gate,
    Observation,
    gpu,
    watcher,
)
from .ledger import exclusive
from .telemetry import OLLAMA_PORT, SignalLost, TCPWatch


def notify(message):
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr:
        return
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
        s.settimeout(0.2)
        s.connect(("\0" + addr[1:]) if addr.startswith("@") else addr)
        s.sendall(message.encode())


def member(pid, pgid, run_id):
    if pid <= 1 or pgid <= 1:
        return False
    try:
        root = Path("/proc") / str(pid)
        return (
            root.stat().st_uid == os.getuid()
            and os.getpgid(pid) == pgid
            and (b"C32_RUN=" + run_id.encode())
            in (root / "environ").read_bytes().split(b"\0")
            and (root / "cgroup").read_bytes() == Path("/proc/self/cgroup").read_bytes()
        )
    except (OSError, ProcessLookupError):
        return False


def group_members(pgid):
    members = []
    for p in Path("/proc").iterdir():
        if not p.name.isdecimal():
            continue
        try:
            if (
                p.stat().st_uid == os.getuid()
                and os.getpgid(int(p.name)) == pgid
                and (p / "stat").read_text().rsplit(")", 1)[-1].strip().split()[0]
                != "Z"
            ):
                members.append(int(p.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return members


def stop_own(
    worker,
    run_id,
    baseline,
    seen=(),
    reader=gpu,
    *,
    drain: Callable[[], None] | None = None,
):
    start = time.monotonic()
    pgid = worker.pid
    require(pgid != os.getpgrp() and pgid > 1, "unverified group")
    data = {"decision": start}
    owned = set(seen)

    def send(sig):
        worker.poll()
        pids = group_members(pgid)
        if not pids:
            return
        require(all(member(p, pgid, run_id) for p in pids), "identity lost")
        owned.update(pids)
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass
        data[sig.name] = time.monotonic()

    send(signal.SIGTERM)
    while time.monotonic() - data.get("SIGTERM", start) < 2 and group_members(pgid):
        worker.poll()
        if drain:
            drain()
        time.sleep(0.025)
    send(signal.SIGKILL)
    while time.monotonic() - start < 10:
        worker.poll()
        if drain:
            drain()
        try:
            ids, free, _ = reader()
        except TELEMETRY_ERRORS:
            time.sleep(0.1)
            continue
        if (
            not group_members(pgid)
            and not (owned & ids)
            and free >= baseline
            and time.monotonic() - start <= 10
        ):
            return dict(data, returned=time.monotonic(), free=free, ok=True)
        time.sleep(0.1)
    return dict(data, ok=False, reason="VRAM return or context release not proven")


def child_exec(parent):
    """Arm the Linux parent-death fuse inside the isolated worker, before any CUDA access."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
        os._exit(126)


def heartbeat(root, start):
    p = root / "progress.json"
    if not p.exists():
        return start
    v = load(p)
    return max(start, v["monotonic"])


def inject_drill(root: Path, identity, session: str, sample, worker, sensor, baseline):
    """Exercise an explicitly enrolled, tiny GPU owner. Never touch service PIDs."""
    stage = identity.get("stage") if isinstance(identity, dict) else None
    if stage not in {"test-release", "test-sensor", "test-tcp"}:
        return None
    signal_path = root / f"signal-{session}.json"
    progress = root / "progress.json"
    if (
        signal_path.exists()
        or not progress.exists()
        or worker.pid not in sample["owner_pids"]
    ):
        return None
    marker = load(progress)
    if (
        marker.get("session") != session
        or marker.get("phase") != stage
        or not marker.get("context_visible")
    ):
        return None
    require(member(worker.pid, worker.pid, session), "drill job changed")
    require(sample["vram"] < baseline.vram, "GPU memory reservation not observed")
    proof = {
        "session": session,
        "stage": stage,
        "stamp": time.time(),
        "service": baseline.service,
        "context_pid": worker.pid,
        "free_mib": sample["vram"],
        "baseline": baseline.vram,
        "sent_monotonic": time.monotonic(),
        "own_tcp": False,
        "unit_invocation": os.environ.get("INVOCATION_ID"),
    }
    if stage == "test-tcp":
        # Zero payload. No HTTP request and no model loaded through Ollama.
        with socket.create_connection(("127.0.0.1", OLLAMA_PORT), timeout=0.4):
            proof["own_tcp"] = True
            time.sleep(
                0.32
            )  # cover one passive poll even if destroy events are coalesced
    elif stage == "test-sensor":
        require(sensor.is_alive() and sensor.pid != worker.pid, "sensor missing")
        sensor.kill()
    save(signal_path, proof)
    return "operator stop" if stage == "test-release" else None


class LiveWindow:
    """Single live child and event stream. Nothing in a file can grant admission."""

    def __init__(self, root: Path, watch: TCPWatch | None):
        self.root = root
        self.key = uuid.uuid4().hex
        self.gate = Gate()
        self.samples = 0
        self.failure = ""
        self.rejected: dict[str, object] | None = None
        self.last_beat = time.monotonic()
        self.stages: list[str] = []
        self.receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        ctx = multiprocessing.get_context("fork")
        self.pgid = ctx.Value("i", 0, lock=False)
        self.began = ctx.Value("d", self.last_beat, lock=False)
        self.path = root / "windows" / (self.key + ".jsonl")
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.trace = self.path.open("x", encoding="utf-8", buffering=1)

        def own(pid: int) -> bool:
            pgid = self.pgid.value
            if pgid <= 1:
                return False
            arm = load(root / "armed.json")
            return (
                arm["window"] == self.key
                and arm["parent"] == os.getppid()
                and member(pid, pgid, arm["session"])
            )

        def progress() -> float:
            return (
                heartbeat(root, self.began.value)
                if self.pgid.value
                else time.monotonic()
            )

        self.sensor = ctx.Process(
            target=watcher, args=(sender, root, own, progress, watch), daemon=True
        )
        try:
            self.sensor.start()
        finally:
            sender.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_):
        if self.sensor.is_alive():
            self.sensor.kill()
        self.sensor.join(timeout=1)
        self.receiver.close()
        self.trace.close()

    def invalidate(self, reason: str) -> None:
        if not self.failure:
            self.failure = reason
            self.gate.reset(reason)
            self.trace.write(
                encode(
                    {
                        "lost": reason,
                        "at": time.monotonic(),
                        "samples": self.samples,
                        "rejected": self.rejected,
                    }
                )
                + "\n"
            )

    def receive(self, timeout: float = 0.1) -> Observation | None:
        """Accept each datagram in order. A lost heartbeat permanently revokes this window."""
        if self.failure:
            raise SignalLost(self.failure)
        try:
            if time.monotonic() - self.last_beat >= 3:
                raise SignalLost("sensor heartbeat lost")
            if not select.select([self.receiver], [], [], timeout)[0]:
                if not self.sensor.is_alive():
                    raise SignalLost("sensor heartbeat lost")
                return None
            msg = json.loads(self.receiver.recv(8192))
            now = time.monotonic()
            if not 0 <= now - msg["at"] < 3 or msg["at"] <= self.last_beat:
                raise SignalLost("sensor heartbeat expired")
            self.last_beat = msg["at"]
            if msg["reason"] or not msg["observation"]:
                if msg["observation"]:
                    self.rejected = msg["observation"]
                raise SignalLost(msg["reason"] or "missing observation")
            raw = msg["observation"]
            raw["owner_pids"] = tuple(raw["owner_pids"])
            sample = Observation(**raw)
            if not self.gate.update(sample, now):
                raise SignalLost(self.gate.reason)
            self.samples += 1
            self.trace.write(encode({"n": self.samples, "received": now, **msg}) + "\n")
            return sample
        except TELEMETRY_ERRORS as error:
            reason = (
                str(error) if isinstance(error, SignalLost) else "invalid observation"
            )
            self.invalidate(reason)
            raise SignalLost(reason) from error

    def drain(self) -> None:
        """Continue sampling while reaping a worker. Never delay TERM or KILL on lost telemetry."""
        try:
            notify("WATCHDOG=1")
            if self.failure:
                return
            while self.receive(0) is not None:
                pass
        except TELEMETRY_ERRORS as error:
            if not self.failure:
                self.failure = type(error).__name__
                self.gate.reset(self.failure)

    def next(self, after: float = 0.0) -> Observation:
        while True:
            if (self.root / "STOP").exists() or time.time() >= COMPUTE_END:
                raise SignalLost("operator stop or time budget")
            sample = self.receive()
            if sample is not None:
                notify("WATCHDOG=1")
                if sample.source_at >= after and self.sensor.is_alive():
                    return sample

    def admission(self, stage: str, baseline: Observation) -> dict[str, object]:
        origin = self.gate.idle_from
        if (
            self.failure
            or origin is None
            or not self.sensor.is_alive()
            or baseline is not self.gate.last
            or not 0 <= time.monotonic() - baseline.source_at <= 2
        ):
            raise SignalLost("no live continuity")
        require(
            not baseline.owner_pids
            and not baseline.foreign
            and baseline.at - origin >= IDLE_SECONDS,
            "incomplete idle coverage",
        )
        proof: dict[str, object] = {
            "window": self.key,
            "pid": self.sensor.pid,
            "stage": stage,
            "previous": self.stages[-1] if self.stages else None,
            "samples": self.samples,
            "start": origin,
            "at": baseline.at,
            "service": baseline.service,
            "carried": bool(self.stages),
            "idle_requirement": IDLE_SECONDS,
        }
        self.trace.write(encode({"admit": proof}) + "\n")
        os.fsync(self.trace.fileno())
        self.stages.append(stage)
        return proof


def launch(root, command, baseline, identity, line: LiveWindow):
    """Start a worker with the same sensor that proved admission."""
    session = uuid.uuid4().hex
    sensor = line.sensor
    start = time.monotonic()
    worker = None
    seen = set()
    reason = "failure"
    exit_code = None
    evidence = {"ok": False}
    stop = [False]

    def on_stop(*_):
        stop[0] = True

    old = {
        sig: signal.signal(sig, on_stop)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    }
    try:
        tick = 0.0
        while True:
            now = time.monotonic()
            if stop[0] or (root / "STOP").exists():
                reason = "operator stop"
                break
            if time.time() >= COMPUTE_END:
                reason = "deadline"
                break
            if worker is not None:
                exit_code = worker.poll()
                if exit_code is not None:
                    reason = "completed" if exit_code == 0 else "worker failure"
                    break
            try:
                live = line.receive()
            except SignalLost as error:
                reason = str(error)
                break
            if live is None:
                continue
            s = asdict(live)
            seen.update(s["owner_pids"])
            if worker is None:
                require(
                    sensor.is_alive() and not stop[0] and not (root / "STOP").exists(),
                    "supervision lost before start",
                )
                require(not s["owner_pids"] and not s["foreign"], "prelaunch race")
                parent = os.getpid()
                # No remote credentials passed through to the worker.
                env = {
                    k: os.environ[k]
                    for k in ("HOME", "PATH", "LANG", "CUDA_HOME", "LD_LIBRARY_PATH")
                    if k in os.environ
                }
                env.update(
                    C32_RUN=session,
                    C32_PARENT_PID=str(parent),
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                    HF_HUB_DISABLE_TELEMETRY="1",
                    WANDB_MODE="disabled",
                    TOKENIZERS_PARALLELISM="false",
                    OMP_NUM_THREADS="2",
                    OPENBLAS_NUM_THREADS="1",
                    MKL_NUM_THREADS="2",
                    PYTHONDONTWRITEBYTECODE="1",
                    PYTHONNOUSERSITE="1",
                    CUDA_VISIBLE_DEVICES="0",
                )
                save(
                    root / "armed.json",
                    {
                        "parent": parent,
                        "window": line.key,
                        "session": session,
                        "run": identity,
                        "started": time.monotonic(),
                        "initial": s,
                    },
                )
                worker = subprocess.Popen(
                    command,
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    env=env,
                )
                line.began.value = start
                line.pgid.value = worker.pid
            drill_stop = inject_drill(
                root, identity, session, s, worker, sensor, baseline
            )
            if drill_stop:
                reason = drill_stop
                break
            if now - tick >= 0.9:
                notify("WATCHDOG=1")
                tick = now
                save(
                    root / "heartbeat.json",
                    {
                        "run": identity,
                        "session": session,
                        "stamp": time.time(),
                        "window": line.key,
                        "samples": line.samples,
                        "sample": s,
                    },
                )
    finally:
        # Shutdown must never depend on a successful write to the ledger.
        try:
            if worker is not None:
                try:
                    evidence = stop_own(
                        worker, session, baseline.vram, seen, drain=line.drain
                    )
                except TELEMETRY_ERRORS as error:
                    evidence = {"ok": False, "error": type(error).__name__}
                    reason = "release could not be established"
                if line.failure and reason == "completed":
                    reason = line.failure
                data = dict(
                    evidence,
                    reason=reason,
                    exit=exit_code,
                    stamp=time.time(),
                    session=session,
                    run=identity,
                    baseline=baseline.vram,
                    contexts=sorted(seen),
                    window=line.key,
                    samples=line.samples,
                )
                print("C32 supervisor", json.dumps(data), file=sys.stderr, flush=True)
                if not evidence["ok"]:
                    save(root / "BLOCKED", data)
                save(root / ("release-" + session + ".json"), data)
                if not evidence["ok"] or reason != "completed":
                    save(root / "ALERT.json", data)
                else:
                    save(root / "latest-release.json", data)
            else:
                save(root / "ALERT.json", {"reason": reason, "stamp": time.time()})
        finally:
            line.pgid.value = 0
            for sig, f in old.items():
                signal.signal(sig, f)
    require(
        worker is not None and reason == "completed" and evidence["ok"],
        "incomplete worker or unresolved release",
    )


def supervise(
    root, command, preflight, identity, seconds, *, line: LiveWindow, restored=False
):
    """Check every boundary. Only this in-memory observer can carry the original idle interval."""
    require(
        sys.platform == "linux"
        and os.environ.get("NOTIFY_SOCKET")
        and 0 < int(os.environ.get("WATCHDOG_USEC", "0")) <= 6000000,
        "user watchdog required",
    )
    require(
        line.root == root and not line.failure and not line.pgid.value,
        "invalid guard state",
    )
    with exclusive(root.parent / "equipment"):

        def recheck():
            require(
                not any((root / p).exists() for p in ("BLOCKED", "STOP", "ALERT.json")),
                "manual review required",
            )
            require(preflight(), "identity, reservation or qualification failed")

        recheck()
        while True:
            require(time.time() + seconds <= COMPUTE_END, "time budget")
            sample = line.next()
            origin = line.gate.idle_from
            if origin is None:
                raise SignalLost("missing idle origin")
            elapsed = int(sample.at - origin)
            save(
                root / "idle.json",
                {
                    "stamp": time.time(),
                    "idle": elapsed,
                    "stage": identity["stage"],
                    "window": line.key,
                    "carried": bool(line.stages),
                    "samples": line.samples,
                },
            )
            if elapsed >= IDLE_SECONDS:
                break

        recheck()
        fresh = line.next(after=time.monotonic())
        require(
            line.gate.ready(
                time.monotonic(),
                time.time(),
                seconds,
                reservation=True,
                identity=True,
                restored=restored,
            ),
            "launch gate refused",
        )
        receipt = line.admission(identity["stage"], fresh)
        save(
            root / "admission" / (identity["stage"] + "-" + line.key + ".json"),
            dict(receipt, run=identity),
        )
        launch(root, command, fresh, identity, line)
