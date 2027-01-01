"""Fail-closed sharing policy. No prompts, connection records, IPs or command lines."""

from __future__ import annotations

import math
import shutil
import socket
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET

from .common import require
from .telemetry import SignalLost, TCPWatch
from .thermal import Heat, read_heat, risk

NEW_UNTIL = datetime(2027, 1, 2, 10, tzinfo=timezone.utc).timestamp()
COMPUTE_END = datetime(2027, 1, 2, 23, tzinfo=timezone.utc).timestamp()
RETURN_END = datetime(2027, 1, 3, 0, tzinfo=timezone.utc).timestamp()
IDLE_SECONDS = 300
MIN_VRAM = 18000
TELEMETRY_ERRORS = (
    OSError,
    ValueError,
    LookupError,
    TypeError,
    RuntimeError,
    subprocess.SubprocessError,
    ET.ParseError,
)


@dataclass(frozen=True)
class Observation:
    at: float
    source_at: float
    listeners: int
    connections: int
    other_states: int
    foreign: bool
    ram: int
    swap: int
    vram: int
    temp: int
    disk: int
    progress: float
    service: str
    heat: Heat
    owner_pids: tuple[int, ...] = ()


def device() -> tuple[set[int], int, ET.Element]:
    raw = subprocess.check_output(
        ["nvidia-smi", "-q", "-x"], timeout=0.7, stderr=subprocess.DEVNULL
    )
    root = ET.fromstring(raw)
    require(len(root.findall("gpu")) == 1, "GPU count changed")
    g = root.findall("gpu")[0]
    procs = g.find("processes")
    if procs is None or (procs.text or "").strip():
        raise ValueError("GPU ownership unavailable")
    require(
        g.findtext("product_name")
        == "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        "unexpected GPU",
    )
    ids: set[int] = set()
    for p in procs:
        require(
            p.tag == "process_info" and p.findtext("pid", "").isdigit(),
            "unknown GPU PID",
        )
        ids.add(int(p.findtext("pid", "")))
    mem = int(g.findtext("fb_memory_usage/free", "").split()[0])
    return ids, mem, g


def degrees(g: ET.Element) -> int:
    value, unit = g.findtext("temperature/gpu_temp", "").split()
    require(unit == "C", "invalid GPU temperature unit")
    return int(value)


def gpu() -> tuple[set[int], int, int]:
    # VRAM return must remain observable even after loss of a thermal counter.
    ids, mem, g = device()
    return ids, mem, degrees(g)


def service_id() -> str:
    # Restart of the service invalidates all previous idle time.
    s = subprocess.check_output(
        ["systemctl", "show", "ollama", "-p", "InvocationID", "--value"],
        timeout=0.5,
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()
    require(len(s) == 32 and s != "0" * 32, "service identity unavailable")
    return s


def observe(
    root: Path, owner: Callable[[int], bool], progress_time: float, watch: TCPWatch
) -> Observation:
    start = time.monotonic()
    service = service_id()
    tcp = watch.verify()
    ids, mem, g = device()
    temp, heat = degrees(g), read_heat(g)
    ram = {
        x[0][:-1]: int(x[1]) * 1024
        for x in map(str.split, Path("/proc/meminfo").read_text().splitlines())
    }
    owns = {p for p in ids if owner(p)}
    cold = Path("/media/LOCAL_OWNER/Elements")
    require(cold.is_mount(), "HDD not mounted")
    disk = min(shutil.disk_usage(p).free for p in (Path("/"), root, cold))
    end = time.monotonic()
    require(end - start <= 1, "observation took more than one second")
    return Observation(
        end,
        start,
        tcp.listeners,
        tcp.connections,
        tcp.other,
        bool(ids - owns),
        ram["MemAvailable"],
        ram["SwapTotal"] - ram["SwapFree"],
        mem,
        temp,
        disk,
        progress_time,
        service,
        heat,
        tuple(sorted(owns)),
    )


class Gate:
    def __init__(self) -> None:
        self.last: Observation | None = None
        self.idle_from: float | None = None
        self.swap_start: int | None = None
        self.reason = "not observed"
        self.low_since: float | None = None

    def reset(self, reason: str) -> bool:
        self.idle_from = None
        self.low_since = None
        self.reason = reason
        return False

    def update(self, s: Observation | None, now: float) -> bool:
        if s is None:
            self.last = None
            return self.reset("missing observation")
        prev = self.last
        self.last = s
        if self.swap_start is None:
            self.swap_start = s.swap
        numbers = [
            s.at,
            s.source_at,
            s.progress,
            s.listeners,
            s.connections,
            s.other_states,
            s.ram,
            s.swap,
            s.vram,
            s.temp,
            s.disk,
            now,
        ]
        if (
            not all(math.isfinite(x) and x >= 0 for x in numbers)
            or any(
                type(x) is not int for x in (s.listeners, s.connections, s.other_states)
            )
            or not s.service
            or type(s.foreign) is not bool
            or not (s.source_at <= s.at <= now)
            or s.progress > now
        ):
            return self.reset("invalid telemetry")
        thermal, low = risk(s.heat, s.temp, prev.heat if prev else None)
        if not low:
            self.low_since = None
        elif self.low_since is None:
            self.low_since = s.at
        checks = [
            (now - s.source_at >= 3 or now - s.at >= 3, "expired sample"),
            (now - s.source_at > 2, "source delay"),
            (
                prev and (s.at <= prev.at or now - prev.source_at > 2),
                "sampling interruption",
            ),
            (prev and prev.service != s.service, "service restarted"),
            (s.listeners == 0, "TCP listener missing"),
            (prev and s.listeners != prev.listeners, "TCP listener set changed"),
            (s.connections or s.other_states, "TCP connection"),
            (s.foreign, "other GPU context"),
            (s.ram <= 9 * 2**30, "RAM reserve"),
            (s.swap - self.swap_start > 128 * 2**20, "swap increase"),
            (s.vram <= MIN_VRAM, "VRAM reserve"),
            (bool(thermal), thermal),
            (
                self.low_since is not None and s.at - self.low_since >= 3,
                "sustained low thermal margin",
            ),
            (s.disk <= 18 * 2**30, "disk reserve"),
            (now - s.progress >= 1200, "progress timeout"),
        ]
        for bad, why in checks:
            if bad:
                return self.reset(why)
        if self.idle_from is None:
            self.idle_from = s.at
        self.reason = ""
        return True

    def ready(
        self,
        now: float,
        wall: float,
        seconds: float,
        *,
        reservation: bool,
        identity: bool,
        restored: bool = False,
        automatic: bool = False,
        stage: str = "inference",
        checkpoint: bool = False,
        proof: bool = False,
    ) -> bool:
        return bool(
            self.last
            and not self.reason
            and self.idle_from is not None
            and now - self.idle_from >= IDLE_SECONDS
            and 0 <= now - self.last.source_at <= 2
            and self.last.at - self.idle_from >= IDLE_SECONDS
            and not self.last.owner_pids
            and reservation
            and identity
            and 0 < seconds < math.inf
            and (wall < NEW_UNTIL or restored)
            and wall + seconds <= COMPUTE_END
            and (not automatic or proof)
            and (stage != "training" or not restored or checkpoint)
        )


def send(sock: socket.socket, gate: Gate, s: Observation | None) -> None:
    from .common import encode

    sock.send(
        encode(
            {
                "at": time.monotonic(),
                "reason": gate.reason,
                "observation": asdict(s) if s else None,
            }
        ).encode()
    )


def watcher(
    sock: socket.socket,
    root: Path,
    owner: Callable[[int], bool],
    progress_time: Callable[[], float],
    watch: TCPWatch,
) -> None:
    """One independent sensor for the entire admitted sequence, including transitions."""
    gate = Gate()
    due = time.monotonic()
    while True:
        try:
            s = observe(root, owner, progress_time(), watch)
            ok = gate.update(s, time.monotonic())
        except TELEMETRY_ERRORS as e:
            gate.reset(
                str(e)
                if isinstance(e, SignalLost)
                else "observation unavailable: " + type(e).__name__
            )
            send(sock, gate, None)
            return
        send(sock, gate, s)
        if not ok:
            return
        due += 1
        try:
            watch.until(due)
        except (OSError, ValueError, SignalLost) as error:
            gate.reset(
                str(error) if isinstance(error, SignalLost) else "TCP source failed"
            )
            send(sock, gate, None)
            return
