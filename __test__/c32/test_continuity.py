"""Sequence admission uses only the same independent stream, including between stages."""

from __future__ import annotations

import socket
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from RQ.SLM.c32 import control, supervisor
from RQ.SLM.c32.common import IntegrityError, save
from RQ.SLM.c32.guard import Gate, Observation, send
from RQ.SLM.c32.monitor import state
from RQ.SLM.c32.supervisor import LiveWindow
from RQ.SLM.c32.telemetry import SignalLost

from .test_guard import cool, sample

LiveFixture = tuple[LiveWindow, socket.socket, list[float]]


@pytest.fixture
def live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[LiveFixture]:
    # Use a real datagram socket and fake only the Linux child on this platform.
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    pipes: list[socket.socket] = []

    def process(
        *, target: object, args: tuple[socket.socket, ...], daemon: bool
    ) -> Mock:
        assert target is supervisor.watcher and daemon
        pipes.append(args[0].dup())
        child = Mock(pid=231)
        child.is_alive.return_value = True
        return child

    ctx = SimpleNamespace(
        Process=process, Value=lambda _kind, value, **kw: SimpleNamespace(value=value)
    )
    monkeypatch.setattr(supervisor.multiprocessing, "get_context", lambda _method: ctx)
    save(tmp_path / "idle.json", {"idle": 999999, "carried": True})
    with LiveWindow(tmp_path, None) as line, pipes[0] as sender:
        assert line.gate.idle_from is None
        yield line, sender, clock


def beat(live: LiveFixture, **changes: object) -> Observation:
    line, sender, clock = live
    clock[0] += 1
    gate = Gate()
    reading = sample(clock[0], **changes)
    gate.update(reading, clock[0])
    send(sender, gate, reading)
    received = line.receive(0)
    assert received is not None
    return received


def test_observed_window_and_handover(live: LiveFixture) -> None:
    line, _, clock = live
    for _ in range(299):
        beat(live)
    with pytest.raises(IntegrityError, match="idle coverage"):
        line.admission("probe", beat(live))
    first = line.admission("probe", beat(live))
    with pytest.raises(IntegrityError, match="idle coverage"):
        line.admission("test-release", beat(live, owner_pids=(13,)))
    fresh = beat(live)
    second = line.admission("test-release", fresh)
    assert first["window"] == second["window"] and second["pid"] == 231
    assert first["carried"] is False and second["carried"] is True
    assert second["start"] == first["start"] == 1001
    assert (
        second["at"] == 1303
        and second["samples"] == 303
        and second["previous"] == "probe"
    )
    clock[0] += 2.01
    with pytest.raises(SignalLost, match="no live"):
        line.admission("test-sensor", fresh)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"foreign": True}, "other GPU"),
        ({"service": "restarted"}, "service restarted"),
        ({"connections": 1}, "TCP connection"),
        ({"heat": dict(cool(), sw=True)}, "thermal"),
        ({"source_at": 999}, "expired"),
    ],
)
def test_sensor_fault_is_terminal(
    live: LiveFixture, changes: dict[str, object], reason: str
) -> None:
    line, _, _ = live
    beat(live)
    with pytest.raises(SignalLost, match=reason):
        beat(live, **changes)
    assert line.failure and line.gate.idle_from is None
    with pytest.raises(SignalLost, match=reason):
        beat(live)


def test_guard_lost_during_release(live: LiveFixture) -> None:
    line, sender, clock = live
    beat(live)
    clock[0] += 0.2
    gate = Gate()
    gate.reset("TCP socket event")
    send(sender, gate, None)
    line.drain()
    assert line.failure == "TCP socket event" and line.gate.idle_from is None


def test_heartbeat_gap_on_transition(live: LiveFixture) -> None:
    line, _, clock = live
    beat(live)
    clock[0] += 3
    with pytest.raises(SignalLost, match="heartbeat lost"):
        line.receive(0)
    assert line.gate.idle_from is None


def test_split_at_sensor_and_tcp_drills() -> None:
    assert control.sequence("probe", "test-sensor") == (
        "probe",
        "test-release",
        "test-sensor",
    )
    assert control.sequence("test-tcp") == ("test-tcp",)
    assert control.sequence("qualify-base", "run-detect") == (
        "qualify-base",
        "qualify-detect",
        "run-base",
        "run-detect",
    )
    for start, end in (
        ("probe", "test-tcp"),
        ("test-tcp", "qualify-base"),
        ("run-detect", "run-base"),
    ):
        with pytest.raises(IntegrityError):
            control.sequence(start, end)


def test_screen_proof_expiry(tmp_path: Path) -> None:
    root = tmp_path / "outputs/c32/mock"
    panel = tmp_path / "monitor"
    save(panel / "status.json", {"run_id": "mock"})
    save(
        root / "idle.json",
        {
            "stage": "run-detect",
            "stamp": 110,
            "carried": True,
            "idle": 610,
            "window": "id",
            "samples": 611,
        },
    )
    assert state(panel, 111)["supervisor"] == "continuous"
    save(
        root / "heartbeat.json",
        {
            "stamp": 111,
            "session": "own",
            "run": {"stage": "run-detect"},
            "samples": 612,
            "window": "id",
        },
    )
    assert state(panel, 112)["supervisor"] == "active"
    save(
        root / "ALERT.json", {"stamp": 113, "session": "own", "reason": "operator stop"}
    )
    save(
        root / "review-wait.json",
        {"stamp": 113, "session": "own", "window": "id", "samples": 614},
    )
    assert state(panel, 114)["supervisor"] == "guard live, review"
    assert state(panel, 116)["supervisor"] == "manual review"
