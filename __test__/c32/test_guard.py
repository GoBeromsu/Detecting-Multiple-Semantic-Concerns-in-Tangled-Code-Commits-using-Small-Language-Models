from dataclasses import replace

import pytest

from RQ.SLM.c32 import telemetry
from RQ.SLM.c32.dashboard import render
from RQ.SLM.c32.guard import COMPUTE_END, NEW_UNTIL, Gate, Observation
from RQ.SLM.c32.monitor import rollup
from RQ.SLM.c32.telemetry import SignalLost, TCPState, TCPWatch, sockets
from RQ.SLM.c32.thermal import Heat

MIB = 2**20
GIB = 2**30


def cool() -> Heat:
    return Heat(
        limit=27,
        operating=0,
        slowdown=-2,
        shutdown=-5,
        fan=30,
        sw=False,
        hw=False,
        sw_us=0,
        hw_us=0,
    )


def sample(t, **changes):
    return replace(
        Observation(
            t,
            t,
            10,
            0,
            0,
            False,
            20 * GIB,
            0,
            33000,
            65,
            80 * GIB,
            t,
            "service",
            cool(),
        ),
        **changes,
    )


def test_idle_gate():
    g = Gate()

    def ready(
        t,
        *,
        wall=NEW_UNTIL - 1,
        seconds=20,
        reservation=True,
        identity=True,
        automatic=False,
        restored=False,
        stage="inference",
        checkpoint=False,
        proof=False,
    ):
        return g.ready(
            t,
            wall,
            seconds,
            reservation=reservation,
            identity=identity,
            automatic=automatic,
            restored=restored,
            stage=stage,
            checkpoint=checkpoint,
            proof=proof,
        )

    for ts in range(300):
        assert g.update(sample(ts), ts)
    assert not ready(299) and not ready(300)
    assert g.update(sample(300), 300)
    assert ready(300)
    assert not ready(300, reservation=False)
    assert not ready(300, identity=False)
    assert not ready(300, automatic=True)
    assert not ready(300, wall=NEW_UNTIL)
    assert not ready(300, wall=COMPUTE_END - 19, restored=True)
    assert not ready(300, stage="training", restored=True)
    assert not ready(300, seconds=0)
    assert ready(300, automatic=True, proof=True)
    assert ready(300, wall=NEW_UNTIL, restored=True, stage="training", checkpoint=True)
    assert not ready(303)
    assert not g.update(sample(301, foreign=True), 301)
    assert g.idle_from is None and not ready(301)
    for ts in range(302, 602):
        assert g.update(sample(ts), ts)
    assert not ready(601)
    assert g.update(sample(602), 602) and ready(602)
    assert not g.update(None, 603) and not ready(603)
    assert g.update(sample(604), 604) and g.idle_from == 604
    assert not g.update(sample(605), 608) and g.idle_from is None
    assert not g.update(sample(609), 609)
    assert g.update(sample(610), 610)


@pytest.mark.parametrize(
    "name,bad,good",
    [
        ("ram", 9 * GIB, 9 * GIB + 1),
        ("swap", 128 * MIB + 1, 128 * MIB),
        ("vram", 18000, 18001),
        ("heat", dict(cool(), limit=5), dict(cool(), limit=8)),
        ("disk", 18 * GIB, 18 * GIB + 1),
        ("progress", 1, 1.001),
        ("foreign", True, False),
        ("listeners", 0, 10),
        ("listeners", 11, 10),
        ("listeners", -1, 10),
        ("connections", 1, 0),
        ("other_states", 1, 0),
        ("source_at", 1198, 1200),
        ("service", "other", "service"),
    ],
)
def test_threshold(name, bad, good):
    g = Gate()
    assert g.update(sample(1199), 1199)
    assert g.update(sample(1200, **{name: good}), 1200)
    assert not g.update(sample(1201, **{name: bad}), 1201)
    assert g.reason and g.idle_from is None


def test_observation_source(tmp_path, monkeypatch):
    import os

    header = " sl local_address rem_address st\n"

    def row(port, state):
        return f" 0: 00000000:{port:04X} 00000000:0000 {state} 0\n"

    (tmp_path / "tcp").write_text(header + row(11434, "0A") + row(443, "01"))
    v6 = tmp_path / "tcp6"
    v6.write_text(header)
    assert sockets(directory=tmp_path) == TCPState(1, 0, 0)
    v6.write_text(header + row(11434, "01") + row(11434, "06"))
    assert sockets(directory=tmp_path) == TCPState(1, 1, 1)
    v6.write_text("corrupt")
    with pytest.raises(ValueError):
        sockets(directory=tmp_path)
    monkeypatch.setattr(telemetry, "sockets", lambda port: TCPState(1, 0, 0))
    read, write = os.pipe()
    with os.fdopen(read, "rb") as inp:
        sensor = TCPWatch(11434, inp)
        assert sensor.verify() == TCPState(1, 0, 0)
        with os.fdopen(write, "wb") as out:
            out.write(b"x")
            out.flush()
            with pytest.raises(SignalLost, match="socket event"):
                sensor.verify()
        with pytest.raises(SignalLost, match="closed"):
            sensor.verify()


def test_monitor_reads_passively(monkeypatch, tmp_path):
    import socket

    from RQ.SLM.c32.common import save
    from RQ.SLM.c32.monitor import state

    def no_connect(*_args, **_kwargs):
        pytest.fail("monitor initiated a network connection")

    monkeypatch.setattr(socket, "create_connection", no_connect)
    monkeypatch.setattr(telemetry, "sockets", lambda: TCPState(1, 2, 0))
    assert telemetry.tcp_status() == {
        "status": "available",
        "listeners": 1,
        "connections": 2,
        "other": 0,
    }
    monitor = tmp_path / "monitor"
    folder = tmp_path / "outputs/c32/fixture"
    save(monitor / "status.json", {"run_id": "fixture", "phase": "waiting"})
    save(folder / "idle.json", {"idle": 241, "stage": "probe", "stamp": 500})
    assert state(monitor, 501)["idle"] == 241
    assert state(monitor, 503)["idle"] is None
    save(
        folder / "heartbeat.json",
        {"run": {"stage": "test-tcp"}, "stamp": 504, "session": "new"},
    )
    save(
        folder / "progress.json",
        {"phase": "test-release", "session": "old", "stamp": 503},
    )
    assert state(monitor, 505)["phase"] == "test-tcp"
    assert "heartbeat expired" in state(monitor, 508)["supervisor"]
    save(
        folder / "ALERT.json",
        {"stamp": 509, "reason": "TCP connection", "session": "new"},
    )
    assert state(monitor, 510)["incident"] == "new"


def test_hourly_dashboard():
    hours = []
    counts = [0] * 6
    d = {
        "at": 3597,
        "state": {"counts": counts, "phase": "CPU"},
        "ollama": {"status": "unavailable"},
        "ram": 22,
        "gpu": 0,
        "free": 91000,
        "used": 0,
        "total": 97000,
        "owners": {},
        "temp": 30,
        "swap": 0,
        "disk": 900,
        "power": 8,
        "limit": 300,
        "events": [],
    }
    assert rollup(hours, d)
    d.update(at=3599, gpu=20, used=100)
    assert not rollup(hours, d)
    assert hours[0]["gpu_sum"] / hours[0]["n"] == 10
    counts[0] = 1
    d["at"] = 3601
    assert rollup(hours, d)
    assert len(hours) == 2 and hours[0]["base"] == 0 and hours[0]["done"] == 1
    assert hours[1]["unavailable"] == 2 and hours[1]["used"] == 100
    d["hours"] = hours
    view = render("Overview", d, 90, 54, 3602)
    for label in ["HOLD", "unavailable", "1 / 888", "Idle  —", "Saved +1"]:
        assert label in view
    assert "STALE" in render("Overview", d, 90, 54, 3610)
