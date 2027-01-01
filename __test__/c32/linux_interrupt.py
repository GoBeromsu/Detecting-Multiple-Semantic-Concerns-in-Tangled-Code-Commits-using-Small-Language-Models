"""Manual Linux-only monitor loss drill. No CUDA, no Ollama traffic, no model import."""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path
from unittest.mock import patch

from RQ.SLM.c32 import supervisor as ctl
from RQ.SLM.c32.common import IntegrityError, load, require, save
from RQ.SLM.c32.guard import Gate, Observation, send
from RQ.SLM.c32.thermal import Heat


def sample():
    t = time.monotonic()
    return Observation(
        t,
        t,
        4,
        0,
        0,
        False,
        13 * 2**30,
        0,
        90000,
        25,
        32 * 2**30,
        t,
        "synthetic",
        Heat(
            limit=35,
            operating=0,
            slowdown=-2,
            shutdown=-5,
            fan=30,
            sw=False,
            hw=False,
            sw_us=0,
            hw_us=0,
        ),
    )


def drill(folder, mode):
    root = folder / mode
    root.mkdir(mode=0o700)
    pids = []

    def sensor(sock, root, *args):
        gate = Gate()
        s = sample()
        gate.update(s, time.monotonic())
        send(sock, gate, s)
        stop = time.monotonic() + 1
        while not (root / "child-ready").exists() and time.monotonic() < stop:
            time.sleep(0.01)
        if mode == "lost":
            os.kill(os.getpid(), signal.SIGKILL)
        if mode == "hung":
            time.sleep(5)
        if mode == "stop":
            (root / "STOP").touch()
            time.sleep(2)
        if mode == "alert":
            gate.reset("synthetic request signal")
            send(sock, gate, sample())

    popen = ctl.subprocess.Popen

    def cpu(*args, **kw):
        kw["env"]["CUDA_VISIBLE_DEVICES"] = ""
        proc = popen(*args, **kw)
        pids.append(proc)
        return proc

    original = ctl.stop_own

    def stop(*args, **kw):
        return original(*args, reader=lambda: (set(), 90000, 25), **kw)

    code = (
        'import os,sys,time;assert os.environ["CUDA_VISIBLE_DEVICES"]=="";'
        'open(sys.argv[1],"x").close();time.sleep(12)'
    )
    started = time.monotonic()
    with (
        patch.object(ctl, "watcher", sensor),
        patch.object(ctl.subprocess, "Popen", cpu),
        patch.object(ctl, "stop_own", stop),
        ctl.LiveWindow(root, None) as line,
    ):
        try:
            ctl.launch(
                root,
                [sys.executable, "-IB", "-c", code, str(root / "child-ready")],
                sample(),
                "cpu-fixture-only",
                line,
            )
        except IntegrityError:
            pass
    alert = load(root / "ALERT.json")
    elapsed = time.monotonic() - started
    require(
        (root / "child-ready").exists()
        and len(pids) == 1
        and pids[0].poll() == -signal.SIGTERM,
        "CPU child not released",
    )
    require(
        alert["ok"] and alert["returned"] - alert["decision"] < 10,
        "CPU release failure",
    )
    expected = {
        "lost": "sensor heartbeat lost",
        "hung": "sensor heartbeat lost",
        "alert": "synthetic request signal",
        "stop": "operator stop",
    }
    require(
        alert["reason"] == expected[mode] and elapsed < (3.6 if mode == "hung" else 2),
        "interrupt path or latency",
    )
    return {
        "mode": mode,
        "reason": alert["reason"],
        "elapsed": round(elapsed, 3),
        "gpu_test": False,
    }


def main():
    require(
        os.getenv("CUDA_VISIBLE_DEVICES") == ""
        and os.getenv("NOTIFY_SOCKET")
        and os.getenv("WATCHDOG_USEC") == "6000000",
        "isolated CPU-only user unit required",
    )
    root = Path(sys.argv[1])
    root.mkdir(mode=0o700)
    ctl.notify("READY=1")
    checks = []
    for mode in ["lost", "hung", "alert", "stop"]:
        ctl.notify("WATCHDOG=1")
        checks.append(drill(root, mode))
        save(root / "checks.json", checks)


if __name__ == "__main__":
    main()
