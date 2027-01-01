"""Run only CPU-only synthetic termination tests in an owned child process group."""

import os
import subprocess
import sys
import time
import uuid

from .common import require
from .guard import observe
from .supervisor import member, stop_own


def main():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CUDA must be disabled")
    for ignore in (False, True):
        run = uuid.uuid4().hex
        child = (
            "import time,signal;"
            + ("signal.signal(signal.SIGTERM,signal.SIG_IGN);" if ignore else "")
            + 'print("ready",flush=True);time.sleep(12)'
        )
        p = subprocess.Popen(
            [sys.executable, "-I", "-c", child],
            env={"C32_RUN": run, "CUDA_VISIBLE_DEVICES": ""},
            start_new_session=True,
            stdout=subprocess.PIPE,
        )
        require(
            p.stdout is not None and p.stdout.readline() == b"ready\n", "test readiness"
        )
        require(
            member(p.pid, p.pid, run) and not member(p.pid, p.pid, "other"),
            "owner match",
        )
        result = stop_own(p, run, 10, reader=lambda: (set(), 10, 20))
        require(result["ok"] and ("SIGKILL" in result) == ignore, "CPU shutdown test")
        p.wait(timeout=2)
        print(
            "CPU only",
            p.returncode,
            round(float(result["returned"]) - float(result["decision"]), 3),
        )
    from pathlib import Path

    try:
        from .telemetry import socket_watch

        with socket_watch() as watch:
            observe(Path.cwd(), lambda p: False, time.monotonic(), watch)
    except Exception as e:
        raise RuntimeError("live telemetry unavailable") from e
    else:
        print("Live telemetry available, further tests required")


if __name__ == "__main__":
    main()
