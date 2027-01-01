"""Passive port 11434 observation. No HTTP probes, socket addresses or payload storage."""

from __future__ import annotations

import json
import os
import select
import subprocess
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO

OLLAMA_PORT = 11434
TCP_TABLES = Path("/proc/net")


@dataclass(frozen=True, slots=True)
class TCPState:
    listeners: int
    connections: int
    other: int

    @property
    def quiet(self) -> bool:
        return self.listeners > 0 and not (self.connections or self.other)


def sockets(port: int = OLLAMA_PORT, directory: Path = TCP_TABLES) -> TCPState:
    """Read only the local port and state. Every non-listening state blocks."""
    counts = [0, 0, 0]
    suffix = f":{port:04X}"
    for table in ("tcp", "tcp6"):
        with (directory / table).open(encoding="ascii") as stream:
            if "local_address" not in stream.readline():
                raise ValueError("TCP source unavailable")
            for row in stream:
                fields = row.split(None, 4)
                if len(fields) < 5:
                    raise ValueError("invalid socket table")
                if fields[1].endswith(suffix):
                    state = fields[3]
                    counts[0 if state == "0A" else 1 if state == "01" else 2] += 1
    return TCPState(*counts)


def tcp_status() -> dict[str, str | int]:
    try:
        state = sockets()
    except (OSError, ValueError):
        return {"status": "unavailable"}
    return {
        "status": "available" if state.listeners else "listener missing",
        **asdict(state),
    }


class SignalLost(RuntimeError):
    """Observed activity or loss of the event source forces the guarded job to stop."""


@dataclass
class TCPWatch:
    port: int
    events: IO[bytes]

    def verify(self, wait: float = 0) -> TCPState:
        if select.select([self.events], [], [], max(0, wait))[0]:
            # Only readiness matters. Consume one byte at most, never parse peer data.
            if os.read(self.events.fileno(), 1):
                raise SignalLost("TCP socket event")
            raise SignalLost("TCP event monitor closed")
        state = sockets(self.port)
        if not state.listeners:
            raise SignalLost("TCP listener lost")
        if not state.quiet:
            raise SignalLost("TCP connection")
        return state

    def until(self, deadline: float) -> None:
        while (left := deadline - time.monotonic()) > 0:
            _ = self.verify(min(0.2, left))


@contextmanager
def socket_watch(port: int = OLLAMA_PORT) -> Generator[TCPWatch, None, None]:
    """Start before the idle interval. Keep the same event stream across worker launch."""
    with subprocess.Popen(
        ["stdbuf", "-oL", "ss", "-E", "-ntH", f"sport = :{port}"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    ) as process:
        try:
            if process.stdout is None:
                raise SignalLost("TCP observation pipe unavailable")
            source = TCPWatch(port, process.stdout)
            _ = source.verify(0.1)
            if process.poll() is not None:
                raise SignalLost("TCP event monitor exited")
            yield source
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    process.kill()


if __name__ == "__main__":
    print(json.dumps(tcp_status()))
