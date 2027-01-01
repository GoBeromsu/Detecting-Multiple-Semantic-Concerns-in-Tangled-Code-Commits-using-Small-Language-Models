"""Process-level GPU usage view. Account history is in memory only."""

from __future__ import annotations

import json
import shutil
import sys
import time
from collections import deque
from pathlib import Path


def clock(t):
    return time.strftime("%m/%d %H:%M:%S", time.gmtime(t + 32400))


def chart(trend, now, n, idx):
    bins = [None] * n
    for obs in trend:
        j = int((now - obs[0]) * n / 600)
        if 0 <= j < n:
            bins[-1 - j] = max(bins[-1 - j] or 0, obs[idx])
    return "".join(
        " " if v is None else "·" if not v else "▁▂▃▄▅▆▇█"[min(7, int(v * 8 / 100))]
        for v in bins
    )


def render(d, trend, seen, changes, start):
    w, h = shutil.get_terminal_size()
    w = max(30, w - 5)
    now = d["at"]
    users = d["owners"]
    lines = []

    def add(s="", c=252):
        lines.append(f"\033[38;5;{c}m  {s[:w]}\033[0m")

    def section(label, extra):
        add()
        add(
            label + "  " + "─" * max(0, w - len(label) - len(extra) - 4) + "  " + extra,
            81,
        )
        add()

    section("01   GPU PROCESS OWNERS", clock(now) + " KST")
    add("ACCOUNT           JOBS     VRAM MiB    % OF CAPACITY       PID / MiB", 245)
    if not users:
        add(
            "No GPU processes reported. This does not establish that the service is idle.",
            84,
        )
    changed = not trend or trend[-1][0] != now
    for name, jobs in sorted(users.items(), key=lambda x: x[0] == "beomsu"):
        mem = sum(v for _, v in jobs) if all(v is not None for _, v in jobs) else None
        value = (
            f"{mem:9,}          {mem / d['total']:6.1%}"
            if mem is not None
            else "      N/A             N/A"
        )
        detail = "    ".join(
            f"{pid} / {v if v is not None else '?'}" for pid, v in jobs
        )
        add(
            f"{name:<18}{len(jobs):4}    {value}           {detail}",
            84 if name == "beomsu" else 215,
        )
        if changed:
            first, last, peak, n = seen.get(name, (now, now, None, 0))
            seen[name] = (
                first,
                now,
                max(peak or 0, mem) if mem is not None else peak,
                n + 1,
            )
    add()
    add(
        "A service account can represent several clients. Account memory share is measured against total VRAM.",
        245,
    )
    section("02   ACCOUNT HISTORY", "since " + clock(start))
    add(
        "ACCOUNT           FIRST SEEN         LAST SEEN         PEAK MiB    SAMPLES      STATE",
        245,
    )
    for name, (first, last, peak, n) in sorted(seen.items(), key=lambda x: -x[1][1])[
        :10
    ]:
        amount = f"{peak:8,}" if peak is not None else "     N/A"
        add(
            f"{name:<18}{clock(first)}    {clock(last)}    {amount}    {n:7}      "
            + ("active" if name in users else "ended")
        )
    if not seen:
        add("No observed GPU processes in this window.", 245)
    if changed:
        current = {(u, p) for u, ps in users.items() for p, _ in ps}
        prev = trend[-1][-1] if trend else set()
        for a, b, tag in ((current, prev, "+"), (prev, current, "−")):
            for u, p in sorted(a - b):
                changes.appendleft(f"{clock(now)}    {tag}    {u:<19} PID {p}")
        trend.append(
            (
                now,
                d["gpu"],
                100 * d["used"] / d["total"],
                100 * d["power"] / d["limit"],
                d["temp"],
                current,
            )
        )
    section("03   ACTIVITY", "10 min   /   peak per bin")
    for idx, label, c in [
        (1, "GPU %", 81),
        (2, "VRAM %", 141),
        (3, "POWER %", 215),
        (4, "TEMP °C", 150),
    ]:
        add(f"{label:<10}" + chart(trend, now, w - 10, idx), c)
        add()
    add("          -10m" + "─" * max(0, w - 17) + "now", 245)
    add(
        "          Blanks are unmeasured. A dot indicates a measured zero. Power is relative to the GPU limit.",
        245,
    )
    section("04   CONTEXT CHANGES", "2s samples   /   KST")
    if not changes:
        add("Waiting for a GPU process to appear.", 245)
    for item in changes:
        add(item)
    return "\033[?25l\033[H" + "\033[K\r\n".join(lines[: h - 1]) + "\033[K\033[J"


def main(root):
    trend = deque(maxlen=640)
    seen = {}
    changes = deque(maxlen=14)
    start = time.time()
    while time.time() < 1798934400:
        try:
            d = json.loads((root / "display.json").read_text())
            if not 0 <= time.time() - d["at"] < 8:
                raise ValueError("stale")
            print(render(d, trend, seen, changes, start), end="", flush=True)
        except (OSError, ValueError, KeyError, TypeError):
            print(
                "\033[H\033[J  GPU TELEMETRY UNAVAILABLE   /   ownership unknown",
                flush=True,
            )
        time.sleep(2)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
