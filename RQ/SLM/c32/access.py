"""Local account session summary. Keep names in memory. Never read lastlog hosts."""

import os
import platform
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path


def run(*args):
    return subprocess.check_output(
        args, text=True, timeout=2, stderr=subprocess.DEVNULL
    ).splitlines()


def sessions(socket):
    monitors = set(run("tmux", "-L", socket, "list-clients", "-F", "#{client_tty}"))
    current = {}
    for path in Path("/run/systemd/sessions").iterdir():
        sid = path.name
        if not sid.isalnum():
            continue
        try:
            info = run(
                "loginctl",
                "show-session",
                sid,
                "-p",
                "Name",
                "-p",
                "Timestamp",
                "-p",
                "TTY",
                "-p",
                "Service",
                "-p",
                "State",
                "-p",
                "Class",
            )
        except subprocess.CalledProcessError:
            if not path.exists():
                continue
            raise
        d = dict(item.split("=", 1) for item in info)
        if not d["Class"].startswith("user"):
            continue
        label = "view" if "/dev/" + d["TTY"] in monitors else d["Service"][:6]
        current[sid] = (
            d["Name"],
            label,
            d["Timestamp"][9:20].replace("-", "/"),
            d["State"],
        )
    return current


def last():
    # This host uses the Linux x86_64 292-byte lastlog ABI. Only pread ll_time.
    log = Path("/var/log/lastlog")
    fd = None
    try:
        if (
            platform.machine() == "x86_64"
            and log.is_file()
            and log.stat().st_size % 292 == 0
        ):
            try:
                fd = os.open(log, os.O_RDONLY)
            except OSError:
                pass
        for line in Path("/etc/passwd").read_text().splitlines():
            a = line.split(":")
            uid = int(a[2])
            if not 1000 <= uid < 60000 or a[-1].endswith(("false", "nologin")):
                continue
            value = "unknown"
            if fd is not None:
                b = os.pread(fd, 4, 292 * uid)
                when = int.from_bytes(b, "little")
                if not when:
                    value = "no record"
                elif when <= time.time() + 5 and len(b) == 4:
                    value = time.strftime("%y/%m/%d %H:%M", time.localtime(when))
            yield a[0], value
    finally:
        if fd is not None:
            os.close(fd)


def show(snapshot, events):
    w, h = shutil.get_terminal_size()
    w = max(16, w - 3)
    lines = []

    def add(s="", c=252):
        lines.append(f"\033[38;5;{c}m {s[:w]}\033[0m")

    def title(label):
        add()
        add(label + "  " + "─" * max(0, w - len(label) - 2), 81)
        add()

    live = {k: v for k, v in snapshot.items() if v[3] in ("active", "online")}
    others = {v[0] for v in live.values() if v[0] != "beomsu"}
    title("ACCESS   " + time.strftime("%H:%M:%S KST"))
    add(f"{len(live)} live   ·   {len(others)} other users", 215 if others else 84)
    title("01   SESSIONS   /   KST")
    size = min(16, max(5, w - 19))
    add(f"{'USER':<{size}} {'TYPE':<6} FROM", 245)

    def section(states):
        for name, label, t, state in sorted(
            snapshot.values(), key=lambda x: x[0] == "beomsu"
        ):
            if state not in states:
                continue
            if len(name) > size:
                add(name)
            add(
                f"{name if len(name) <= size else '':<{size}} {label:<6} {t}",
                215 if name != "beomsu" else 252,
            )

    section(("active", "online"))
    if not live:
        add("No live sessions", 245)
    title("02   LAST LOGIN   /   KST")
    for name, when in last():
        add(f"{name:<{max(9, w - 14)}}{when}")
    add()
    add("TTY history can be incomplete.", 245)
    title("03   CLOSING")
    section(("closing",))
    if not any(x[3] == "closing" for x in snapshot.values()):
        add("None", 245)
    title("04   CHANGES   /   5s")
    for item in events:
        add(item)
    if not events:
        add("Watching for changes ...", 245)
    add()
    add("+ joined    - left", 245)
    add("view = monitoring client", 245)
    add("GPU owners shown in F3.", 245)
    return "\033[?25l\033[H" + "\033[K\r\n".join(lines[: h - 1]) + "\033[K\033[J"


def main(socket):
    os.environ.update(TZ="Asia/Seoul", LC_ALL="C")
    time.tzset()
    events = deque(maxlen=9)
    prev = None
    while time.time() < 1798934400:
        try:
            snapshot = sessions(socket)
            live = {k: v for k, v in snapshot.items() if v[3] in ("active", "online")}
            if prev is not None:
                for a, b, tag in [(prev, live, "+"), (live, prev, "-")]:
                    for k in b.keys() - a.keys():
                        name, label, *_ = b[k]
                        events.appendleft(
                            f"{time.strftime('%H:%M:%S')} {tag} {name}  {label}"
                        )
            prev = live
            print(show(snapshot, events), end="", flush=True)
        except (OSError, LookupError, ValueError, subprocess.SubprocessError) as e:
            print("\033[H\033[JAccess data unavailable", type(e).__name__, flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main(sys.argv[1])
