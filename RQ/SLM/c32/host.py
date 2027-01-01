import os
import shutil
import time
from pathlib import Path


def sample():
    cpu = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    io = [0, 0]
    for line in Path("/proc/diskstats").read_text().splitlines():
        a = line.split()
        if Path("/sys/block", a[2]).exists() and a[2].startswith(("sd", "nvme")):
            io[0] += int(a[5]) * 512
            io[1] += int(a[9]) * 512
    net = [0, 0]
    for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
        a = line.split()
        if a[0].startswith(("en", "wl")):
            net[0] += int(a[1])
            net[1] += int(a[9])
    return time.monotonic(), cpu, io + net


if __name__ == "__main__":
    prev = sample()
    while time.time() < 1798934400:
        time.sleep(2)
        t, c, b = sample()
        delta = [x - y for x, y in zip(c, prev[1])]
        rates = [(x - y) / (t - prev[0]) / 2**20 for x, y in zip(b, prev[2])]
        prev = t, c, b
        total = max(1, sum(delta))
        mem = {
            a[0][:-1]: int(a[1]) / 2**20
            for a in map(str.split, Path("/proc/meminfo").read_text().splitlines())
        }
        w, h = shutil.get_terminal_size()
        out = []

        def line(s="", color=252, *, out=out, w=w):
            out.append(f"\033[38;5;{color}m {s[: w - 3]}\033[0m")

        def gauge(label, used, cap, *, w=w, line=line):
            r = used / max(cap, 0.01)
            n = max(4, min(34, w - 30))
            k = round(n * r)
            line(
                f"{label:8} "
                + k * "━"
                + (n - k) * "·"
                + f" {r:4.0%} {cap - used:6.1f} free",
                203 if r > 0.9 else 215 if r > 0.8 else 84,
            )

        line(
            "HOST    "
            + time.strftime("%H:%M:%S KST", time.gmtime(time.time() + 32400)),
            81,
        )
        line()
        line(
            f"{os.cpu_count()} CPUs   Load   "
            + "  ".join(f"{v:.2f}" for v in os.getloadavg())
        )
        line(
            f"CPU {100 * (1 - (delta[3] + delta[4]) / total):5.1f}%   I/O wait {100 * delta[4] / total:.1f}%"
        )
        line()
        line("MEMORY & DISK   /   GiB", 81)
        for a, key in [("RAM", "MemAvailable"), ("Swap", "SwapFree")]:
            cap = mem["MemTotal" if a == "RAM" else "SwapTotal"]
            gauge(a, cap - mem[key], cap)
        for a, path in [
            ("Root", "/"),
            ("Shared", "/dev/shm"),
            ("Elements", "/media/LOCAL_OWNER/Elements"),
        ]:
            if not os.path.ismount(path):
                line(a + " offline", 203)
                continue
            d = shutil.disk_usage(path)
            gauge(a, d.used / 2**30, (d.used + d.free) / 2**30)
        line()
        line("THROUGHPUT   /   MiB per s", 81)
        line("Disk   R {:7.2f}   W {:7.2f}".format(*tuple(rates[:2])))
        line("LAN    ↓ {:7.2f}   ↑ {:7.2f}".format(*tuple(rates[2:])))
        line()
        line("STALLS   /   10s average", 81)
        for name in ("cpu", "memory", "io"):
            path = Path("/proc/pressure") / name
            if path.exists():
                line(f"{name.upper():8} {path.read_text().split()[1].split('=')[1]}%")
        print(
            "\033[H" + "\033[K\r\n".join(out[: h - 1]) + "\033[K\033[J",
            end="",
            flush=True,
        )
