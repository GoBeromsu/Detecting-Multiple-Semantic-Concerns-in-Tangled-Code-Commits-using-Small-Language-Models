"""Orca display. Read-only: no prompt, model output, IP or worker control."""

from __future__ import annotations

import os
import shutil
import sys
import time
from collections import deque
from pathlib import Path

from .guard import NEW_UNTIL as NEW_JOBS
from .guard import RETURN_END as END
from .guard import TELEMETRY_ERRORS
from .monitor import kst, read, sample, update

TEAL, ICE, LIME, GOLD, RED, LILAC, MUTED = 86, 117, 150, 215, 210, 147, 247


def age(t):
    if t is None:
        return "—"
    return f"{int(t // 3600):02}:{int(t % 3600 // 60):02}:{int(t % 60):02}"


def value(x):
    return "—" if x is None else str(x)


def delta(hour):
    return (
        "—"
        if hour["done"] is None or hour["base"] is None
        else f"{hour['done'] - hour['base']:+d}"
    )


def render(page, d, width=None, height=None, stamp=None):
    cols, lines = shutil.get_terminal_size()
    w = max(18, (width or cols) - 4)
    h = height or lines
    out = []

    def row(s="", color=252, bg=0):
        s = "".join(c for c in s if c.isprintable())
        if len(s) > w:
            s = s[: w - 1] + "…"
        shade = f";48;5;{bg}" if bg else ""
        out.append(f"  \033[38;5;{color}{shade}m{s.ljust(w)}\033[0m")

    def pair(a, b):
        if len(a) + len(b) + 1 > w:
            return a
        return a + " " * (w - len(a) - len(b)) + b

    def title(a, b=""):
        row()
        row(pair("  " + a, "  " + b + "  "), 122, 23)

    def bar(name, ratio, hint, col):
        length = max(4, w - 12 - len(hint))
        n = round(length * min(1, max(0, ratio)))
        row(f"  {name:<7}" + n * "━" + (length - n) * "·" + "  " + hint, col)

    now = stamp or time.time()
    s = d["state"]
    o = d["ollama"]
    counts = s.get("counts")
    total = sum(counts) if counts is not None else None
    stale = not 0 <= now - d["at"] < 8
    held = o["status"] != "available" or bool(o.get("connections") or o.get("other"))
    progress = "—" if total is None else f"{total:,} / 888     {total / 8.88:5.1f}%"
    alert = s.get("alert")
    if stale:
        stage = (
            "STALE    Last sample "
            + kst(d["at"])
            + "   /   values below are historical"
        )
    elif alert:
        stage = "STOP     " + alert
    elif now >= END - 3600:
        stage = "CLOSED   Compute window ended"
    elif held:
        stage = "HOLD     Ollama TCP    /   " + (
            o["status"] if o["status"] != "available" else "connection detected"
        )
    elif s.get("supervisor") == "active":
        stage = "RUN      " + s.get("phase", "worker")
    elif s.get("supervisor") == "continuous":
        stage = "NEXT     " + s["phase"] + "    /   live observation continued"
    elif s.get("idle") is not None:
        stage = f"IDLE     {s['phase']}    /   {s['idle']:3} of 300 s observed"
    elif now >= NEW_JOBS:
        stage = "CLOSED   No new starts allowed"
    else:
        stage = "CHECK    " + s.get("phase", "Preflight")
    row()
    row(
        pair("  EMSE    /    C3.2     ·     " + page.upper(), kst(d["at"]) + " KST  "),
        231,
        24,
    )
    row("  " + stage, RED if stale or alert else GOLD if held else ICE)
    if stale:
        row("  Last recorded totals only. Check the Overview collector.", MUTED)
        row("  Saved    " + progress)
        return "\033[?25l\033[H" + "\033[K\r\n".join(out[: h - 1]) + "\033[K\033[J"
    if page in ("Overview", "Experiment"):
        title("01   HUNK RECOVERY", progress)
        if w >= 69:
            row(
                "  Qwen3.6-27B          A           B           C          Total     Done",
                MUTED,
            )
        else:
            row("  27B             A     B     C     /148", MUTED)
        for i, name in enumerate(("Base", "Detection LoRA")):
            a = counts[3 * i : 3 * i + 3] if counts is not None else None
            part = f"  {name:<18}"
            if not a:
                part += "waiting for ledger"
            elif w >= 69:
                part += (
                    "".join(f"{x:3}/148     " for x in a)
                    + f"{sum(a):4}/444   {sum(a) / 4.44:5.1f}%"
                )
            else:
                part += "".join(f"{x:3}   " for x in a)
            row(part, ICE if not i else LIME)
        if w >= 69:
            row(
                "  A   Message + hunks       B   A + count       C   A + detected types",
                MUTED,
            )
        else:
            row("  A plain    B + count    C + types", MUTED)
        row()
        row(
            pair(
                "  Output failures  " + value(s.get("failures")),
                "Local recovery  " + value(s.get("recovered")) + " / 888  ",
            )
        )
        row(
            pair("  " + s.get("phase", "—"), "ETA  " + (s.get("eta") or "—") + "  "),
            GOLD if held else TEAL,
        )
        if page == "Experiment":
            title("02   CELL DETAIL", "saved includes terminal output failures")
            row(
                "  Model / arm          Saved   Valid    Fail    Limit   Missing   Duplicate    Median      tok/s       Peak alloc",
                MUTED,
            )
            for index, label in enumerate(
                (
                    "Base A",
                    "Base B",
                    "Base C",
                    "Detection A",
                    "Detection B",
                    "Detection C",
                )
            ):
                r = s.get("cells", {}).get(label)
                if not r:
                    row(
                        f"  {label:<18}      —       —       —        —         —           —         —          —           —",
                        MUTED,
                    )
                    continue
                row(
                    f"  {label:<18}{r['n']:7}{r['valid']:8}{r['fail']:8}{r['limit']:9}{r['missing']:10}{r['dup']:12}   "
                    f"{r['seconds']:7.2f}s  {r['speed']:9.1f}     {r['peak']:7,} MiB",
                    ICE if index < 3 else LIME,
                )
            title("FIXED DESIGN", s.get("run_id", "—"))
            for msg in s.get("design", []):
                row("  " + msg)
            title("03   QUALIFICATION", "no test cases used for warmup")
            for msg in s.get("qualification", []):
                row("  " + msg)
            for line in s.get("checks", []):
                row("  " + line, ICE)
            title("04   LOCAL SCORING", "Q1 primary   /   Q2 + Q3 secondary")
            for msg in s.get("evaluation", []):
                row("  " + msg)
        else:
            title("02   CPU VERIFICATION", s.get("ref", "—"))
            for msg in s.get("cpu", []):
                row("  " + msg)
            row(
                "  " + s.get("tests", "Tests pending"), LIME if s.get("passed") else ICE
            )
    if page in ("Overview", "GPU"):
        title(
            ("03   " if page == "Overview" else "") + "BLACKWELL   /   RTX PRO 6000",
            f"{d['temp']:.0f}°C     {d['power']:.1f} / {d['limit']:.0f} W",
        )
        bar("GPU", d["gpu"] / 100, f"{d['gpu']:.0f}%  util", TEAL)
        bar(
            "VRAM",
            d["used"] / d["total"],
            f"{d['used']:,.0f} used    {d['free']:,.0f} MiB free",
            LILAC,
        )
        owners = d["owners"]
        if not owners:
            row("  No GPU processes reported by NVIDIA", MUTED)
        for u, jobs in list(owners.items())[: 3 if page == "Overview" else 2]:
            row(
                "  "
                + u
                + "    "
                + "   ".join(f"PID {pid}  {value(m)} MiB" for pid, m in jobs),
                GOLD,
            )
        disk = f"{d['disk'] / 1024:.2f} TiB" if d.get("disk") is not None else "offline"
        row(
            f"  RAM {d['ram']:.1f} GiB free    Swap {d['swap']:.2f} GiB used    HDD {disk} free"
        )
        if page == "GPU":
            row(
                f"  Core  {d['clocks'][0]}      Memory  {d['clocks'][1]}     ECC uncorrectable  {d['ecc']}"
            )
            row("  Clock constraints   " + (", ".join(d["reasons"]) or "none reported"))
            row(
                f"  Linux {d['os']}     Root free {d['root']:.1f} GiB     NVIDIA process memory can exclude driver reservations.",
                MUTED,
            )
    if page in ("Overview", "Experiment"):
        title(
            ("04" if page == "Overview" else "05") + "   SHARED GPU SAFETY",
            "display 2s   /   guard 1s when armed",
        )
        row(
            f"  Ollama TCP  :11434      Established {value(o.get('connections'))}    Other {value(o.get('other'))}    Listen {value(o.get('listeners'))}",
            GOLD if held else TEAL,
        )
        row(
            pair(
                "  Idle  " + ("—" if held else value(s.get("idle"))) + " / 300 s",
                "Supervisor   " + s.get("supervisor", "not armed") + "  ",
            )
        )
        row(
            pair(
                "  Start before  Jan 02 19:00 KST",
                "Remaining   " + age(max(0, NEW_JOBS - now)) + "  ",
            ),
            MUTED,
        )
        row("  Compute ends  Jan 03 08:00 KST      Return by 09:00 KST", MUTED)
        if s.get("window"):
            label = "continued" if s.get("carried") else "new observation"
            row(
                f"  Sensor {s['window'][:8]}   {s['samples']:,} samples     {label}    /    reset on gaps",
                ICE,
            )
        row(
            "  Last release   " + s.get("release", "—"),
            LIME if s.get("release") else MUTED,
        )
        row(
            "  Stop at   VRAM ≤18,000 MiB   RAM ≤9 GiB   Swap Δ>128 MiB   Thermal risk",
            MUTED,
        )
        row(
            "  Disk ≤18 GiB   No progress 20 min   Heartbeat ≥3 s   Auto resume off",
            MUTED,
        )
        title("LAST SAVED CASE", s.get("last", "none yet"))
        if s.get("current"):
            row("  Active   " + s["current"] + "   /   " + age(s.get("age")))
        for line in s.get(
            "detail",
            ["  Input  —     Output  —     Coverage  —     P50 / P95  —     tok/s  —"],
        ):
            row(line, 250)
    if page == "Training":
        title("GROUPING LoRA    /    OPTIONAL", "after 888 recovered and scored")
        for line in s.get("train", []):
            row("  " + line)
        title("CHECKPOINTS", "dedicated training run only")
        train = s.get("train_progress", {})
        row(
            "  Epoch  "
            + value(train.get("epoch"))
            + " / 5       Step  "
            + value(train.get("step"))
            + " / 860   (planned)"
        )
        row(
            "  Loss   "
            + value(train.get("loss"))
            + "           LR   "
            + value(train.get("learning_rate"))
        )
        row("  Last checkpoint   " + value(train.get("checkpoint")))
        row(
            "  Restore proof     "
            + s.get("restore", "unverified    /    automatic resume disabled"),
            GOLD,
        )
        title("HELD-OUT EVALUATION", "444 optional requests")
        row(
            "  A   "
            + value(s.get("group_counts", [None] * 3)[0])
            + " / 148     B   "
            + value(s.get("group_counts", [None] * 3)[1])
            + " / 148     C   "
            + value(s.get("group_counts", [None] * 3)[2])
            + " / 148"
        )
    if page in ("Overview", "Events", "Experiment", "GPU") and d.get("hours"):
        r = d["hours"][0]
        title(
            "HOURLY REPORT    /    KST",
            kst(r["bucket"])[:11] + "   ·   " + str(r["n"]) + " samples",
        )
        row(
            f"  Saved {delta(r)}    GPU avg {r['gpu_sum'] / r['n']:.1f}%    Peak {r['peak']:.0f}%    VRAM peak {r['used']:,.0f} MiB",
            ICE,
        )
        row(
            f"  Min RAM {r['ram']:.1f} GiB    Max {r['temp']:.0f}°C    Gaps {r['gaps']}    Context samples {r['owners']}",
            MUTED,
        )
        if page == "Overview":
            row(
                "  Next report   "
                + kst(r["bucket"] + 3600)[6:11]
                + "    /    F6 shows hourly history",
                MUTED,
            )
        elif page in ("Events", "Experiment"):
            row()
            row(
                "  Hour (KST)    Saved  Change  Failed   Local    GPU avg / peak   VRAM peak   Min RAM   Gaps   Source gaps / samples     TCP busy",
                MUTED,
            )
            for r in d["hours"][:24]:
                row(
                    f"  {kst(r['bucket'])[:11]}   {value(r['done']):>5}   {delta(r):>5}   {value(r['failed']):>5}   {value(r['recovered']):>5}     {r['gpu_sum'] / r['n']:4.1f}% / {r['peak']:3.0f}%    {r['used']:6,.0f} MiB   {r['ram']:4.1f} GiB   {r['gaps']:3}         {r['unavailable']} / {r['n']}            {value(r.get('tcp_busy'))}"
                )
            row(
                "  The first and current hour can be partial. Missing samples never count as idle.",
                MUTED,
            )
    if page in ("Overview", "Events", "Experiment"):
        title("RECENT CHANGES", "KST")
        for event in d.get("events", [])[: 7 if page == "Overview" else 36]:
            row("  " + (event[6:] if page == "Overview" else event), 250)
    return "\033[?25l\033[H" + "\033[K\r\n".join(out[: h - 1]) + "\033[K\033[J"


def main(page, root):
    os.umask(0o077)
    path = root / "display.json"
    hist = read(root / "hours.json")
    if hist.get("run") != read(root / "status.json").get("run_id"):
        hist = {}
    events = deque(hist.get("events", []), maxlen=64)
    prev = read(path)
    if prev.get("state", {}).get("run_id") != hist.get("run"):
        prev = {}
    hours = prev.get("hours", hist.get("hours", []))
    while time.time() < END:
        start = time.monotonic()
        try:
            if page == "Overview":
                d = sample(root)
                update(root, d, prev, hours, events)
                prev = d
            else:
                d = read(path)
            print(render(page, d), end="", flush=True)
        except TELEMETRY_ERRORS as e:
            print(
                "\033[H\033[J  TELEMETRY UNAVAILABLE    " + type(e).__name__, flush=True
            )
        time.sleep(max(0.25, 2 - (time.monotonic() - start)))
    print(
        "\033[?25h\033[H\033[J   Monitoring window closed. All times KST.", flush=True
    )


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
