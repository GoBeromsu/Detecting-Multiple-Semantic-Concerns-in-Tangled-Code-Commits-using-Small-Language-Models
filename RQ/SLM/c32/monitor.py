"""Read-only monitor inputs. Persist aggregate hourly samples and status transitions."""

from __future__ import annotations

import json
import os
import platform
import pwd
import shutil
import subprocess
import time
from pathlib import Path
from xml.etree import ElementTree as ET

from .telemetry import tcp_status
from .thermal import read_heat


def kst(t):
    return time.strftime("%m/%d %H:%M:%S", time.gmtime(t + 32400))


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def state(root, now=None):
    s = read(root / "status.json")
    if not s:
        return {"phase": "Status unavailable", "alert": "No run selected"}
    run = s["run_id"]
    if not run or Path(run).name != run or run in (".", ".."):
        raise ValueError("run id")
    folder = root.parent / "outputs" / "c32" / run
    counts = read(folder / "counts.json")
    if counts:
        s.update(
            {
                k: v
                for k, v in counts.items()
                if k
                in (
                    "counts",
                    "last_update",
                    "last",
                    "detail",
                    "failures",
                    "eta",
                    "cells",
                    "group_counts",
                    "group_failures",
                )
            }
        )
    current = read(folder / "progress.json")
    hb = read(folder / "heartbeat.json")
    idle = read(folder / "idle.json")
    if now is None:
        now = time.time()
    s["idle"] = (
        min(300, idle["idle"]) if idle and 0 <= now - idle["stamp"] < 3 else None
    )
    fresh = hb and 0 <= now - hb["stamp"] < 3
    release = read(folder / "latest-release.json")
    alert = read(folder / "ALERT.json")
    if release:
        seconds = release["returned"] - release["decision"]
        s["release"] = (
            f"{release['run']['stage']}   {seconds:.2f}s    {release['free']:,} MiB free"
        )
    if s["idle"] is not None and idle["stamp"] > max(
        hb.get("stamp", 0), release.get("stamp", 0)
    ):
        s.update(
            phase=idle["stage"],
            supervisor="continuous" if idle.get("carried") else "checking idle",
            eta=None,
        )
        s["samples"] = idle.get("samples")
        s["window"] = idle.get("window")
        s["carried"] = idle.get("carried", False)
    elif fresh and hb["stamp"] > max(release.get("stamp", 0), alert.get("stamp", 0)):
        s.update(
            phase=hb["run"]["stage"],
            supervisor="active",
            idle=300,
            window=hb.get("window"),
            samples=hb.get("samples"),
            carried=idle.get("carried", False),
        )
        if current and current.get("session") == hb.get("session"):
            s["phase"] = current["phase"]
            s["age"] = max(0, int(now - current["stamp"]))
            s["current"] = "  ".join(
                str(current[k])
                for k in ("model", "current", "arm", "I", "O")
                if k in current
            )
    else:
        s["idle"] = None
        s["eta"] = None
        if hb and hb["stamp"] > max(release.get("stamp", 0), alert.get("stamp", 0)):
            s.update(supervisor="heartbeat expired", alert="Check supervisor")
        elif release:
            s.update(supervisor="released", phase=release["run"]["stage"] + " verified")
    s["checks"] = []
    for model in ("base", "detect"):
        for label, key in (("dev", "development"), ("stress", "stress")):
            data = read(folder / f"{model}-{key}.json")
            if not data:
                continue
            for i, r in enumerate(data, 1):
                reason = ",".join(r.get("errors", [])) or r["end"]
                generated = r.get("tokens", r.get("produced"))
                s["checks"].append(
                    f"{model:<7} {label:<7} {i}   I {r['I']:5}    O {generated:4}/{r['O']:<4}   {r['seconds']:6.1f}s   "
                    f"min free {r['free_mib']:,} MiB    {reason}"
                )
    hold = read(folder / "hold.json")
    if (
        hold
        and not alert
        and hold["stamp"]
        > max(idle.get("stamp", 0), hb.get("stamp", 0), release.get("stamp", 0))
    ):
        s.update(
            alert=hold["stage"] + " / " + hold["detail"],
            supervisor="manual review",
            idle=None,
        )
    training = read(folder / "train-progress.json")
    if training:
        s["train_progress"] = {
            k: training.get(k)
            for k in ("epoch", "step", "loss", "learning_rate", "checkpoint", "stamp")
        }
    if (folder / "STOP").exists():
        s["alert"] = "Operator stop"
    if alert:
        s["alert"] = alert.get("reason", "interrupted")
        s["incident"] = alert.get("session")
        s["supervisor"] = "manual review"
        s["phase"] = alert.get("run", {}).get("stage", "interrupted")
        review = read(folder / "review-wait.json")
        if (
            review
            and review["session"] == s["incident"]
            and 0 <= now - review["stamp"] < 3
        ):
            s.update(
                supervisor="guard live, review",
                window=review["window"],
                samples=review["samples"],
            )
    if (folder / "BLOCKED").exists():
        s["alert"] = "Resource release unverified"
    return s


def gpu_sample():
    raw = subprocess.check_output(
        ["nvidia-smi", "-q", "-x", "-i", "0"], timeout=1.5, stderr=subprocess.DEVNULL
    )
    g = ET.fromstring(raw).find("gpu")

    if g is None:
        raise ValueError("GPU not visible")

    def metric(field):
        return float(g.findtext(field, "").split()[0])

    power = "gpu_power_readings/"
    if g.find(power + "instant_power_draw") is None:
        power = "power_readings/"
    procs = g.find("processes")
    if procs is None or (procs.text or "").strip():
        raise ValueError("unknown contexts")
    owners = {}
    for p in procs:
        pid = int(p.findtext("pid", ""))
        try:
            name = pwd.getpwuid(os.stat("/proc/" + str(pid)).st_uid).pw_name
        except (KeyError, OSError):
            name = "unknown"
        value = p.findtext("used_memory", "N/A").split()[0]
        owners.setdefault(name, []).append(
            [pid, int(value) if value.isdigit() else None]
        )
    s: dict[str, object] = {
        f: metric("fb_memory_usage/" + f) for f in ("used", "free", "total")
    }
    s.update(
        owners=owners,
        gpu=metric("utilization/gpu_util"),
        temp=metric("temperature/gpu_temp"),
        heat=read_heat(g),
        power=metric(
            power + ("instant_power_draw" if "gpu_" in power else "power_draw")
        ),
        limit=metric(
            power + ("current_power_limit" if "gpu_" in power else "power_limit")
        ),
    )
    s["clocks"] = [
        g.findtext("clocks/" + k, "N/A") for k in ("graphics_clock", "mem_clock")
    ]
    s["reasons"] = [
        x.tag.replace("clocks_event_reason_", "")
        for x in g.findall("clocks_event_reasons/*")
        if x.text == "Active"
    ]
    s["ecc"] = g.findtext("ecc_errors/volatile/dram_uncorrectable", "N/A")
    return s


def sample(root: Path):
    d = gpu_sample()
    mem = {
        a[0][:-1]: int(a[1]) / 2**20
        for a in map(str.split, Path("/proc/meminfo").read_text().splitlines())
    }
    disk = Path("/media/LOCAL_OWNER/Elements")
    o = dict(tcp_status(), stamp=time.time())
    d.update(
        at=int(time.time()),
        ollama=o,
        ram=mem["MemAvailable"],
        ramTotal=mem["MemTotal"],
        swap=mem["SwapTotal"] - mem["SwapFree"],
        disk=shutil.disk_usage(disk).free / 2**30 if disk.is_mount() else None,
        root=shutil.disk_usage("/").free / 2**30,
        state=state(root),
        os=platform.release(),
    )
    return d


def rollup(hours, d):
    at = d["at"]
    bucket = at // 3600 * 3600
    s = d["state"]
    count = sum(s["counts"]) if "counts" in s else None
    fresh = not hours or hours[0]["bucket"] != bucket
    if fresh:
        prior = hours[0] if hours and hours[0]["bucket"] == bucket - 3600 else None
        hours.insert(
            0,
            {
                "bucket": bucket,
                "n": 0,
                "start": at,
                "base": prior["done"] if prior else count,
                "peak": 0,
                "used": 0,
                "temp": 0,
                "ram": d["ram"],
                "free": d["free"],
                "gpu_sum": 0,
                "unavailable": 0,
                "owners": 0,
                "gaps": 0,
            },
        )
        del hours[48:]
    h = hours[0]
    if at - h.get("last", at) > 5:
        h["gaps"] += 1
    h.update(
        last=at,
        n=h["n"] + 1,
        done=count,
        failed=s.get("failures"),
        recovered=s.get("recovered"),
        peak=max(h["peak"], d["gpu"]),
        temp=max(h["temp"], d["temp"]),
        gpu_sum=h["gpu_sum"] + d["gpu"],
        used=max(h["used"], d["used"]),
        ram=min(h["ram"], d["ram"]),
        free=min(h["free"], d["free"]),
        unavailable=h["unavailable"] + int(d["ollama"]["status"] != "available"),
        owners=h["owners"] + int(bool(d["owners"])),
        tcp_busy=h.get("tcp_busy", 0)
        + int(bool(d["ollama"].get("connections") or d["ollama"].get("other"))),
        stage=s.get("phase", "unknown"),
    )
    return fresh


def update(root, d, prev, hours, events):
    s = d["state"]
    previous = prev.get("values", {})
    values = {
        "Run": s.get("run_id", "unknown"),
        "GPU contexts": str(sum(map(len, d["owners"].values()))),
        "Ollama TCP": (
            f"{d['ollama']['connections']} active  /  {d['ollama']['other']} other"
            if d["ollama"]["status"] == "available"
            else d["ollama"]["status"]
        ),
        "VRAM returned": s.get("release", "not measured"),
        "Stage": s.get("phase", "unknown"),
        "Supervisor": s.get("supervisor", "not armed"),
        "Alert": s.get("alert", "none"),
        "Local verification": s.get("tests", "pending"),
    }
    fresh = rollup(hours, d)
    if fresh and len(hours) > 1:
        last = hours[1]
        events.appendleft(
            f"{kst(d['at'])}   Hour closed          {last['done']} saved  /  GPU peak {last['peak']:.0f}%"
        )
    for k, v in values.items():
        if previous.get(k) != v:
            events.appendleft(f"{kst(d['at'])}   {k:<21}{v}")
    if fresh or previous != values or d["at"] // 60 != prev.get("at", 0) // 60:
        write(
            root / "hours.json",
            {"run": s.get("run_id"), "hours": hours, "events": list(events)},
        )
    d.update(values=values, events=list(events), hours=hours)
    write(root / "display.json", d)
