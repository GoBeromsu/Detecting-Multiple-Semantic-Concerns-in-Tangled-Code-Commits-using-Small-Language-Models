"""Orca's single-screen view. Consume existing files only. No requests, signals or writes."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from .stages import (
    END,
    Row,
    Step,
    clip,
    elapsed,
    mapping,
    number,
    read,
    stamp,
    timeline,
)

# A muted terminal palette, with shapes that carry the same information without colour.
FG = "cdd6f4"
DIM = "9399b2"
EDGE = "6c7086"
SKY = "89dceb"
MAUVE = "cba6f7"
LIME = "a6e3a1"
GOLD = "f9e2af"
RED = "f38ba8"
BLUE = "89b4fa"
PINK = "f5c2e7"
STATUS = {
    "완료": ("+", LIME),
    "진행": (">", GOLD),
    "차단": ("!", RED),
    "대기": ("·", DIM),
}
LEVELS = "▁▂▃▄▅▆▇█"
SHORT = (
    "유휴·점검",
    "GPU 반환",
    "감시기 소실",
    "TCP 경쟁",
    "Base 부하",
    "LoRA 부하",
    "Base 추론",
    "LoRA 추론",
    "회수·검증",
    "Q1 Q2 Q3 RI",
)


def metric(value: object) -> float | None:
    if (
        type(value) in (int, float)
        and isinstance(value, (float, int))
        and math.isfinite(value)
    ):
        return float(value)
    return None


def values(obj: object) -> list[object]:
    return cast(list[object], obj) if isinstance(obj, list) else []


def measure(value: object, unit: str = "", digits: int = 0) -> str:
    v = metric(value)
    return "—" if v is None else f"{v:,.{digits}f}{unit}"


def paint(s: str, color: str, bold: bool = False) -> str:
    r, g, b = bytes.fromhex(color)
    return f"\033[{'1;' if bold else ''}38;2;{r};{g};{b}m{s}\033[0m"


def graph(samples: list[float | None], top: float, width: int) -> str:
    def glyph(v: float | None) -> str:
        if v is None or top <= 0:
            return "┆"
        return LEVELS[max(0, min(7, round(7 * v / top)))]

    return "".join(glyph(v) for v in samples[-width:]).rjust(width)


def distribution(valid: int, failed: int, active: bool, width: int = 20) -> str:
    """Sizes are rounded. Exact totals and the running row are shown separately."""
    saved = valid + failed
    if min(valid, failed) < 0 or saved > 148:
        raise ValueError("cell out of range")
    filled = max(int(bool(valid)) + int(bool(failed)), round(width * saved / 148))
    filled = min(filled, width - int(saved < 148))
    fail = max(
        int(bool(failed)), min(filled - int(bool(valid)), round(width * failed / 148))
    )
    bar = "■" * (filled - fail) + "!" * fail + (">" if active and saved < 148 else "")
    return bar.ljust(width, "·")


def owner_summary(owners: object) -> list[str]:
    rows: list[str] = []
    if not isinstance(owners, dict):
        return ["점유 정보 미측정"]
    for user, processes in sorted(cast(Row, owners).items()):
        jobs = [values(entry) for entry in values(processes)]
        amounts = [metric(p[1]) if len(p) == 2 else None for p in jobs]
        mib = (
            measure(sum(x for x in amounts if x is not None), " MiB")
            if jobs and None not in amounts
            else "—"
        )
        rows.append(f"{user}  {len(jobs)} PID   {mib}")
    return rows or ["점유 프로세스 없음"]


@dataclass
class Trends:
    samples: deque[Row] = field(default_factory=lambda: deque(maxlen=60))

    def record(self, d: Row) -> None:
        at = number(d.get("at"))
        if not at:
            return
        if self.samples:
            delta = at - number(self.samples[-1].get("at"))
            if delta <= 0:
                return
            if delta > 3:
                for _ in range(min(60, max(1, round(delta / 2) - 1))):
                    self.samples.append({})
        self.samples.append(d)

    def line(self, key: str, top: float, width: int) -> str:
        return graph([metric(row.get(key)) for row in self.samples], top, width)


@dataclass
class Canvas:
    width: int
    height: int
    lines: list[str] = field(default_factory=list)

    @property
    def narrow(self) -> bool:
        return self.width < 90

    def row(self, s: str = "", color: str = FG, *, bold: bool = False) -> None:
        self.lines.append(paint(clip(s, self.width - 1).rstrip(), color, bold))

    def rule(self, title: str, meta: str = "") -> None:
        length = max(1, self.width - len(title) - len(meta) - 8)
        self.row("  " + title + "  " + "─" * length + "  " + meta, SKY, bold=True)

    def view(self) -> str:
        return (
            "\033[?25l\033[H"
            + "\r\n".join(x + "\033[K" for x in self.lines[: self.height - 1])
            + "\033[J"
        )


def plan(c: Canvas, steps: list[Step], now: float, description: str) -> int:
    done = sum(t.state == "완료" for t in steps)
    current = steps[done].name if done < len(steps) else "검증 완료"
    after = steps[done + 1].name if done + 1 < len(steps) else "—"
    color = STATUS[steps[done].state][1] if done < len(steps) else LIME
    c.row(
        f" EMSE C3.2  Qwen3.6 27B  {done:02}/10 완료  {stamp(now)} KST"
        if c.narrow
        else f"  EMSE   /   C3.2      Qwen3.6 27B       {done:02} / 10 단계 완료         {stamp(now)} KST",
        MAUVE,
        bold=True,
    )
    if c.width < 68 and len(steps) == len(SHORT):
        current = SHORT[done] if done < len(SHORT) else current
        after = SHORT[done + 1] if done + 1 < len(SHORT) else after
    if done == 10:
        c.row("  + 회수·채점 완료    GPU 반환 확인", color, bold=True)
    else:
        c.row(f"  > {current}    →    {after}", color, bold=True)
    notice = color == RED or description.startswith("!")
    c.row("  " + description, RED if notice else FG)
    c.row(
        " 단계 작업       상태 시작    경과   완료  기록"
        if c.width < 68
        else " 단계 작업                   상태   시작     경과     완료    기록"
        if c.narrow
        else "  단계  작업                      상태     시작       경과       완료       기록",
        EDGE,
    )
    for i, step in enumerate(steps, 1):
        marker, tint = STATUS[step.state]
        label = clip(step.name, 22 if c.narrow else 24)
        times = (
            stamp(step.start),
            elapsed(step.start, step.end or now),
            stamp(step.end),
        )
        detail = step.detail
        if c.narrow:
            detail = (
                detail.replace("반환 ", "")
                .replace("300s 통과", "300s")
                .replace("부하 통과", "통과")
            )
        if c.width < 68:
            label = clip(SHORT[i - 1], 11)
            times = (times[0][:5], times[1], times[2][:5])
        c.row(
            f" {marker}{i:02} {label} {step.state} {' '.join(times)} {detail}"
            if c.narrow
            else f" {marker}{i:02}    {label}  {step.state}   {'   '.join(times)}   {detail}",
            tint,
            bold=marker == ">",
        )
    return done


def matrix(c: Canvas, counts: Row, active: Row, done: int, blocked: bool) -> None:
    cells = mapping(counts.get("cells"))
    total = sum(int(number(n)) for n in values(counts.get("counts")))
    failed = int(number(counts.get("failures")))
    hint = (
        "A plain   B +count   C +types"
        if done < 6
        else f"{total}/888   {total / 8.88:5.1f}%   fail {failed}"
    )
    c.rule("HUNKS" if c.width < 68 else "HUNK RECOVERY", hint)
    c.row(
        " ■ 형식·ID 유효  ! 실패  > 생성  · 미실행"
        if c.narrow
        else "  ■ 형식·ID 유효   ! 출력 실패   > 생성 중   · 미실행       정답률은 회수 후 채점",
        DIM,
    )
    c.row(
        "   모델   저장/148 상태       유효 실패 초/건 tok/s"
        if c.narrow
        else "    모델          조건  저장 /148      상태                유효   실패    초/건   tok/s",
        EDGE,
    )
    for key, label, tone in (("base", "Base", BLUE), ("detect", "Detection", PINK)):
        for arm in "ABC":
            cell = mapping(cells.get(label + " " + arm))
            valid = int(number(cell.get("valid")))
            fail = int(number(cell.get("fail")))
            n = valid + fail
            if n != number(cell.get("n")):
                raise ValueError("cell mismatch")
            running = active.get("phase") == key and active.get("arm") == arm
            bar = distribution(valid, fail, running, 10 if c.narrow else 20)
            mark = ">" if running else " "
            speed = measure(cell.get("speed"), digits=1)
            seconds = measure(cell.get("seconds"), digits=1)
            name = ("LoRA" if key == "detect" else label) if arm == "A" else ""
            c.row(
                f" {mark} {name:<4} {arm} {n:3}/148 {bar}  {valid:3}  {fail:3} {seconds:>5} {speed:>5}"
                if c.narrow
                else f"  {mark} {name:<12}   {arm}    {n:3} /148     {bar}    {valid:3}    {fail:3}    {seconds:>5}   {speed:>5}",
                GOLD if running else tone,
                bold=running,
            )
    if done >= 8:
        c.row(f"  출력 유효 {total - failed}건   출력 실패 {failed}건", FG)
    elif done >= 6:
        eta = counts.get("eta", "10건부터 산출")
        if blocked:
            eta = "보류"
        elif counts.get("phase") == "recovered":
            eta = "재개 후 산출"
        elif done == 7 and counts.get("phase") != "detect":
            eta = "LoRA 10건부터 산출"
        c.row(
            f" 저장 {total}/888  실패 {failed}  단계 ETA {eta}"
            if c.narrow
            else f"  저장 {total:,} / 888    출력 실패 {failed}    단계 ETA  {eta}",
            RED if failed else FG,
        )
    else:
        c.row(" + CPU 검증   + 실행본 일치   정답은 회수 후 채점", DIM)


def resources(
    c: Canvas,
    d: Row,
    history: Trends,
    now: float,
    hb: Row,
    idle: Row,
    done: int,
    blocked: bool,
) -> None:
    age = now - number(d.get("at"))
    stale = not 0 <= age < 6
    width = min(43, max(8, c.width - 49))
    c.rule(
        "BLACKWELL 6000" if c.narrow else "BLACKWELL   /   6000 MAX-Q",
        "STALE" if stale else "2s samples    ┆ gap",
    )
    if stale:
        c.row(
            "  ! GPU 수집 지연   마지막 기록  " + stamp(number(d.get("at"))),
            RED,
            bold=True,
        )
        c.row("  점유와 TCP 상태 미확인", RED)
        return
    for key, label, ceiling, unit, color in (
        ("gpu", "GPU", 100.0, "%", SKY),
        ("used", "VRAM", number(d.get("total")), " MiB", MAUVE),
        ("temp", "TEMP", 100.0, "°C", GOLD),
        ("power", "POWER", number(d.get("limit")), " W", LIME),
    ):
        qty = measure(d.get(key), unit)
        limit = ""
        if key == "used":
            limit = "free " + measure(d.get("free"))
        elif key == "power":
            limit = "cap " + measure(d.get("limit"), " W")
        elif key == "gpu":
            limit = "clock " + str((values(d.get("clocks")) or ["—"])[0])
        elif key == "temp":
            limit = (
                "! 경고"
                if number(d.get("temp")) >= 82
                else "팬 지령 " + measure(mapping(d.get("heat")).get("fan"), "%")
            )
        c.row(
            f"  {label:<6} {qty:>12}    {history.line(key, ceiling, width)}    {limit}",
            color,
        )
    heat = mapping(d.get("heat"))
    current, op = metric(heat.get("limit")), metric(heat.get("operating"))
    margin = current - op if current is not None and op is not None else None
    flags = (heat.get("sw"), heat.get("hw"))
    state = "활성" if True in flags else "없음" if flags == (False, False) else "미측정"
    c.row(
        f" T.Limit {measure(margin, '°C')}  열 감속 {state}  SW {measure(heat.get('sw_us'), 'µs')} HW {measure(heat.get('hw_us'), 'µs')}"
        if c.width < 68
        else f"  T.Limit 여유 {measure(margin, '°C')}    열 감속 {state}    누적 SW {measure(heat.get('sw_us'), 'µs')}  HW {measure(heat.get('hw_us'), 'µs')}",
        RED if True in flags else DIM,
    )
    users = owner_summary(d.get("owners"))
    c.row(
        "  GPU 소유   "
        + "   /   ".join(users[:2])
        + (f" 외 {len(users) - 2}명" if len(users) > 2 else "")
    )
    o = mapping(d.get("ollama"))
    tcp = metric(o.get("connections"))
    other = metric(o.get("other"))
    held = o.get("status") != "available" or tcp != 0 or other != 0
    recent = max((hb, idle), key=lambda r: number(r.get("stamp")))
    alive = 0 <= now - number(recent.get("stamp")) < 3 and done < 8 and not blocked
    guard = "감시 중" if alive else "감시 종료" if done >= 8 else "감시 미확인"
    color = RED if held or blocked else LIME if alive else DIM
    c.row(
        f" {'!' if held or blocked else '+'} TCP 11434  연결 {measure(tcp)}  기타 {measure(other)}  {guard}  {measure(recent.get('samples'))} 표본"
        if c.width < 68
        else f"  {'!' if held or blocked else '+'} TCP 11434  연결 {measure(tcp)}  기타 {measure(other)}  LISTEN {measure(o.get('listeners'))}  {guard}  {measure(recent.get('samples'))} 표본"
        if c.narrow
        else f"  {'!' if held or blocked else '+'} TCP 11434    연결 {measure(tcp)}   기타 {measure(other)}   LISTEN {measure(o.get('listeners'))}     {guard}    {measure(recent.get('samples'))} 표본",
        color,
    )
    c.row(
        f" RAM {measure(d.get('ram'), 'G', 1)} 여유   Swap {measure(d.get('swap'), 'G', 2)}   HDD {measure(d.get('disk'), 'G')}"
        if c.width < 68
        else f"  RAM 여유 {measure(d.get('ram'), ' GiB', 1)}     Swap {measure(d.get('swap'), ' GiB', 2)}     HDD {measure(d.get('disk'), ' GiB')} 여유",
        DIM,
    )


def events(c: Canvas, d: Row) -> None:
    history = values(d.get("hours"))
    hour = mapping(history[0]) if history else {}
    total, baseline = metric(hour.get("done")), metric(hour.get("base"))
    added = total - baseline if total is not None and baseline is not None else None
    caption = f"hour  +{measure(added)} saved     GPU peak {measure(hour.get('peak'), '%')}     gaps {measure(hour.get('gaps'))}"
    if c.width < 68:
        caption = f"+{measure(added)}  GPU {measure(hour.get('peak'), '%')}  gaps {measure(hour.get('gaps'))}"
    c.rule("EVENTS KST" if c.narrow else "EVENTS   /   KST", caption)
    shown: set[str] = set()
    for evt in values(d.get("events")):
        if not isinstance(evt, str) or len(evt) < 17:
            continue
        if any(
            k in evt
            for k in (
                "Local verification",
                "Check supervisor",
                "GPU safety verified",
                "Supervisor",
                "not measured",
                "not armed",
                "Alert                none",
                "Run                  ",
            )
        ):
            continue
        if evt[15:] in shown:
            continue
        shown.add(evt[15:])
        message = " ".join(evt[6:].split()) if c.narrow else evt[6:]
        if c.narrow:
            message = message.replace("Hour closed", "Hour").replace("GPU peak", "GPU")
        c.row("  " + message, GOLD if "Alert" in evt else DIM)
        if len(shown) == 5:
            break


def render(
    root: Path, ident: str, d: Row, hist: Trends, now: float, columns: int, height: int
) -> str:
    c = Canvas(columns, height)
    hist.record(d)
    before = time.monotonic()
    hb = read(root / "heartbeat.json")
    idle = read(root / "idle.json")
    now += time.monotonic() - before
    steps, reason = timeline(root, ident, now)
    progress = read(root / "progress.json")
    counts = read(root / "counts.json")
    live = 0 <= now - number(hb.get("stamp")) < 3 and hb.get("session") == progress.get(
        "session"
    )
    blocked = any(step.state == "차단" for step in steps)
    active = progress if live and not blocked else {}
    if "TCP 신호 후" in reason and (root / "incidents").exists():
        reason = reason.replace("TCP 신호 후", "보호 중단 후")
    done = plan(c, steps, now, reason)

    if blocked:
        alert = read(root / "ALERT.json")
        state = mapping(d.get("state"))
        diagnostic = mapping(state.get("diagnosis"))
        label = "보호 중단  /  원장 및 반환 확인 필요"
        if alert.get("ok") is True and number(alert.get("returned")):
            label = f"GPU 반환 확인  {stamp(number(alert.get('stamp')))}"
        if alert.get("session") and diagnostic.get("session") == alert["session"]:
            label += "   " + str(diagnostic.get("label", ""))
        c.row("  " + label, GOLD)
    elif done in (4, 5):
        name = "base" if done == 4 else "detect"
        parts: list[str] = []
        for suffix, total, label in (("development", 3, "개발"), ("stress", 2, "경계")):
            path = root / f"{name}-{suffix}.json"
            fresh = path.is_file() and path.stat().st_mtime >= steps[done].start
            raw: object = json.loads(path.read_bytes()) if fresh else None
            observed = values(raw)
            parts.append(f"{label} {len(observed)}/{total}")
        sizes = f"입력 {measure(active.get('I'))}    예약 {measure(active.get('O'))}"
        c.row("  " + "    ".join(parts) + "     " + sizes, SKY)
    elif 6 <= done < 8:
        stage = "base" if done == 6 else "detect"
        speed = (
            values(counts.get("detail"))
            if active.get("phase") == counts.get("phase") == stage
            else []
        )
        if active.get("arm"):
            phase = f"{active['arm']}   입력 {measure(active.get('I'))}   예약 {measure(active.get('O'))}"
        else:
            phase = "행 준비"
        rate = (
            str(speed[1]).split("tok/s")[0][-38:] + "tok/s"
            if len(speed) > 1 and "tok/s" in str(speed[1])
            else ""
        )
        if c.narrow and rate:
            rate = "  ".join(rate.split())
            if "P95" in rate:
                rate = "P95" + rate.split("P95", 1)[1]
        if c.width < 68:
            rate = " ".join(rate.split()[-2:])
        c.row("  " + phase + "     " + rate, SKY)
    elif done == 10:
        c.row("  경과는 이 실행의 첫 시도부터 대기 포함", DIM)
    else:
        c.row()
    c.row()
    matrix(c, counts, active, done, blocked)
    c.row()
    # Use the guard receipts directly. The slower graphics collector can race a newer heartbeat.
    resources(c, d, hist, now, hb, idle, done, blocked)
    if height >= 47 and done in (4, 5) and active:
        c.row(
            f"  {steps[done].name}   ·   최근 진행  {stamp(number(active.get('stamp')))}",
            DIM,
        )
    if height > 42:
        c.row()
    events(c, d)
    return c.view()


def main(root: Path, ident: str) -> None:
    payload = json.dumps(
        read(root / "identity.json"),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    if hashlib.sha256(payload).hexdigest() != ident:
        raise ValueError("run identity changed")
    hist = Trends()
    while time.time() < END:
        try:
            d = read(root.parents[2] / "monitor/display.json")
            if mapping(d.get("state")).get("run_id") != root.name:
                raise ValueError("wrong run")
            w, h = os.get_terminal_size()
            view = render(root, ident, d, hist, time.time(), w, h)
        except (TypeError, KeyError, ValueError, OSError):
            view = "\033[H\033[J  ! 화면 데이터 확인 필요   /   Evidence에서 원본 확인"
        print(view, end="", flush=True)
        time.sleep(1)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
