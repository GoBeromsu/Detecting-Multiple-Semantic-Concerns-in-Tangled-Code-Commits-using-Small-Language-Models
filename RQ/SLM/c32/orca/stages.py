"""Read-only Orca progress. Independent of the inference package and its admission rules."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import cast

Row = dict[str, object]
STAGES = (
    ("probe", "유휴 확인 및 사전 점검"),
    ("test-release", "GPU 강제 종료 및 반환"),
    ("test-sensor", "감시기 소실 시험"),
    ("test-tcp", "TCP 경쟁 시험"),
    ("qualify-base", "Base 부하 검증"),
    ("qualify-detect", "LoRA 부하 검증"),
    ("run-base", "Base 추론"),
    ("run-detect", "LoRA 추론"),
    ("recover", "결과 회수 및 해시 검증"),
    ("score", "Q1 / Q2 / Q3 / RI 채점"),
)
PHASES = {
    "load": "모델 적재",
    "warmup": "워밍업",
    "development": "개발 사례",
    "dev": "개발 사례",
    "stress": "최대 길이 시험",
    "test-tcp": "본인 TCP 신호",
}
# 09:00 KST on 3 January 2027, the end of the approved access window.
END = 1798934400


def mapping(value: object) -> Row:
    if isinstance(value, dict):
        return cast(Row, value)
    return {}


def read(path: Path) -> Row:
    try:
        obj = cast(object, json.loads(path.read_bytes()))
    except FileNotFoundError:
        return {}
    if not isinstance(obj, dict):
        raise TypeError("unreadable evidence")
    return cast(Row, obj)


def number(value: object) -> float:
    return (
        float(value)
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
        else 0.0
    )


def stamp(t: float) -> str:
    return time.strftime("%H:%M:%S", time.gmtime(t + 32400)) if t else "   --   "


def elapsed(start: float, stop: float) -> str:
    if not start or stop < start:
        return "   --   "
    if 0 < stop - start < 1:
        return "     <1s"
    m, s = divmod(int(stop - start), 60)
    return f"{m // 60:02}:{m % 60:02}:{s:02}"


@dataclass(frozen=True)
class Step:
    name: str
    state: str
    start: float
    end: float
    detail: str


def count_cells(root: Path) -> tuple[int, int]:
    data = read(root / "counts.json")
    if not data:
        if (root / "proof/run-base.json").exists():
            raise ValueError("missing inference totals")
        return 0, 0
    raw = data.get("counts")
    values = cast(list[object], raw) if isinstance(raw, list) else []
    if len(values) != 6 or not all(type(i) is int and 0 <= i <= 148 for i in values):
        raise ValueError("unknown inference totals")
    cells = cast(list[int], values)
    return sum(cells[:3]), sum(cells[3:])


def evidence(
    root: Path, stage: str, ident: str, count: int, local: Row
) -> tuple[float, float, str]:
    if stage in ("recover", "score"):
        report = mapping(local.get(stage))
        if not report or report.get("identity") != ident:
            return 0, 0, ""
        return (
            number(report.get("start")),
            number(report.get("end")) if report.get("verified") is True else 0,
            "",
        )
    receipts = [read(p) for p in (root / "invocations").glob(stage + "-*.json")]
    expected = {"identity": ident, "stage": stage}
    starts = [number(c.get("stamp")) for c in receipts if c.get("run") == expected]
    start = max(starts, default=0.0)
    proof = read(root / "proof" / (stage + ".json"))
    detail = f"{count:3}/444" if stage.startswith("run-") else ""
    if not proof:
        return start, 0, detail
    if not start or proof.get("run") != expected or proof.get("ok") is not True:
        raise ValueError("unverified proof")
    end = number(proof.get("stamp"))
    if stage.startswith("test-"):
        reviewed = read(root / "proof" / (stage + "-observed.json"))
        if not proof.get("session") or reviewed.get("session") != proof["session"]:
            raise ValueError("unreviewed drill")
        end = number(reviewed.get("reviewed_at"))
        duration = number(proof.get("returned")) - number(proof.get("decision"))
        detail = f"반환 {duration:.2f}s"
    elif proof.get("exit") != 0 or proof.get("reason") != "completed":
        raise ValueError("unconfirmed completion")
    elif stage == "probe":
        if (
            mapping(read(root / "preflight.json").get("result")).get("valid")
            is not True
        ):
            raise ValueError("preflight not valid")
        detail = "300s 통과"
    elif stage.startswith("qualify-"):
        test = read(root / (stage + ".json"))
        if test.get("session") != proof.get("session") or test.get("identity") != ident:
            raise ValueError("qualification mismatch")
        detail = "부하 통과"
    elif count != 444:
        raise ValueError("incomplete inference")
    # A live stage uses the latest invocation to check for stale evidence.
    # Completed durations include every attempt and wait under this identity.
    first = min(starts)
    if not first or end < start:
        raise ValueError("invalid timeline")
    return first, end, detail


def current(root: Path, stage: str, start: float, now: float) -> tuple[str, str]:
    alert = read(root / "ALERT.json")
    hold = read(root / "hold.json")
    if any(
        p.exists() for p in (root / "BLOCKED", root / "STOP", root.parents[2] / "STOP")
    ):
        return "차단", "중단 표식 확인 필요"
    if alert:
        return "차단", "종료 기록 검토 중  /  " + str(alert.get("reason", "확인 필요"))
    if hold and number(hold.get("stamp")) >= start:
        return "차단", str(hold.get("detail", "재검토 필요"))
    if not start:
        return "대기", {
            "recover": "로컬 원장 회수 대기",
            "score": "로컬 채점 대기",
        }.get(stage, "다음 단계 진입 검사 대기")
    if stage in ("recover", "score"):
        return "진행", "로컬 검증 중"
    hb = read(root / "heartbeat.json")
    idle = read(root / "idle.json")
    if (
        mapping(hb.get("run")).get("stage") == stage
        and 0 <= now - number(hb.get("stamp")) < 3
    ):
        work = read(root / "progress.json")
        phase = (
            str(work.get("phase", ""))
            if work.get("session") == hb.get("session")
            else ""
        )
        return "진행", PHASES.get(phase, "GPU 실행 중")
    if (
        idle.get("stage") == stage
        and 0 <= now - number(idle.get("stamp")) < 3
        and "idle" in idle
    ):
        left = max(0, 300 - int(number(idle["idle"])))
        if left:
            reason = {"test-sensor": "감시기 소실 후", "test-tcp": "TCP 신호 후"}.get(
                str(
                    mapping(read(root / "latest-release.json").get("run")).get("stage")
                ),
                "최초" if stage == "probe" else "새 감시기",
            )
            return "진행", f"{reason} 연속 유휴 확인  /  {left}초 남음"
        return "진행", "관측 유지  /  진입 조건 재확인"
    if 0 <= now - start < 5:
        return "진행", "감시 시작 확인 중"
    return "차단", "최근 3초 내 감시 기록 없음"


def timeline(root: Path, ident: str, now: float) -> tuple[list[Step], str]:
    panel = read(root.parents[2] / "monitor/status.json")
    if panel.get("run_id") != root.name:
        raise ValueError("run changed")
    local = mapping(panel.get("local_steps"))
    base, detect = count_cells(root)
    steps: list[Step] = []
    note = panel.get("operation_note")
    reason = "! " + note if isinstance(note, str) and note else "회수 및 채점 검증 완료"
    reached = False
    for stage, label in STAGES:
        start, end, detail = evidence(
            root, stage, ident, base if stage == "run-base" else detect, local
        )
        if end:
            if reached:
                raise ValueError("non-contiguous evidence")
            status = "완료"
        elif not reached:
            reached = True
            status, reason = current(root, stage, start, now)
        else:
            status = "대기"
        steps.append(Step(label, status, start, end, detail))
    return steps, reason


def clip(s: str, width: int) -> str:
    text = ""
    used = 0
    for c in s:
        if not c.isprintable():
            continue
        size = 2 if unicodedata.east_asian_width(c) in ("W", "F") else 1
        if used + size > width:
            break
        text += c
        used += size
    return text + " " * (width - used)


def render(root: Path, ident: str, now: float, width: int) -> str:
    steps, reason = timeline(root, ident, now)
    done = sum(s.state == "완료" for s in steps)
    here = steps[done].name if done < len(steps) else "전체 완료"
    after = steps[done + 1].name if done + 1 < len(steps) else "없음"
    colors = {"완료": 115, "진행": 222, "차단": 210, "대기": 246}
    out: list[str] = []

    def line(s: str, color: int = 253, bg: int = 0) -> None:
        back = f"\033[48;5;{bg}m" if bg else ""
        out.append(f"\033[38;5;{color}m{back}" + clip(s, width - 1) + "\033[0m\033[K")

    line(
        f"  EMSE   /   실험 단계     {done:02} / 10 완료                 {stamp(now)} KST",
        159,
        23,
    )
    line(f"  현재  {here}     →     다음  {after}", 231)
    attention = reason.startswith("!") or (
        done < len(steps) and steps[done].state == "차단"
    )
    line("  " + reason, 210 if attention else 222)
    line(
        "  단계  "
        + clip("작업", 24)
        + "  상태     시작       경과       완료       기록",
        110,
    )
    for i, s in enumerate(steps, 1):
        marker = ">" if i == done + 1 else " "
        line(
            f" {marker}{i:02}    "
            + clip(s.name, 24)
            + f"  {s.state}   {stamp(s.start)}   {elapsed(s.start, s.end or now)}   {stamp(s.end)}   {s.detail}",
            colors[s.state],
            236 if marker == ">" else 0,
        )
    return "\033[?25l\033[H" + "\r\n".join(out) + "\033[J"


def main(root: Path, ident: str) -> None:
    obj = read(root / "identity.json")
    data = json.dumps(
        obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()
    if hashlib.sha256(data).hexdigest() != ident or obj.get("run_id") != root.name:
        raise ValueError("identity mismatch")
    while time.time() < END:
        try:
            view = render(root, ident, time.time(), os.get_terminal_size().columns)
        except (ValueError, KeyError, TypeError, OSError):
            view = "\033[H\033[J  증거 확인 필요  /  단계 표시 보류"
        print(view, end="", flush=True)
        time.sleep(1)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
