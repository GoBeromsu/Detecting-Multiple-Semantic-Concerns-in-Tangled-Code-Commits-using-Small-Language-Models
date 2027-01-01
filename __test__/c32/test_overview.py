import re
import unicodedata
from pathlib import Path

from RQ.SLM.c32.common import save
from RQ.SLM.c32.orca.overview import Trends, distribution, graph, owner_summary, render


def test_sparklines_and_cells() -> None:
    trends = Trends()
    for t, v in [(11, 0), (11, 1), (13, 50), (19, 100)]:
        trends.record({"at": t, "gpu": v})
    assert trends.line("gpu", 100, 5) == "▁▅┆┆█"
    assert graph([None, 0, 100], 100, 3) == "┆▁█"
    assert distribution(0, 0, False) == "·" * 20
    assert distribution(0, 1, True).startswith("!>")
    assert distribution(146, 1, True).endswith("!>")
    assert distribution(148, 0, False) == "■" * 20
    assert "3,000 MiB" in owner_summary({"own": [[112, 1000], [113, 2000]]})[0]
    assert "—" in owner_summary({"own": [[100, None]]})[0]


def test_compact_display(tmp_path: Path) -> None:
    root = tmp_path / "outputs/c32/test"
    save(tmp_path / "monitor/status.json", {"run_id": "test"})
    save(
        root / "idle.json",
        {"stage": "probe", "idle": 280, "stamp": 380, "samples": 281},
    )
    save(
        root / "invocations/probe-1.json",
        {"stamp": 100, "run": {"stage": "probe", "identity": "id"}},
    )
    data: dict[str, object] = {
        "at": 380,
        "gpu": 10,
        "temp": 82,
        "heat": {
            "limit": 10,
            "operating": 0,
            "sw": False,
            "hw": False,
            "sw_us": 0,
            "hw_us": 0,
            "fan": 75,
        },
        "power": 27,
        "used": 0,
        "free": 97250,
        "total": 97250,
        "limit": 300,
        "owners": {},
        "state": {"run_id": "test"},
        "ollama": {"status": "available", "connections": 0, "other": 0, "listeners": 1},
    }
    v = render(root, "id", data, Trends(), 381, 91, 54)
    plain = re.sub(r"\033\[[0-9?;]*[a-zA-Z]", "", v)
    assert "20초 남음" in plain and "0/888" not in plain
    assert (
        "! 경고" in plain and "T.Limit 여유 10°C" in plain and "열 감속 없음" in plain
    )
    assert "KST" in plain and "EVENTS" in plain and "감시 중" in plain
    assert "BLACKWELL" in plain and "GPU 강제" in plain and "실패" in plain
    assert len(plain.splitlines()) < 54
    for line in plain.splitlines():
        assert (
            sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in line)
            <= 90
        )
    assert "STALE" in render(root, "id", data, Trends(), 388, 91, 54)


def test_idle_fresher_than_collector(tmp_path: Path) -> None:
    root = tmp_path / "outputs/c32/test"
    save(tmp_path / "monitor/status.json", {"run_id": "test"})
    save(
        root / "idle.json",
        {"stage": "probe", "idle": 200, "stamp": 300, "samples": 201},
    )
    save(
        root / "invocations/probe-a.json",
        {"stamp": 100, "run": {"stage": "probe", "identity": "id"}},
    )
    d: dict[str, object] = {
        "at": 299,
        "state": {"alert": "Check supervisor"},
        "ollama": {"status": "available", "connections": 0, "other": 0, "listeners": 1},
        "events": ["01/01 00:04:59   Alert                Check supervisor"],
        "hours": [{"done": 305, "base": 152, "gaps": 2, "unavailable": 3}],
    }
    view = render(root, "id", d, Trends(), 301, 91, 54)
    assert "감시 중" in view and "Check supervisor" not in view
    assert "gaps 2" in view and "+153 saved" in view
    assert "감시 미확인" in render(root, "id", d, Trends(), 303, 91, 54)
    save(root / "ALERT.json", {"reason": "TCP connection"})
    view = render(root, "id", d, Trends(), 301, 91, 54)
    assert "TCP connection" in view and "차단" in view and "감시 중" not in view


def test_interrupted_stage_ignores_old_eta(tmp_path: Path) -> None:
    from unittest.mock import patch

    from RQ.SLM.c32.orca.stages import Step

    root = tmp_path / "run"
    save(root / "counts.json", {"eta": "old ETA", "counts": [7, 7, 6, 0, 0, 0]})
    save(root / "heartbeat.json", {"stamp": 200, "session": "mine"})
    save(root / "progress.json", {"session": "mine", "phase": "base", "arm": "C"})
    save(
        root / "ALERT.json",
        {"session": "mine", "ok": True, "returned": 10, "stamp": 201},
    )
    steps = [Step("prior", "완료", 1, 2, "")] * 6 + [Step("Base", "차단", 3, 0, "")]
    diagnosis = {"session": "mine", "label": "verified cause"}
    data: dict[str, object] = {"at": 201, "state": {"diagnosis": diagnosis}}
    with patch(
        "RQ.SLM.c32.orca.overview.timeline", return_value=(steps, "worker failure")
    ):
        view = render(root, "id", data, Trends(), 201, 91, 54)
        assert "GPU 반환 확인" in view and "verified cause" in view
        assert "보류" in view and "old ETA" not in view and "행 준비" not in view
        diagnosis["session"] = "earlier"
        assert "verified cause" not in render(root, "id", data, Trends(), 201, 91, 54)


def test_shared_terminal_width(tmp_path: Path) -> None:
    from unittest.mock import patch

    from RQ.SLM.c32.orca.stages import STAGES, Step

    root = tmp_path / "run"
    save(
        root / "counts.json",
        {
            "counts": [148, 148, 148, 7, 6, 5],
            "failures": 1,
            "cells": {
                "Base C": {
                    "valid": 147,
                    "fail": 1,
                    "n": 148,
                    "speed": 15.7,
                    "seconds": 9.4,
                }
            },
            "phase": "detect",
            "eta": "~82.2 min in stage",
        },
    )
    save(root / "heartbeat.json", {"stamp": 365, "session": "m", "samples": 22112})
    save(
        root / "progress.json",
        {"session": "m", "phase": "detect", "arm": "C", "I": 14517, "O": 2032},
    )
    steps = [
        Step(
            title,
            "완료" if k < 7 else "진행" if k == 7 else "대기",
            100 if k < 8 else 0,
            200 if k < 7 else 0,
            "444/444" if k == 6 else "부하 통과" if k == 5 else "",
        )
        for k, (_, title) in enumerate(STAGES)
    ]
    data: dict[str, object] = {
        "at": 365,
        "ollama": {"status": "available", "connections": 0, "other": 0, "listeners": 1},
    }
    with patch("RQ.SLM.c32.orca.overview.timeline", return_value=(steps, "LoRA")):
        raw = render(root, "id", data, Trends(), 366, 69, 45)
        data["clocks"] = ["2272 MHz"]
        mobile = render(root, "id", data, Trends(), 366, 53, 45)
        assert "2272 MHz" in mobile
        save(
            root / "counts.json",
            {
                "phase": "recovered",
                "counts": [7, 7, 6, 0, 0, 0],
                "detail": ["", "99.9 tok/s"],
            },
        )
        held = render(root, "id", data, Trends(), 366, 53, 45)
        assert "재개 후 산출" in held and "99.9 tok/s" not in held
        assert all(
            s in mobile
            for s in (
                "09:06:06 KST",
                "통과",
                "444/444",
                "15.7",
                "22,112 표본",
                "462/888",
                "~82.2 min in stage",
                "2,032",
            )
        )
        assert "통과" in raw
    plain = re.sub(r"\033\[[0-9?;]*[a-zA-Z]", "", raw)
    assert all(
        x in plain
        for x in (
            "09:06:06 KST",
            "09:03:20",
            "444/444",
            "15.7",
            "22,112 표본",
            "462/888",
            "~82.2 min in stage",
            "14,517",
            "2,032",
        )
    )
    assert len(plain.splitlines()) < 45
    assert all(
        sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in line)
        <= 68
        for line in plain.splitlines()
    )


def test_closed_mobile_report(tmp_path: Path) -> None:
    from unittest.mock import patch

    from RQ.SLM.c32.orca.stages import STAGES, Step

    save(tmp_path / "counts.json", {"counts": [148] * 6, "failures": 146})
    entries = [
        "01/02 07:04:48   Stage                run-detect verified",
        "01/02 07:00:00   Hour closed          873 saved  /  GPU peak 100%",
    ]
    data: dict[str, object] = {"at": 300, "events": entries}
    steps = [Step(title, "완료", 10, 200, "") for _, title in STAGES]
    with patch(
        "RQ.SLM.c32.orca.overview.timeline",
        return_value=(steps, "! GPU 경쟁 1회 수동 중단"),
    ):
        view = render(tmp_path, "id", data, Trends(), 301, 53, 45)
    assert "GPU 경쟁 1회 수동 중단" in view and "GPU 반환 확인" in view
    assert "단계 ETA" not in view and "출력 유효 742건" in view
    assert "첫 시도부터" in view and "run-detect verified" in view
    assert "873 saved / GPU 100%" in view
