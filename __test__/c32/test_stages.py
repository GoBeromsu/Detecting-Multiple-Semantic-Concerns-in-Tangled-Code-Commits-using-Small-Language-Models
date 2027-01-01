"""Read-only stage display with distinct idle, interruption and result states."""

from pathlib import Path

import pytest

from RQ.SLM.c32.common import save
from RQ.SLM.c32.orca.stages import clip, render, timeline


def test_stages(tmp_path: Path) -> None:
    root = tmp_path / "outputs/c32/test"
    save(tmp_path / "monitor/status.json", {"run_id": "test"})

    def begin(stage: str, stamp: int) -> None:
        save(
            root / "invocations" / (stage + "-a.json"),
            {"run": {"stage": stage, "identity": "id"}, "stamp": stamp},
        )

    begin("probe", 1)
    save(root / "idle.json", {"stamp": 100, "stage": "probe", "idle": 99})
    steps, reason = timeline(root, "id", 101)
    assert steps[0].state == "진행" and len(steps) == 10 and "201초" in reason
    assert timeline(root, "id", 103)[0][0].state == "차단"
    save(root / "heartbeat.json", {"stamp": 104, "run": {"stage": "probe"}})
    assert timeline(root, "id", 105)[0][0].state == "진행"
    save(root / "preflight.json", {"result": {"valid": True}})
    save(
        root / "proof/probe.json",
        {
            "run": {"stage": "probe", "identity": "id"},
            "stamp": 320,
            "ok": True,
            "exit": 0,
            "reason": "completed",
        },
    )
    begin("test-release", 321)
    save(root / "ALERT.json", {"reason": "operator stop"})
    steps, reason = timeline(root, "id", 325)
    assert (
        steps[0].state == "완료"
        and steps[1].state == "차단"
        and steps[2].state == "대기"
    )
    assert "operator stop" in reason and steps[0].end == 320
    assert "0/444" in render(root, "id", 325, 90) and clip("가나다", 4) == "가나"
    save(root / "counts.json", {"counts": [99]})
    with pytest.raises(ValueError, match="totals"):
        _ = timeline(root, "id", 326)


def test_local_verification(tmp_path: Path) -> None:
    from RQ.SLM.c32.orca.stages import evidence

    report: dict[str, object] = {
        "identity": "id",
        "start": 710,
        "verified": False,
        "end": 735,
    }
    local: dict[str, object] = {"recover": report}
    assert evidence(tmp_path, "recover", "id", 0, local) == (710, 0, "")
    report["verified"] = True
    assert evidence(tmp_path, "recover", "id", 0, local) == (710, 735, "")
    assert evidence(tmp_path, "recover", "other", 0, local) == (0, 0, "")


def test_completed_duration_includes_interrupted_attempts(tmp_path: Path) -> None:
    from RQ.SLM.c32.orca.stages import elapsed, evidence

    run = {"identity": "id", "stage": "run-detect"}
    for tag, at in (("first", 10), ("resumed", 220)):
        save(tmp_path / f"invocations/run-detect-{tag}.json", {"run": run, "stamp": at})
    save(
        tmp_path / "invocations/run-detect-other.json",
        {"run": {"identity": "other", "stage": "run-detect"}, "stamp": 1},
    )
    assert evidence(tmp_path, "run-detect", "id", 221, {})[:2] == (220, 0)
    proof: dict[str, object] = {
        "stamp": 250,
        "run": run,
        "exit": 0,
        "ok": True,
        "reason": "completed",
    }
    save(tmp_path / "proof/run-detect.json", proof)
    assert evidence(tmp_path, "run-detect", "id", 444, {})[:2] == (10, 250)
    assert elapsed(10, 10.2).strip() == "<1s"
    proof["stamp"] = 219
    save(tmp_path / "proof/run-detect.json", proof)
    with pytest.raises(ValueError, match="invalid timeline"):
        _ = evidence(tmp_path, "run-detect", "id", 444, {})


def test_cell_totals_reject_malformed_evidence(tmp_path: Path) -> None:
    from RQ.SLM.c32.orca.stages import count_cells

    path = tmp_path / "counts.json"
    save(path, [])
    with pytest.raises(TypeError, match="unreadable"):
        _ = count_cells(tmp_path)
    for bad in (True, -1, 149, 1.5, "1"):
        save(path, {"counts": [148, 148, 148, bad, 0, 0]})
        with pytest.raises(ValueError, match="totals"):
            _ = count_cells(tmp_path)
    save(path, {"counts": [148, 148, 148, 12, 12, 11]})
    assert count_cells(tmp_path) == (444, 35)
