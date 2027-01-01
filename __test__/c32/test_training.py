import pytest

from RQ.SLM.c32.common import IntegrityError, save, token
from RQ.SLM.c32.train import (
    LADDER,
    REQUIRED,
    STEPS,
    check_config,
    gate,
    publish_checkpoint,
    verify_checkpoint,
    verify_mask,
)


def test_training_requires_recovery_and_independent_evidence(tmp_path):
    cfg = check_config()
    assert cfg.lora.rank == 32 and cfg.training.num_train_epochs == 5 and STEPS == 860
    identity = {"run_id": "group-only", "training": "derived"}
    prev = {
        "complete": True,
        "optional_training_eligible": True,
        "recovered": 888,
        "incomplete": 0,
        "unstarted": 0,
        "cells": {m + "-" + a: 148 for m in ("base", "detect") for a in "ABC"},
    }
    approved = {
        "stage": "grouping-training",
        "identity": token(identity),
        "recovery": token(prev),
        "approved": True,
    }
    ladder = [
        {
            "stage": "grouping-training",
            "identity": token(identity),
            "length": n,
            "completed_step": True,
            "free_mib": 23000,
            "ram_bytes": 12 * 2**30,
            "swap_growth": 0,
            "disk_bytes": 25 * 2**30,
            "thermal_verified": True,
            "release_verified": True,
        }
        for n in LADDER
    ]
    gate(prev, approved, identity, ladder)
    for a, b, c in [
        (prev, approved, [*ladder[:-1], dict(ladder[-1], thermal_verified=False)]),
        (prev, {}, ladder),
        (dict(prev, recovered=887), approved, ladder),
        (prev, approved, ladder[:-1]),
        (prev, approved, [*ladder[:-1], dict(ladder[-1], free_mib=18000)]),
        (prev, approved, [*ladder[:-1], dict(ladder[-1], stage="classification")]),
    ]:
        with pytest.raises(IntegrityError):
            gate(a, b, identity, c)
    with pytest.raises(IntegrityError):
        gate(prev, approved, identity, ladder, resume=True)
    src = tmp_path / "stage" / "checkpoint-172"
    src.mkdir(parents=True)
    for name in REQUIRED:
        (src / name).write_bytes(b"not a model")
    save(src / "trainer_state.json", {"global_step": 172, "max_steps": 860})
    cp = publish_checkpoint(src, tmp_path, identity, 172)
    assert not src.exists() and verify_checkpoint(cp, identity)["step"] == 172
    gate(prev, approved, identity, ladder, resume=True, checkpoint=cp)
    with pytest.raises(IntegrityError):
        verify_checkpoint(cp, dict(identity, training="unmatched"))
    (cp / "rng_state.pth").write_bytes(b"changed")
    with pytest.raises(IntegrityError):
        gate(prev, approved, identity, ladder, resume=True, checkpoint=cp)


def test_response_mask():
    row = {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]}
    ref = [([1, 2, 3, 4], 2)]
    verify_mask([row], ref)
    for labels in [[1, 2, 3, 4], [-100, -100, 3, -100], [-100, 2, 3, 4]]:
        with pytest.raises(IntegrityError):
            verify_mask([dict(row, labels=labels)], ref)
