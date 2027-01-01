"""Verify a sealed local run and an independent transfer before scoring. No CUDA."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .common import MODELS, REPO, checksum, files_hash, load, require, save, token
from .infer import load_tasks
from .ledger import Completion, key, recover
from .manifest import dependencies
from .score import report


def verify_local(root: Path):
    local = root / "local"
    identity = load(root / "identity.json")
    seal = load(local / "seal.json")
    require(
        root.name == identity["run_id"] == seal["run_id"]
        and token(identity) == seal["identity"],
        "frozen identity mismatch",
    )
    require(
        token(identity["code"]) == seal["code"]
        and dependencies() == identity["code"]
        and files_hash(local / "source" / seal["code"]) == identity["code"],
        "source drift",
    )
    require(
        files_hash(root / "inference") == identity["package"] == seal["artifacts"],
        "exported prompts changed",
    )
    for folder, entries in ((REPO, seal["preparation"]), (local, seal["local_files"])):
        for name, digest in entries.items():
            require(checksum(folder / name) == digest, "local evidence drift")
    require(
        token(seal["preparation"]) == identity["evidence"], "evidence identity drift"
    )
    return identity


def validate_budgets(records, tasks, budgets) -> None:
    expected = {
        key(m, t): (t, b) for m in MODELS for t, b in zip(tasks, budgets, strict=True)
    }
    for r in records:
        t, b = expected[key(r["model"], r)]
        require(
            token(t) == r["task_hash"] and (b["I"], b["O"]) == (r["I"], r["O"]),
            "recovered prompt or budget mismatch",
        )


def collect(root: Path, folder: Path) -> Completion:
    identity = verify_local(root)
    tasks, budgets = load_tasks(root / "inference")
    records, result = recover(folder, identity, tasks)
    validate_budgets(records, tasks, budgets)
    receipt = load(folder / "receipt.json")
    verified = {
        "run_id": root.name,
        "source": "export",
        "destination": folder.resolve().as_posix(),
        "receipt": checksum(folder / "receipt.json"),
        "files": receipt["files"],
        "keys": len(records),
        "identity": token(identity),
    }
    save(folder / "local-receipt.json", verified)
    if result["complete"]:
        require(
            result["recovered"] == 888
            and len(result["cells"]) == 6
            and not result["incomplete"]
            and not result["unstarted"],
            "incomplete recovery",
        )
        out = folder / "scores"
        summary = report(root / "local", records, out)
        require(
            len(summary["cells"]) == 6
            and all(c["n"] == 148 for c in summary["cells"].values()),
            "scoring census",
        )
        save(
            folder / "complete.json",
            dict(**result, verified=token(verified), scores=files_hash(out)),
        )
    return result


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    print(collect(args.root, args.export))
