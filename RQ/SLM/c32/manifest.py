"""Freeze inputs without packaging raw diffs, mappings, answer keys or credentials."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import os
import platform
import subprocess
import sys
from pathlib import Path

from .common import (
    BASE_SHA,
    REPO,
    REVISION,
    checksum,
    files_hash,
    load,
    require,
    save,
    token,
)

HOST = "dcs33979"
ENVIRONMENT = {
    "python": "3.12.13",
    "torch": "2.7.1+cu128",
    "transformers": "5.5.0",
    "peft": "0.20.0",
    "unsloth": "2026.7.6",
    "unsloth_zoo": "2026.7.7",
    "outlines": "1.3.2",
    "outlines_core": "0.2.14",
    "trl": "0.20.0",
    "tokenizers": "0.22.2",
    "datasets": "4.3.0",
    "accelerate": "1.9.0",
    "numpy": "2.3.1",
    "triton": "3.3.1",
    "safetensors": "0.5.3",
    "PyYAML": "6.0.2",
}
MODEL = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3.6-27B/snapshots"
    / REVISION
)
HDD = Path("/media/LOCAL_OWNER/Elements")
DETECTION = HDD / "beomsu/r2-1230-0752-adapter"
PROFILE = "RQ/SLM/configs/hosts/blackwell-rtx-pro-6000.yml"
SETTINGS = "RQ/SLM/unsloth/configs/qwen3_6_27b.yml"
ACTIONS = (
    "probe",
    "test-release",
    "test-sensor",
    "test-tcp",
    "qualify-base",
    "qualify-detect",
    "run-base",
    "run-detect",
)
TRANSFER = {"cases.jsonl", "budgets.json", "contract.json", "dev.jsonl"}


def environment():
    return {
        k: platform.python_version() if k == "python" else importlib.metadata.version(k)
        for k in ENVIRONMENT
    }


def read_hashes(path):
    result = {}
    for line in path.read_text().splitlines():
        digest, key = line.split("  ", 1)
        require(
            len(bytes.fromhex(digest)) == 32
            and key not in result
            and not Path(key).is_absolute()
            and ".." not in Path(key).parts,
            "invalid checksum list",
        )
        result[key] = digest
    return result


def adapter_digest(files):
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode())
        digest.update(bytes.fromhex(files[name]))
    return digest.hexdigest()


def dependencies():
    common = [
        "RQ/__init__.py",
        "RQ/SLM/__init__.py",
        PROFILE,
        SETTINGS,
        "utils/__init__.py",
        "utils/prompt.py",
        "utils/llms/__init__.py",
        "utils/llms/constant.py",
    ]
    common += [
        "RQ/SLM/unsloth/" + name + ".py"
        for name in (
            "__init__",
            "config",
            "probe",
            "preflight",
            "runtime",
            "generation",
            "_types",
            "data",
        )
    ]
    sources = [
        p.relative_to(REPO).as_posix() for p in (REPO / "RQ/SLM/c32").glob("*.py")
    ]
    return {p: checksum(REPO / p) for p in sorted(common + sources)}


def freeze(output, facts, prior: Path | None = None):
    import shutil

    from .contract import frontier
    from .infer import load_tasks

    require(
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip()
        == BASE_SHA,
        "wrong revision",
    )
    require(
        subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=REPO, text=True
        ).strip()
        == "r2/c32-hunk-recovery-0101",
        "dedicated branch required",
    )
    local = output / "local"
    package = output / "inference"
    summary = load(local / "census.json")
    m = load(local / "lengths.json")
    for p, digest in summary["evidence"].items():
        require(checksum(REPO / p) == digest, "archived evidence changed")
    for p, digest in summary["artifacts"].items():
        require(checksum(local / p) == digest, "original input changed")
    require(
        files_hash(package) == m["package"] and set(m["package"]) == TRANSFER,
        "transfer drift",
    )
    require(checksum(local / "train_masked.jsonl") == m["train_hash"], "training drift")
    require(checksum(REPO / SETTINGS) == summary["config"], "settings drift")
    tasks, budgets = load_tasks(package)
    require(
        list(map(list, frontier(budgets))) == m["frontier"], "budget frontier drift"
    )
    base = read_hashes(facts / "base.sha")
    adapter = read_hashes(facts / "adapter.sha")
    require(adapter_digest(adapter) == summary["adapter"], "adapter mismatch")
    require(
        all(base.get(k) == v for k, v in m["tokenizer"].items()),
        "server tokenizer drift",
    )
    require(
        all(f"model-{i:05}-of-00015.safetensors" in base for i in range(1, 16)),
        "base shard missing",
    )
    code = dependencies()
    manifest = {
        "run_id": output.name,
        "commit": BASE_SHA,
        "code": code,
        "config": summary["config"],
        "host": HOST,
        "versions": ENVIRONMENT,
        "revision": REVISION,
        "adapter": summary["adapter"],
        "artifacts": {"model": base, "detect": adapter},
        "evidence": token(summary["evidence"]),
        "package": m["package"],
        "training": m["train_hash"],
        "tasks": token([(t["id"], t["arm"], t["seed"]) for t in tasks]),
        "max_budget": m["max_sum"],
        "boundary": m["frontier"],
        "stages": list(ACTIONS),
        "worker": "python -Bs -m RQ.SLM.c32.control worker",
        "source": "msg1/12288",
        "mode": "manual sequence, no automatic restart",
        "idle": "300 s on first entry, after competition or loss of continuity. Only an uninterrupted live sensor carries admission.",
        "policy": "R2 passive TCP port 11434 and destroy events, live guard, no HTTP",
    }
    if prior is not None:
        from .ledger import review_prior

        manifest["continuation"] = review_prior(prior, manifest, tasks, budgets)
    locked = output / "identity.json"
    if locked.exists():
        require(
            load(locked) == manifest, "run already frozen with a different identity"
        )
    else:
        save(locked, manifest)
    # Archive the exact code snapshot locally; a Git commit or push is not needed.
    snap = local / "source" / token(code)
    for name, digest in code.items():
        target = snap / name
        if not target.exists():
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            shutil.copyfile(REPO / name, target)
        require(checksum(target) == digest, "snapshot mismatch")
    metadata = {
        "identity": token(manifest),
        "run_id": output.name,
        "code": token(code),
        "input_count": len(tasks),
        "base": token(base),
        "adapter": summary["adapter"],
        "artifacts": files_hash(package),
        "cpu_python": platform.python_version(),
        "preparation": summary["evidence"],
        "local_files": {
            p.name: checksum(p)
            for p in local.iterdir()
            if p.is_file() and p.name != "seal.json"
        },
    }
    save(local / "seal.json", metadata)
    return manifest


def file_stamp(p):
    st = p.stat()
    return [
        str(p.resolve()),
        st.st_dev,
        st.st_ino,
        st.st_size,
        st.st_mtime_ns,
        st.st_ctime_ns,
    ]


def weights_key(identity):
    return token([identity["revision"], identity["versions"], identity["artifacts"]])


def bind_weights(root, identity):
    """A read-only prepass before the guarded stage. Reject any metadata change after hashing."""
    require(platform.node() == HOST and HDD.is_mount(), "unexpected storage or host")
    require(environment() == identity["versions"] == ENVIRONMENT, "host version drift")
    stamp = {}
    for group, base in [("model", MODEL), ("detect", DETECTION)]:
        stamp[group] = {}
        expected = identity["artifacts"][group]
        if group == "detect":
            require(
                {p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()}
                == set(expected),
                "adapter changed",
            )
        for rel, digest in expected.items():
            p = base / rel
            require(
                not Path(rel).is_absolute()
                and ".." not in Path(rel).parts
                and p.is_file(),
                "invalid asset path",
            )
            before = file_stamp(p)
            require(
                checksum(p) == digest and before == file_stamp(p), "model input drift"
            )
            stamp[group][rel] = before
    save(
        root / "validated-cache.json",
        {"weights": weights_key(identity), "stamp": stamp},
    )


def verify_environment(root, identity, package):
    require(
        sys.platform == "linux"
        and platform.node() == identity["host"] == HOST
        and HDD.is_mount(),
        "host or mount",
    )
    require(
        root.name == identity["run_id"]
        and root.stat().st_uid == os.getuid()
        and root.stat().st_mode & 0o077 == 0,
        "unsafe run folder",
    )
    require(
        identity["commit"] == BASE_SHA
        and identity["revision"] == REVISION
        and dependencies() == identity["code"],
        "code drift",
    )
    require(
        files_hash(package) == identity["package"]
        and set(identity["package"]) == TRANSFER,
        "input drift",
    )
    require(environment() == identity["versions"] == ENVIRONMENT, "environment drift")
    validated = load(root / "validated-cache.json")
    require(
        validated["weights"] == weights_key(identity), "weight validation not current"
    )
    for group, base in [("model", MODEL), ("detect", DETECTION)]:
        require(
            validated["stamp"][group]
            == {rel: file_stamp(base / rel) for rel in identity["artifacts"][group]},
            "asset drift",
        )
    return True


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("facts", type=Path)
    p.add_argument("--prior", type=Path)
    args = p.parse_args()
    result = freeze(args.output, args.facts, args.prior)
    print("Identity", token(result))
