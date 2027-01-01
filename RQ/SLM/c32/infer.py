"""A one-stage worker. Only the independently supervised entry point can start it."""

from __future__ import annotations

import os
import resource
import statistics
import time
from pathlib import Path

from .common import (
    ARMS,
    MODELS,
    REVISION,
    load,
    parse_output,
    read_rows,
    require,
    save,
    token,
)
from .contract import CONFIG, SCHEMA, SYSTEM, frontier, measure, verify_stress
from .generation import infer_one, load_model, mask_for, stress_one
from .guard import MIN_VRAM
from .ledger import Ledger, exclusive, key, outcome


def load_tasks(bundle):
    tasks = list(read_rows(bundle / "cases.jsonl"))
    stats = load(bundle / "budgets.json")
    require(
        load(bundle / "contract.json")
        == {"system": SYSTEM, "schema": SCHEMA, "config": CONFIG},
        "contract drift",
    )
    require(
        all(set(r) == {"arm", "id", "user", "seed"} for r in tasks),
        "unexpected metadata",
    )
    require(
        len(tasks) == len(stats) == 444
        and len({(x["arm"], x["id"]) for x in tasks}) == 444,
        "task census",
    )
    for j in range(0, 444, 3):
        a, b, c = tasks[j : j + 3]
        require([x["arm"] for x in (a, b, c)] == list(ARMS), "arm order drift")
        require(len({(x["id"], x["seed"]) for x in (a, b, c)}) == 1, "unpaired cases")
        require(
            all(
                (t["id"], t["arm"], t["seed"], len(t["user"]["hunks"]))
                == (q["id"], q["arm"], q["seed"], q["ids"])
                for t, q in zip((a, b, c), stats[j : j + 3])
            ),
            "budget key drift",
        )
        require(
            set(a["user"]) == {"message", "files", "hunks"},
            "A contains side information",
        )
        for alt, hint in ((b, "original_group_count"), (c, "predicted_types")):
            require(
                alt["user"] == dict(a["user"], **{hint: alt["user"][hint]}),
                "input drift",
            )
    require(
        [a["seed"] for a in tasks[::3]] == sorted({a["seed"] for a in tasks}),
        "row ordering",
    )
    return tasks, stats


def pulse(root, phase, **fields):
    save(
        root / "progress.json",
        dict(
            phase=phase,
            session=os.environ.get("C32_RUN"),
            stamp=time.time(),
            monotonic=time.monotonic(),
            **fields,
        ),
    )


def cell_stats(rows):
    cells = {}
    for model, label in zip(MODELS, ("Base", "Detection")):
        for arm in ARMS:
            group = [r for r in rows if r["model"] == model and r["arm"] == arm]
            if not group:
                continue
            failed = sum(r["status"] == "failed" for r in group)
            seconds = [r["seconds"] for r in group]
            cells[label + " " + arm] = {
                "n": len(group),
                "valid": len(group) - failed,
                "fail": failed,
                "limit": sum("token_limit" in r["errors"] for r in group),
                "missing": sum("missing" in r["errors"] for r in group),
                "dup": sum("duplicate" in r["errors"] for r in group),
                "seconds": statistics.median(seconds),
                "speed": sum(r["tokens"] for r in group) / max(sum(seconds), 1e-6),
                "peak": max(r["peak_mib"] for r in group),
            }
    return cells


def project(rows, expected, phase):
    counts = [
        sum(r["model"] == m and r["arm"] == a for r in rows)
        for m in MODELS
        for a in ARMS
    ]
    own = [r for r in rows if r["model"] == phase]
    d: dict[str, object] = {
        "phase": phase,
        "cells": cell_stats(rows),
        "counts": counts,
        "failures": sum(r["status"] == "failed" for r in rows),
        "last_update": time.time(),
        "supervisor": "armed",
    }
    if phase == "group":
        d["group_counts"] = [sum(r["arm"] == a for r in own) for a in ARMS]
        d["group_failures"] = d.pop("failures")
        del d["counts"]
    if own:
        r = own[-1]
        durations = sorted(x["seconds"] for x in own[-20:])
        speed = sum(x["tokens"] for x in own[-20:]) / max(sum(durations), 1e-6)
        if len(durations) >= 10:
            d["eta"] = (
                f"~{(expected - len(own)) * statistics.mean(durations) / 60:.1f} min in stage"
            )
        d["last"] = r["id"] + " / " + r["arm"]
        d["detail"] = [
            f"  Seed {r['seed']}    Input {r['I']}    Output {r['tokens']}/{r['O']}     Hunks {len(r['ids'])}",
            f"  P50 {statistics.median(durations):.2f}s    P95 {durations[int(0.95 * (len(durations) - 1))]:.2f}s     {speed:.1f} tok/s",
            "  "
            + "    ".join(
                f"{code} {sum(code in x['errors'] for x in own)}"
                for code in (
                    "json",
                    "schema",
                    "missing",
                    "duplicate",
                    "unknown",
                    "token_limit",
                )
            ),
        ]
    return d


def run_tasks(ledger, model, tasks, budgets, call, notify=lambda **kw: None):
    require(len(tasks) == len(budgets), "budget count")
    done = {key(r["model"], r): r for r in ledger.records()}
    for task, b in zip(tasks, budgets):
        k = key(model, task)
        if k in done:
            require(done[k]["task_hash"] == token(task), "existing task drift")
            continue
        ledger.begin(k)
        try:
            notify(
                phase=model,
                current=task["id"],
                arm=task["arm"],
                I=b["I"],
                O=b["O"],
                before=True,
            )
            obs = call(task, b)
            require(
                0 < obs["tokens"] <= b["O"]
                and (obs["end"] == "eos" or obs["tokens"] == b["O"]),
                "missing engine output",
            )
            rec = outcome(model, task, dict(obs, I=b["I"], O=b["O"]))
            ledger.commit(rec)
        except BaseException as e:
            ledger.interrupt(k, type(e).__name__)
            raise
        done[k] = rec
        notify(phase=model, before=False, rows=list(done.values()))
    return list(done.values())


class SimulatedInterruption(Exception):
    """A rollback confined to a development-only SQLite database."""


def check_restore(
    folder: Path, name: str, task, budget, warm, replay
) -> dict[str, object]:
    """Use the unscored warm-up and its normal development replay. No extra model calls."""
    identity = {
        "run_id": folder.name,
        "model": name,
        "task": token(task),
        "kind": "dev-replay",
    }
    identifier = key(name, task)

    def interrupt():
        raise SimulatedInterruption

    def record(response):
        return outcome(
            name, task, dict(response, I=budget["I"], O=budget["O"], seconds=0.0)
        )

    with exclusive(folder), Ledger(folder, identity) as db:
        db.begin(identifier)
        try:
            db.commit(record(warm), before=interrupt)
        except SimulatedInterruption:
            pass
    with exclusive(folder), Ledger(folder, identity) as db:
        require(not list(db.records()), "uncommitted row survived")
        db.begin(identifier)
        db.commit(record(replay))
    with exclusive(folder), Ledger(folder, identity) as db:
        saved = list(db.records())
        events = [k for (k,) in db.db.execute("select kind from events order by n")]
        require(
            events == ["begin", "interrupt", "begin", "terminal"]
            and len(saved) == 1
            and saved[0] == record(replay),
            "development restart mismatch",
        )
    return {
        "id": task["id"],
        "events": events,
        "same_output": warm == replay,
        "warm_hash": token(warm),
        "replay_hash": token(replay),
        "automatic": False,
    }


def qualify(root, model, t, mask, name, dev, stats, warm, warm_response):
    import torch

    results = []
    stress = []

    def reset():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        return (
            time.monotonic(),
            torch.cuda.mem_get_info()[0],
            torch.cuda.memory_reserved(),
        )

    def snapshot(state) -> dict[str, float]:
        torch.cuda.synchronize()
        start, free, reserved = state
        # Include allocator high-water growth even between one-second guard samples.
        margin = (
            min(
                torch.cuda.mem_get_info()[0],
                free - (torch.cuda.max_memory_reserved() - reserved),
            )
            // 2**20
        )
        require(margin > MIN_VRAM, "qualification margin")
        return {
            "seconds": time.monotonic() - start,
            "free_mib": margin,
            "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }

    restore = None
    for task in dev:
        b = measure(t, task)
        torch.compiler.reset()
        pulse(root, "development", model=name, current=task["id"])
        st = reset()
        prefill: list[float] = []
        replay = infer_one(model, t, mask, task, b, prefill=prefill)
        timing = snapshot(st)
        result = {**replay, **timing}
        require(
            len(prefill) == 1 and 0 < prefill[0] < timing["seconds"],
            "unmeasured prefill",
        )
        result["prefill_seconds"] = prefill[0]
        if task["id"] == warm["id"]:
            restore = check_restore(
                root / "dev-replay" / os.environ["C32_RUN"],
                name,
                task,
                b,
                warm_response,
                replay,
            )
            save(root / (name + "-replay.json"), restore)
            require(
                restore["same_output"], "development replay changed after cache reset"
            )
        _, errors = parse_output(
            result.pop("raw"), task["user"]["hunks"], result["end"] == "limit"
        )
        results.append(dict(**b, **result, errors=errors))
        save(root / (name + "-development.json"), results)
        require(result["end"] == "eos", "dev output truncated")
    for i, o in frontier(stats):
        pulse(root, "stress", model=name, I=i, O=o)
        st = reset()
        p = stress_one(model, t, i, o)
        p.update(snapshot(st))
        stress.append(p)
        save(root / (name + "-stress.json"), stress)
    verify_stress(stats, stress)
    require(restore is not None, "development replay missing")
    return {"development": results, "stress": stress, "restore": restore}


def estimate_seconds(proofs, stats):
    # Conservative planning estimate. A bound is not a completion guarantee.
    slopes = [p["seconds"] / p["produced"] for p in proofs["stress"]]
    # A long development answer is not a prefill cost on every row.
    # Use the slowest measured decode rate from natural and forced samples.
    prefill = max(p["prefill_seconds"] for p in proofs["development"])
    slopes.extend(
        (p["seconds"] - p["prefill_seconds"]) / p["tokens"]
        for p in proofs["development"]
    )
    return 1.25 * sum(prefill + max(slopes) * b["O"] for b in stats) + 300


def worker(root, bundle, identity, stage, adapter):
    require(
        os.environ.get("C32_RUN") and os.environ.get("HF_HUB_OFFLINE") == "1",
        "owned supervision required",
    )
    require(root.name == identity["run_id"], "wrong root")
    name = stage.split("-")[-1]
    require(
        name in (*MODELS, "group") and stage in ("qualify-" + name, "run-" + name),
        "unknown model",
    )
    tasks, stats = load_tasks(bundle)
    dev = list(read_rows(bundle / "dev.jsonl"))
    require(
        len({r["id"] for r in dev}) == len(dev) == 3
        and not {r["id"] for r in dev} & {r["id"] for r in tasks},
        "dev contamination",
    )
    __import__("unsloth")
    from transformers import AutoTokenizer

    t0 = AutoTokenizer.from_pretrained(
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen3.6-27B/snapshots"
        / REVISION,
        local_files_only=True,
    )
    all_specs = stats + [measure(t0, r) for r in dev]
    limit = max(b["I"] + b["O"] for b in all_specs)
    pulse(root, "load", model=name)
    with exclusive(root), Ledger(root, identity) as db:
        model, t = load_model(name, adapter, limit)
        import torch

        for item, b in zip(tasks, stats):
            require(measure(t, item) == b, "budget drift")
        mask = mask_for(model, t)
        warm = min(dev, key=lambda x: len(str(x)))
        pulse(root, "warmup", model=name)
        warm_response = infer_one(model, t, mask, warm, measure(t, warm))
        if stage.startswith("qualify-"):
            proof = qualify(root, model, t, mask, name, dev, stats, warm, warm_response)
            save(
                root / (stage + ".json"),
                dict(
                    identity=token(identity),
                    session=os.environ["C32_RUN"],
                    estimate=estimate_seconds(proof, stats),
                    **proof,
                ),
            )
            return

        def call(task, b):
            # Keep compiler specialization local to one matched A/B/C case.
            if task["arm"] == "A":
                torch.compiler.reset()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()
            obs = infer_one(model, t, mask, task, b)
            torch.cuda.synchronize()
            return dict(
                **obs,
                seconds=time.monotonic() - t0,
                peak_mib=torch.cuda.max_memory_allocated() // 2**20,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                stamp=time.time(),
            )

        def notify(phase, before, **kw):
            if before:
                pulse(root, phase, **kw)
            else:
                d = project(kw["rows"], len(tasks), phase)
                pulse(root, phase, summary=d)
                save(root / "counts.json", d)

        rows = run_tasks(db, name, tasks, stats, call, notify)
        require(sum(r["model"] == name for r in rows) == 444, "incomplete model")
        db.receipt(root / "export")
