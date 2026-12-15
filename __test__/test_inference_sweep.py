"""CPU only: exercise both real CLI loops, not just the cell predicate."""

import argparse
import csv
import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from __test__.unsloth.test_infer_transformers import FakeBackend, _patch_runtime
from RQ.sweep import compile_plan, selected
from RQ.GPT import infer as gpt
from RQ.SLM.unsloth.infer import main, run_evaluation
from RQ.SLM.unsloth.infer_options import InferenceRunError, parse_command
from RQ.SLM.unsloth.results import FinalizationError, finalize_run


WINDOWS = (12288, 8192, 4096, 2048, 1024)
ON = [(True, n) for n in WINDOWS]
OFF = [(False, n) for n in WINDOWS]
PAPER = OFF[:1] + ON
ARGS = {
    "full": [],
    "paper": ["--plan", "RQ/plans/paper.json"],
    "msg0": ["--message", "off", "--context-windows", *map(str, WINDOWS)],
    "msg1": ["--message", "on", "--context-windows", *map(str, WINDOWS)],
}


def test_every_nonempty_subset_of_ten_conditions_is_expressible_exactly_once(tmp_path):
    parser = argparse.ArgumentParser()
    plans = set()
    config = tmp_path / "plan.json"
    for mask in range(1, 1 << 10):
        expected = [key for i, key in enumerate(OFF + ON) if mask & (1 << i)]
        plan_data = {}
        for m, n in reversed(expected):
            plan_data.setdefault("on" if m else "off", []).append(n)
        config.write_text(json.dumps(plan_data))
        plan = compile_plan(parser, None, None, [config])
        assert [key for key in OFF + ON if selected(plan, key[1], key[0])] == expected
        assert len(plan) == len(expected)
        plans.add(plan)
        if len(plan_data) == 1:
            (key,) = plan_data
            assert plan == compile_plan(
                parser, [key], [list(map(str, plan_data[key]))], None
            )
    assert len(plans) == 1023


def assert_rejected(args, monkeypatch):
    with pytest.raises(SystemExit) as err:
        main(["--base", "--dry-run", *args])
    assert err.value.code == 2
    monkeypatch.setattr(sys, "argv", ["gpt", "--dry-run", *args])
    with pytest.raises(SystemExit) as err:
        gpt.main()
    assert err.value.code == 2


@pytest.mark.parametrize(
    "bad",
    [
        "on",
        "off",
        "all",
        "true",
        "false",
        "0",
        "1",
        "ON",
        "of",
        "on --context-windows all",
        "on --context-windows 1024 1024",
        "off --context-windows 0",
        "on --context-windows 1024 --context-windows 2048",
        "on --message off --context-windows 1024",
        "on --context-windows 1024 --plan RQ/plans/paper.json",
        "off --context-windows 512",
    ],
)
def test_bad_flags_rejected_before_calls(bad, monkeypatch):
    assert_rejected(["--message", *bad.split()], monkeypatch)


@pytest.mark.parametrize(
    "body",
    [
        "{}",
        "[]",
        "null",
        "not JSON",
        '{"on":[]}',
        '{"off":[false]}',
        '{"on":[12288],"on":[1024]}',
        '{"off":[12288.0]}',
        '{"off":["12288"]}',
        '{"on":[1024,1024]}',
        '{"both":[1024]}',
        '{"on":[[1024]]}',
        '[{"on":[1024]}]',
        '{"on":[1024],"oops":[123]}',
    ],
)
def test_invalid_plans(body, tmp_path, monkeypatch):
    path = tmp_path / "plan.json"
    path.write_text(body)
    assert_rejected(["--plan", str(path)], monkeypatch)


def test_dry_runs_never_touch_models_or_data(monkeypatch, capsys, tmp_path):
    def unexpected(*args, **kw):
        pytest.fail("loaded a model or dataset")

    monkeypatch.setattr("RQ.SLM.unsloth.infer.load_backend", unexpected)
    monkeypatch.setattr(gpt, "load_dataset", unexpected)
    args = ["--message", "off", "--context-windows", "1024", "4096", "--dry-run"]
    assert main(["--base", "--output", str(tmp_path / "slm"), *args]) == 0
    slm = capsys.readouterr().out.splitlines()
    monkeypatch.setattr(
        sys, "argv", ["gpt", "--results-dir", str(tmp_path / "gpt"), *args]
    )
    gpt.main()
    api = capsys.readouterr().out.splitlines()
    assert set(slm) == set(api)
    assert [line.split()[-1] for line in slm[:-1]] == [
        "msg0/4096_zs.csv",
        "msg0/1024_zs.csv",
    ]
    assert "700" in slm[-1] and not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "mode,expected", [("full", OFF + ON), ("paper", PAPER), ("msg0", OFF), ("msg1", ON)]
)
def test_slm_modes_and_verification(tmp_path, monkeypatch, mode, expected):
    backend = FakeBackend()
    _patch_runtime(monkeypatch, backend, 350)
    args = ARGS[mode]
    command = parse_command(["--base", "--output", str(tmp_path / "new"), *args])
    run = run_evaluation(command)
    assert run.canonical.successful_rows == 350 * len(expected)
    assert backend.calls == list(range(42, 392)) * len(expected)
    assert [
        (p.parent.name == "msg1", int(p.name.split("_")[0])) for p in run.result_files
    ] == expected
    assert main(["--verify-only", "--output", str(run.run_directory), *args]) == 0
    if mode != "full":
        with pytest.raises(FinalizationError, match="plan"):
            finalize_run(run.run_directory)
        with pytest.raises(FileExistsError):
            run_evaluation(command)
    else:
        assert "cells" not in json.loads(
            (run.run_directory / "run_identity.json").read_text()
        )


def test_paper_repair_and_contamination(tmp_path, monkeypatch):
    backend = FakeBackend()
    backend.fail_calls = frozenset({2})
    _patch_runtime(monkeypatch, backend, 350)
    opts = parse_command(
        ["--base", *ARGS["paper"], "--output", str(tmp_path / "paper")]
    )
    run = run_evaluation(opts)
    root = run.run_directory
    assert run.canonical is None and run.failure_count == 1
    with pytest.raises(FinalizationError):
        finalize_run(root, opts.plan)
    resume = replace(opts, resume=True, run_directory=root)
    for wrong in ("full", "msg0", "msg1"):
        with pytest.raises(InferenceRunError, match="do not match"):
            run_evaluation(
                replace(
                    resume,
                    plan=parse_command(["--base", "--dry-run", *ARGS[wrong]]).plan,
                )
            )
    assert backend.load_count == 1  # invalid resumes never loaded the GPU backend
    assert run_evaluation(resume).canonical.successful_rows == 2100
    assert len(backend.calls) == 2101 and backend.calls[-1] == 43
    a, b = run.result_files[:2]
    extra = a.with_name("1024_zs.csv")
    extra.write_bytes(a.read_bytes())
    with pytest.raises(FinalizationError, match="unexpected CSV"):
        finalize_run(root, opts.plan)
    extra.unlink()
    a.write_bytes(b.read_bytes())
    with pytest.raises(FinalizationError, match="condition"):
        finalize_run(root, opts.plan)
    a.unlink()
    with pytest.raises(FinalizationError, match="missing result"):
        finalize_run(root, opts.plan)


def fake_gpt(monkeypatch, root, mode):
    frame = pd.DataFrame({"types": ['["fix"]'], "shas": ['["one"]']})
    monkeypatch.setattr(gpt, "ROWS", 1)
    monkeypatch.setattr(gpt, "canonical_test", lambda: frame.copy())
    calls = []

    def render(tangled_df, context_window, include_message):
        calls.append((include_message, context_window))
        return tangled_df.assign(truncated_commit="rendered")

    monkeypatch.setattr(
        gpt, "load_dataset", lambda *a, **kw: SimpleNamespace(to_pandas=lambda: frame)
    )
    monkeypatch.setattr(gpt.rq_main, "add_truncated_commits", render)
    monkeypatch.setattr(gpt.llms, "openai_api_call", lambda **kw: ["fix"])
    monkeypatch.setattr(sys, "argv", ["gpt", "--results-dir", str(root), *ARGS[mode]])
    return calls


@pytest.mark.parametrize(
    "mode,expected", [("full", ON + OFF), ("paper", PAPER), ("msg0", OFF), ("msg1", ON)]
)
def test_gpt_modes(tmp_path, monkeypatch, mode, expected):
    root = tmp_path / "gpt"
    calls = fake_gpt(monkeypatch, root, mode)
    gpt.main()
    assert calls == [
        (msg, n) for n in WINDOWS for msg in (True, False) if (msg, n) in expected
    ]
    assert len(list(root.rglob("COMPLETE"))) == (0 if mode == "full" else 1)
    files = list(root.rglob("*.csv"))
    assert len(files) == len(expected)
    for p in files:
        with p.open() as f:
            (row,) = csv.DictReader(f)
        assert row["with_message"] == str(p.parent.name == "msg1")
        assert p.name == row["context_len"] + "_zs.csv"
    with pytest.raises(FileExistsError if mode == "full" else SystemExit):
        gpt.main()
    assert len(calls) == len(expected)


def test_invalid_paper_options_and_api_failure(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        parse_command(["--base", *ARGS["paper"]])
    root = tmp_path / "gpt"
    calls = fake_gpt(monkeypatch, root, "paper")
    with monkeypatch.context() as m:
        m.setattr(sys, "argv", sys.argv + ["--context-windows", "1024"])
        with pytest.raises(SystemExit):
            gpt.main()
    assert not calls and not root.exists()

    def fail(**kwargs):
        raise RuntimeError("simulated API failure")

    monkeypatch.setattr(gpt.llms, "openai_api_call", fail)
    with pytest.raises(RuntimeError, match="simulated"):
        gpt.main()
    assert len(calls) == 1
    assert all(len(p.read_text().splitlines()) == 1 for p in root.rglob("*.csv"))


@pytest.mark.parametrize("stage", ["render", "save"])
def test_gpt_partial_cells_never_marked_complete(tmp_path, monkeypatch, stage):
    root = tmp_path / "gpt"
    fake_gpt(monkeypatch, root, "paper")
    if stage == "render":
        monkeypatch.setattr(
            gpt.rq_main, "add_truncated_commits", lambda **kw: kw["tangled_df"].iloc[:0]
        )
    else:
        monkeypatch.setattr(gpt, "measure_performance", lambda **kw: None)
    with pytest.raises(ValueError, match="changed test rows|incomplete"):
        gpt.main()
    assert not list(root.rglob("COMPLETE"))


@pytest.mark.parametrize("options", [["--limit", "20"], ["--context-windows", "12288"]])
def test_gpt_preview_also_rejects_conflicting_options(monkeypatch, options):
    monkeypatch.setattr(sys, "argv", ["gpt", "--dry-run", *ARGS["paper"], *options])
    with pytest.raises(SystemExit):
        gpt.main()


@pytest.mark.parametrize(
    "args",
    [
        ["--context-windows", "12288"],
        ["--context-windows", "99999"],
        ["--mess", "on", "--context-windows", "1024"],
        ["--plan", "none.json"],
        ARGS["paper"] * 2,
    ],
)
def test_no_implicit_both_or_abbreviation(args, monkeypatch):
    assert_rejected(args, monkeypatch)


def test_reject_changed_split_even_when_size_matches(tmp_path, monkeypatch):
    calls = fake_gpt(monkeypatch, tmp_path / "gpt", "paper")
    monkeypatch.setattr(
        gpt,
        "canonical_test",
        lambda: pd.DataFrame({"types": ['["fix"]'], "shas": ['["wrong"]']}),
    )
    with pytest.raises(ValueError, match="test split"):
        gpt.main()
    assert not calls


@pytest.mark.parametrize(
    "column,value",
    [
        ("predicted_types", '["oops"]'),
        ("precision", "42"),
        ("inference_time", "3000.0"),
    ],
)
def test_gpt_verify_detects_later_edits(tmp_path, monkeypatch, column, value):
    root = tmp_path / "gpt"
    calls = fake_gpt(monkeypatch, root, "paper")
    gpt.main()
    directory = next(root.iterdir())
    monkeypatch.setattr(
        sys, "argv", ["gpt", "--verify-only", str(directory), *ARGS["paper"]]
    )
    gpt.main()
    p = next(directory.rglob("*.csv"))
    frame = pd.read_csv(p, dtype=str)
    frame.loc[0, column] = value
    frame.to_csv(p, index=False)
    with pytest.raises(
        ValueError, match="invalid prediction|inconsistent metrics|files changed"
    ):
        gpt.main()
    assert len(calls) == 6


def test_resume_rejects_wrong_output_root(tmp_path):
    with pytest.raises(SystemExit):
        parse_command(
            [
                "--base",
                *ARGS["paper"],
                "--resume",
                "--run-directory",
                str(tmp_path / "model" / "run"),
                "--output",
                str(tmp_path / "other"),
            ]
        )
