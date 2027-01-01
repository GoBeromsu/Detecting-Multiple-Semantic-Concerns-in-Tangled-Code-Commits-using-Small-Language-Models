import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from RQ.GPT import infer


def test_paper_does_not_repurpose_explicit_windows(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['gpt', '--context-windows', '1024'])
    args = infer.parse_args()
    assert args.context_windows == [1024] and not args.paper
    monkeypatch.setattr(sys, 'argv', ['gpt', '--paper', '--context-windows', '1024'])
    with pytest.raises(SystemExit):
        infer.parse_args()


def test_renderer_hash_matches_shared_renderer():
    expected = hashlib.sha256((Path(__file__).resolve().parents[1] / 'RQ' / 'main.py').read_bytes()).hexdigest()
    assert infer.renderer_sha256() == expected


def test_paper_reuses_row_seeds_across_conditions(monkeypatch, tmp_path):
    data = Mock()
    data.return_value.to_pandas.return_value = pd.DataFrame(
        {"types": ['["fix"]'] * 2, "shas": ['["a"]', '["b"]'], "diff": ['[]'] * 2}
    )
    request = Mock(return_value=["fix"])
    monkeypatch.setattr(infer, "load_dataset", data)
    monkeypatch.setattr(infer.llms, "openai_api_call", request)
    monkeypatch.setattr(sys, "argv", ["gpt", "--paper", "--seed", "1000042", "--results-dir", str(tmp_path)])
    infer.main()
    run = tmp_path / "seed_1000042"
    assert json.loads((run / "run_identity.json").read_text())["seed"] == 1000042
    assert [call.kwargs["seed"] for call in request.call_args_list] == [1000042, 1000043] * 6
    with pytest.raises(FileExistsError):
        infer.main()


def test_failed_request_adds_no_score(monkeypatch, tmp_path):
    monkeypatch.setattr(infer.llms, "openai_api_call", Mock(side_effect=RuntimeError("API failure")))
    data = pd.DataFrame([{"types": '["fix"]', "shas": '["a"]', "truncated_commit": "a"}])
    path = tmp_path / "results.csv"
    with pytest.raises(RuntimeError, match="row 0"):
        infer.measure_performance(infer.MODEL_NAME, data, "prompt", path, 1024, True, 42)
    assert not path.exists()


def test_explicit_budgets_reproduce_the_paper_and_preview_a_single_run(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", ["gpt", "--paper"])
    original = infer.parse_args()
    monkeypatch.setattr(sys, "argv", [
        "gpt", "--with-message", "12288", "8192", "4096", "2048", "1024", "--without-message", "12288",
    ])
    explicit = infer.parse_args()
    assert explicit.paper and explicit.conditions == original.conditions
    monkeypatch.setattr(infer, "load_dataset", lambda *a, **kw: pytest.fail("dataset request"))
    monkeypatch.setattr(sys, "argv", ["gpt", "--dry-run", "--without-message", "12288", "--results-dir", str(tmp_path)])
    infer.main()
    assert capsys.readouterr().out.splitlines()[1:] == ["  msg0/12288_zs.csv"]
    assert not list(tmp_path.iterdir())
