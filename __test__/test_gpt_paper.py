import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from RQ.GPT import infer


R2 = [
    "--commit-message", "yes", "--token-budget", "12288", "8192", "4096", "2048", "1024",
    "--commit-message", "no", "--token-budget", "12288",
]


def test_token_budgets_alone_keep_gpt_window_order_and_both_message_settings(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["gpt", "--token-budget", "512", "1024"])
    args = infer.parse_args()
    assert args.context_windows == [512, 1024] and not args.paper
    assert args.conditions == ((False, 512), (True, 512), (False, 1024), (True, 1024))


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
    monkeypatch.setattr(sys, "argv", ["gpt", *R2, "--seed", "1000042", "--results-dir", str(tmp_path)])
    infer.main()
    run = tmp_path / "seed_1000042"
    identity = json.loads((run / "run_identity.json").read_text())
    assert identity["seed"] == 1000042 and identity["paper"] is True
    assert "conditions" not in identity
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
    monkeypatch.setattr(sys, "argv", ["gpt", *R2])
    assert infer.parse_args().conditions == (
        (False, 12288), (True, 12288), (True, 8192), (True, 4096), (True, 2048), (True, 1024)
    )
    monkeypatch.setattr(infer, "load_dataset", lambda *a, **kw: pytest.fail("dataset request"))
    monkeypatch.setattr(sys, "argv", ["gpt", "--dry-run", "--commit-message", "no", "--token-budget", "12288", "--results-dir", str(tmp_path)])
    infer.main()
    assert capsys.readouterr().out.splitlines()[1:] == ["  commit message no · 12288 tokens · msg0/12288_zs.csv"]
    assert not list(tmp_path.iterdir())
