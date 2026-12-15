"""CPU input contracts only. No credentials, GPU, or API required."""

import json

import pandas as pd
import pytest
import tiktoken

from RQ.main import add_truncated_commits
from RQ.SLM.unsloth.data import load_local_split


def test_exact_fit_preserves_uneven_unicode_segments_and_order():
    enc = tiktoken.get_encoding("cl100k_base")
    diffs = ["a", "diff --git a/b b/b\n" + "길이가 다른 변경\n" * 100]
    frame = pd.DataFrame([{"commit_message": "m", "diff": json.dumps(diffs)}])
    prefix = "- The given commit message: m\n - The given commit diff: "
    full = prefix + "\n".join(diffs)
    limit = len(enc.encode(full))
    assert add_truncated_commits(frame, limit, True).truncated_commit[0] == full
    for budget in (limit - 1, 120, 121, 122):
        out = add_truncated_commits(frame, budget, True).truncated_commit[0]
        assert len(enc.encode(out)) <= budget and full.startswith(out)
        assert "\ufffd" not in out
    with pytest.raises(ValueError):
        add_truncated_commits(frame, 1, True)


@pytest.mark.parametrize("limit", [1024, 2048, 4096, 8192, 12288])
@pytest.mark.parametrize("with_message", [False, True])
def test_real_split_preserves_fitting_commits_and_stays_in_budget(limit, with_message):
    rows = load_local_split("test")
    assert len(rows) == 350
    frame = pd.DataFrame([dict(row.as_mapping()) for row in rows])
    result = add_truncated_commits(frame, limit, with_message)
    assert list(result.shas) == list(frame.shas)
    enc = tiktoken.get_encoding("cl100k_base")
    for row in result.itertuples():
        msg = row.commit_message if with_message else ""
        prefix = f"- The given commit message: {msg}\n - The given commit diff: "
        full = prefix + "\n".join(json.loads(row.diff))
        assert row.truncated_commit.startswith(prefix)
        assert len(enc.encode(row.truncated_commit)) == row.token_length <= limit
        if len(enc.encode(full)) <= limit or limit == 12288:
            assert row.truncated_commit == full


def test_overflow_keeps_equal_prefix_caps_without_redistributing_slack():
    enc = tiktoken.get_encoding("cl100k_base")
    diffs = ["x", " alpha" * 120, " beta" * 120]
    frame = pd.DataFrame([{"commit_message": "m", "diff": json.dumps(diffs)}])
    prefix = "- The given commit message: m\n - The given commit diff: "
    limit = 120
    cap = (limit - len(enc.encode(prefix + "\n\n"))) // len(diffs)
    text = add_truncated_commits(frame, limit, True).truncated_commit[0]
    parts = text.removeprefix(prefix).split("\n")
    assert parts[0] == "x"
    assert 0 < len(enc.encode(parts[1])) == len(enc.encode(parts[2])) <= cap
    assert all(diff.startswith(part) for diff, part in zip(diffs, parts))
    assert len(enc.encode(text)) < limit


def test_full_budget_message_toggle_changes_only_message_on_uneven_test_row():
    row = load_local_split("test")[73]
    frame = pd.DataFrame([dict(row.as_mapping())])
    full = "\n".join(json.loads(row.diff))
    for include in (False, True):
        msg = row.commit_message if include else ""
        text = add_truncated_commits(frame, 12288, include).truncated_commit[0]
        assert (
            text
            == f"- The given commit message: {msg}\n - The given commit diff: {full}"
        )
