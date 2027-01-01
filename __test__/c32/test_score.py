import json
from copy import deepcopy

import pytest

from RQ.SLM.c32.common import parse_output
from RQ.SLM.c32.prepare import transform, variations
from RQ.SLM.c32.score import aggregate, contrast, evaluate, original


def example():
    hashes = ["a" * 40, "b" * 40]
    parts = [
        "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-old\n+new\n@@ -7 +7 @@\n-a\n+b\n",
        "--- a/f\n+++ b/f\n@@ -4 +4 @@\n-up\n+down\n@@ -12,0 +13 @@\n+extra\n",
    ]
    messages = ["fix first", "test second"]
    types = ["fix", "test"]
    pool = {
        h: {
            "repo": "example",
            "sha": h,
            "git_diff": p,
            "annotated_type": t,
            "masked_commit_message": m,
        }
        for h, p, t, m in zip(hashes, parts, types, messages)
    }
    row = {
        "shas": json.dumps(hashes),
        "repo": "example",
        "diff": json.dumps(parts),
        "concern_count": 2,
        "types": json.dumps(types),
        "commit_message": ",".join(messages),
    }
    result = transform(row, pool, 5, "test")
    assert result is not None
    user, gold, issues = result
    assert not issues and gold["category"] == "overlap" and len(user["files"]) == 1
    assert user["message"] == "fix first,test second"
    return user, gold, [original(p) for p in parts]


def test_roundtrip():
    user, meta, orig = example()
    truth = meta["truth"]

    def score(output, inputs=user):
        return evaluate(inputs, truth, output, orig)

    def codes(r):
        return tuple(r[k] for k in ["q1", "q2", "q3"])

    assert codes(score(truth)) == (True, True, True)
    guess = deepcopy(truth)
    guess["groups"].reverse()
    for g in guess["groups"]:
        g["ids"].reverse()
    assert codes(score(guess)) == (True, True, True)
    x, y = guess["groups"]
    x["type"], y["type"] = y["type"], x["type"]
    assert codes(score(guess)) == (True, False, True)
    x["ids"][0], y["ids"][0] = y["ids"][0], x["ids"][0]
    assert codes(score(guess)) == (False, False, False)
    for before, after in [("@@ -1 +1 @@", "@@ -9 +9 @@"), ("+new", "+different")]:
        altered = deepcopy(user)
        for h in altered["hunks"].values():
            h["patch"] = h["patch"].replace(before, after)
        assert codes(score(truth, altered)) == (True, True, False)
    for tag, hid in [
        ("duplicate", next(iter(user["hunks"]))),
        ("unknown", "Z"),
        ("missing", None),
    ]:
        bad = deepcopy(truth)
        ids = bad["groups"][0]["ids"]
        if hid:
            ids.append(hid)
        else:
            ids.pop()
        r = score(bad)
        assert not r["valid"] and tag in r.get("errors", []) and r["ri"] is None
        assert codes(r) == (False, False, False)
    split = score({"groups": [{"ids": [i], "type": "fix"} for i in user["hunks"]]})
    merged = score({"groups": [{"ids": list(user["hunks"]), "type": "fix"}]})
    assert (
        "oversplit" in split
        and "overmerge" in split
        and "oversplit" in merged
        and "overmerge" in merged
    )
    assert (
        split["oversplit"]
        and not split["overmerge"]
        and split["ri"] == pytest.approx(2 / 3)
    )
    assert (
        merged["overmerge"]
        and not merged["oversplit"]
        and merged["ri"] == pytest.approx(1 / 3)
    )
    assert aggregate([r, split, merged, score(truth)])["rates"]["q1"] == 0.25
    paired = contrast({"a": score(truth), "b": r}, {"a": merged, "b": split})
    assert (
        paired["ri_n"] == 1
        and paired["left_ri"] == 1
        and paired["right_ri"] == merged["ri"]
    )
    assert paired["q1"] == {"delta": 0.5, "improved": 1, "worse": 0}


def test_input_and_output_contract():
    user, _meta, _ = example()
    arms = variations(user, 2, ["test", "fix"])
    assert arms["B"] == dict(arms["A"], original_group_count=2)
    assert arms["C"] == dict(arms["A"], predicted_types=["fix", "test"])
    # B and C are hints. A different valid partition is not a serialization error.
    raw = json.dumps({"groups": [{"ids": list(user["hunks"]), "type": "docs"}]})
    assert parse_output(raw, user["hunks"])[1] == []
    assert parse_output(raw, user["hunks"], True)[1] == ["token_limit"]
    for bad in [
        '{"groups":[],"groups":[]}',
        "null",
        "{}",
        '{"groups":42}',
        '{"groups":[]}',
        "oops",
    ]:
        assert parse_output(bad, user["hunks"])[0] is None
