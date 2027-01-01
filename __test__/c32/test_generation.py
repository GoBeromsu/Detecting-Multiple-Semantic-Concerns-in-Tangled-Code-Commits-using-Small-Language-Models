import pytest

from RQ.SLM.c32.common import IntegrityError
from RQ.SLM.c32.contract import frontier, verify_stress
from RQ.SLM.c32.generation import processors


def test_effective_logits():
    """The project conftest mocks torch in pytest. Exercise real tensors in a clean child."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            sys.executable,
            "-IB",
            "-c",
            "import sys,runpy;sys.path.insert(0,sys.argv[1]);runpy.run_path(sys.argv[2])['_check_logits']()",
            str(root),
            str(Path(__file__).resolve()),
        ],
        cwd=root,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1"),
        check=True,
        timeout=90,
    )


def _check_logits():
    import torch

    class Mask:
        def __call__(self, input_ids, scores):
            z = scores.clone()
            z[:, 10] = -float("inf")
            return z

    scores = torch.linspace(2.0, -1.0, 40, dtype=torch.float64)[None, :]
    ids = torch.tensor([[1, 3, 0, 2, 2, 10]])
    pipe = processors(Mask(), 2)
    masked = pipe[0](ids, scores)
    biased = pipe[1](ids, masked)
    assert biased[0, 1] == scores[0, 1] and biased[0, 3] == scores[0, 3]
    assert torch.equal(biased[0, [0, 2]], scores[0, [0, 2]] - 1.5)
    assert torch.isneginf(biased[0, 10])
    expected = masked.clone()
    expected[0, [0, 2]] -= 1.5
    expected /= 0.7
    expected[expected < torch.topk(expected, 20).values[0, -1]] = -float("inf")
    ordered, idx = torch.sort(expected, descending=True)
    probs = ordered.softmax(-1)
    expected[0, idx[0, (probs.cumsum(-1) - probs)[0] >= 0.8]] = -float("inf")
    assert ids.dtype == torch.long and scores.is_floating_point()

    def apply_all(processor, inputs, logits):
        return processor(inputs, logits)

    actual = apply_all(pipe, ids, scores)
    torch.testing.assert_close(actual.softmax(-1), expected.softmax(-1))
    assert [type(p).__name__ for p in pipe] == [
        "Mask",
        "GeneratedPresence",
        "TemperatureLogitsWarper",
        "TopKLogitsWarper",
        "TopPLogitsWarper",
    ]


def test_frontier():
    rows = [{"I": i, "O": o} for i, o in [(15, 1), (13, 9), (5, 11), (10, 1)]]
    assert frontier(rows) == [(15, 1), (13, 9), (5, 11)]
    p = [
        {"I": i, "O": o, "produced": o, "end": "forced_budget", "free_mib": 19000}
        for i, o in frontier(rows)
    ]
    for bad in [
        p[::2],
        [p[0], dict(p[1], end="eos"), p[2]],
        [p[0], dict(p[1], produced=8), p[2]],
    ]:
        with pytest.raises(IntegrityError):
            verify_stress(rows, bad)
    verify_stress(rows, p)
