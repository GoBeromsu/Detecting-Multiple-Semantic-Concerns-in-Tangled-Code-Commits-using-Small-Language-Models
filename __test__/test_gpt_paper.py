import hashlib
import sys
from pathlib import Path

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
