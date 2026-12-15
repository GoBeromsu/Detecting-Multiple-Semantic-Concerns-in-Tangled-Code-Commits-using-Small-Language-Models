"""Regenerate the exact commit-input index. No model calls or remote data needed."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import pandas as pd
import tiktoken

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from RQ.main import add_truncated_commits

TEST = ROOT / 'datasets/data/tangled_ccs_dataset_test.csv'
BUDGETS = (12288, 8192, 4096, 2048, 1024)
CELLS = [(False, 12288)] + [(True, b) for b in BUDGETS]


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def generate():
    if hashlib.sha256(TEST.read_bytes()).hexdigest() != '5d47e22b801eb6f92d526fbf3c12cf4fc217b1518f5ccd90867c12a86f6c5494':
        raise ValueError('Unexpected test split')
    df = pd.read_csv(TEST, keep_default_na=False)
    assert len(df) == df.shas.nunique() == 350
    enc = tiktoken.get_encoding('cl100k_base')
    dst = io.StringIO(newline='')
    writer = csv.writer(dst, lineterminator='\n')
    writer.writerow(['test_row', 'ordered_shas', 'concern_count', 'with_message', 'budget',
                     'full_tokens', 'rendered_tokens', 'truncated', 'rendered_sha256'])
    for msg, budget in CELLS:
        frame = add_truncated_commits(df, budget, msg)
        for i, row in enumerate(frame.itertuples()):
            bodies = json.loads(row.diff)
            prefix = f"- The given commit message: {row.commit_message if msg else ''}\n - The given commit diff: "
            full = prefix + '\n'.join(bodies)
            n = len(enc.encode(full))
            rendered = row.truncated_commit
            assert row.token_length == len(enc.encode(rendered)) <= budget
            assert rendered.startswith(prefix) and (rendered == full) == (n <= budget)
            assert budget != 12288 or rendered == full
            writer.writerow([i, row.shas, row.concern_count, int(msg), budget, n,
                             row.token_length, int(rendered != full), digest(rendered)])
    return dst.getvalue().encode('utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true', help='Create a new index, never overwrite.')
    output = HERE / 'inputs.csv'
    content = generate()
    if parser.parse_args().write:
        with output.open('xb') as stream:
            stream.write(content)
    if output.read_bytes() != content:
        raise SystemExit('Input index mismatch')
    print('Verified 2,100 rendered inputs:', hashlib.sha256(content).hexdigest())
