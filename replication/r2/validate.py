"""Certify aligned results, never reconstruct missing predictions."""
import ast
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

from inputs import CELLS, HERE, ROOT, TEST
from utils.eval import calculate_metrics
from utils.llms.constant import COMMIT_TYPES

MODELS = ('gpt-seed43', 'Qwen3.6-27B', 'Qwen3.6-27B-LoRA')
EXPECTED = {f'msg{int(m)}/{b}_zs.csv' for m, b in CELLS}


def sha(cell):
    return tuple(ast.literal_eval(cell))


def validate(base, historical=False):
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    ref = list(csv.DictReader(TEST.open(encoding='utf8')))
    keys = {sha(row['shas']): i for i, row in enumerate(ref)}
    assert len(keys) == len(ref) == 350
    renderer = hashlib.sha256((ROOT / 'RQ/main.py').read_bytes()).hexdigest()
    summary = []
    for model in MODELS:
        paths = sorted((base / model).glob('*/run_identity.json'))
        assert len(paths) == 3, (model, paths)
        for repeat, path in enumerate(paths, 1):
            run = path.parent
            identity = json.loads(path.read_text())
            assert identity['seed'] == 42 and identity['temperature'] == 0.3
            assert historical or identity.get('paper') is True
            if model == MODELS[0]:
                assert identity['model'] == 'gpt-4.1-2025-04-14'
                assert identity['dataset_repo'] == 'Berom0227/tangled-ccs-commits'
                assert identity['dataset_revision'] == '65b09af76f3e9badf4a28bf7a641b1d2930a26b5'
                assert identity['row_count'] == 350 and identity['max_tokens'] == 16384
            else:
                assert identity['model'] == model and identity['max_new_tokens'] == 128
                assert identity['ordered_test_shas'] == [list(k) for k in keys]
                assert identity['config_sha256'] == '6e0abb9388728416190c3f8092c5ec1bed0d7199c45b0ff70e58d714e2fbeeda'
                assert historical or identity['commit_renderer_sha256'] == renderer
                if model == MODELS[2]:
                    assert identity['adapter_sha256'] == 'cab1b99062f02e7aac31535fee6a8ab5268ac6d1396549855063e682d20b1224'
                else:
                    assert identity['adapter_sha256'] == 'base'
            actual = {str(f.relative_to(run)) for f in run.rglob('*.csv')}
            assert actual == EXPECTED, (run, actual ^ EXPECTED)
            failed = set()
            if model != MODELS[0]:
                for line in (run / 'failures.jsonl').read_text().splitlines():
                    entry = json.loads(line)
                    key = (entry['with_message'], entry['context_len'], entry['row_index'])
                    if historical and key[:2] not in CELLS:
                        continue
                    assert key[:2] in CELLS and key not in failed
                    assert keys[tuple(entry['shas'])] == key[2]
                    assert entry['error_message'] == 'duplicate label', (path, key, 'review failure')
                    labels = json.loads(entry['raw_output'])['types']
                    assert len(set(labels)) < len(labels) and set(labels) <= set(COMMIT_TYPES)
                    failed.add(key)
            for message, budget in CELLS:
                csvpath = run / f'msg{int(message)}/{budget}_zs.csv'
                expected = [i for i in range(350) if (message,budget,i) not in failed]
                rows = list(csv.DictReader(csvpath.open(encoding='utf8')))
                assert [keys[sha(row['shas'])] for row in rows] == expected, csvpath
                for i, row in zip(expected, rows):
                    assert int(row['context_len']) == budget
                    assert row['with_message'] in (str(message), str(int(message)))
                    assert int(row['concern_count']) == int(ref[i]['concern_count'])
                    actual = json.loads(row['actual_types'])
                    assert actual == json.loads(ref[i]['types'])
                    pred = json.loads(row['predicted_types'])
                    assert isinstance(pred, list) and pred and len(set(pred)) == len(pred) and set(pred) <= set(COMMIT_TYPES), (csvpath, i)
                    latency = float(row['inference_time'])
                    assert math.isfinite(latency) and latency > 0
                    for k, v in calculate_metrics(pred, actual).items():
                        x = row[k]
                        assert math.isclose(float({'True':1, 'False':0}.get(x,x)), float(v), abs_tol=1e-8), (csvpath, i, k)
                summary.append(dict(model=model, repeat=repeat, run=run.name, message=message,
                                    budget=budget, valid=len(rows), failures=350-len(rows)))
    assert len(summary) == 54 and sum(x['valid'] + x['failures'] for x in summary) == 18900
    print('Verified 54 CSVs, 18,900 attempts;', sum(x['failures'] for x in summary), 'logged invalid responses')
    return summary


if __name__ == '__main__':
    validate(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'raw')
