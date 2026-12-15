"""Audit file headers and hunk markers; no reallocation or changes to inference."""
import json
import re
import pandas as pd
from inputs import TEST, CELLS, HERE, add_truncated_commits, tiktoken


def audit():
    data = pd.read_csv(TEST, keep_default_na=False)
    enc = tiktoken.get_encoding('cl100k_base')
    rows = []
    files = re.compile(r'^diff --git [^\n]*', re.M)
    hunks = re.compile(r'^@@ -[^\n]*? \+[^\n]*? @@[^\n]*', re.M)
    for msg, budget in CELLS:
        rendered = add_truncated_commits(data, budget, msg)
        for i, row in enumerate(rendered.itertuples()):
            message = row.commit_message if msg else ''
            label = f'- The given commit message: {message}\n - The given commit diff: '
            bodies = json.loads(row.diff)
            full = label + '\n'.join(bodies)
            tokens = [enc.encode(d) for d in bodies]
            # Legacy RQ/main.py (254a976): counted the message, not labels/separators.
            old_cap = max(0, budget - len(enc.encode(message))) // len(bodies)
            old = [enc.decode(t[:old_cap]) for t in tokens]
            prior = label + '\n'.join(old)
            parts = bodies
            if len(enc.encode(full)) > budget:
                fixed = label + '\n' * (len(bodies) - 1)
                cap = (budget - len(enc.encode(fixed))) // len(bodies)
                while cap >= 0:
                    parts = [enc.decode_bytes(t[:cap]).decode('utf8', 'ignore') for t in tokens]
                    if len(enc.encode(label + '\n'.join(parts))) <= budget:
                        break
                    cap -= 1
            assert label + '\n'.join(parts) == row.truncated_commit
            lost = restored = missing = previous = first_headers = first_markers = 0
            for body, before, part in zip(bodies, old, parts):
                assert part and body.startswith(part)
                headers = list(files.finditer(body))
                markers = list(hunks.finditer(body))
                first_headers += int(bool(headers) and headers[0].end() > len(part))
                first_markers += int(bool(markers) and markers[0].end() > len(part))
                for h in headers:
                    previous += h.end() > len(before)
                    missing += h.end() > len(part)
                    lost += len(part) < h.end() <= len(before)
                    restored += len(before) < h.end() <= len(part)
            rows.append(dict(test_row=i, with_message=int(msg), budget=budget,
                             changed=int(prior != row.truncated_commit),
                             unnecessary_cut_fixed=int(prior != full and full == row.truncated_commit),
                             old_over_budget=int(len(enc.encode(prior)) > budget),
                             old_missing=previous, missing=missing, newly_missing=lost,
                             restored=restored, first_header_missing=first_headers,
                             first_hunk_marker_missing=first_markers))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    frame = audit()
    path = HERE / 'boundaries.csv'
    if path.exists():
        pd.testing.assert_frame_equal(frame, pd.read_csv(path))
    else:
        frame.to_csv(path, index=False)
    print(frame.drop(columns='test_row').groupby(['with_message','budget']).sum().to_string())
