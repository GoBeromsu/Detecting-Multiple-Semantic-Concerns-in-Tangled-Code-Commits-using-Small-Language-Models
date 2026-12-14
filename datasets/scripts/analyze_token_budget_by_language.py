#!/usr/bin/env python3
"""How many diff lines fit in the first 1,024 tokens, per programming language,
and how many CCS commits exceed each token budget used in RQ3.

Input : datasets/data/CCS Dataset.csv  (Zeng et al., ICSE 2025; 2,000 commits; read-only)
Output: results/analysis/token_budget_by_language/
          lines_per_1024_tokens_by_language.{csv,md}   (Table A)
          budget_exceedance.{csv,md}                     (Table B)
          commits.csv                                    (per-commit values behind both tables)

Every measurement comes from a published library or data file, not from a hand-written rule:
  tokens    tiktoken, encoding cl100k_base (same encoding as RQ/main.py and build_repo_pool.py)
  diff/LOC  unidiff: PatchSet.from_string(git_diff); changed LOC = Line.is_added or Line.is_removed
  language  GitHub Linguist v9.8.2 data files vendored in datasets/scripts/linguist/
            (languages.yml + heuristics.yml, commit ebda35ed17a8c60935e25f0a9845507b1417e479).
            Strategy order follows Linguist: filename -> extension -> heuristics; a language
            counts only if Linguist types it `programming`; sub-languages roll up to their
            Linguist `group` (e.g. TSX -> TypeScript). When the diff slice leaves a file
            ambiguous, the heuristics are re-applied to the full file fetched from GitHub
            (cached in linguist/full_file_detections.csv; rebuild with --refresh-full-file-cache).

Run:  uv run python datasets/scripts/analyze_token_budget_by_language.py   (offline, ~20 s)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import posixpath
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import tiktoken
import yaml
from unidiff import PatchSet

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "datasets" / "data" / "CCS Dataset.csv"
DEFAULT_OUTPUT = ROOT / "results" / "analysis" / "token_budget_by_language"
LINGUIST_DIR = Path(__file__).resolve().parent / "linguist"
FULL_FILE_CACHE = LINGUIST_DIR / "full_file_detections.csv"
HEURISTICS_CONSIDER_BYTES = 50 * 1024  # Linguist::Heuristics only reads the first 50 KiB

ENCODING_NAME = "cl100k_base"
WINDOW = 1024
BUDGETS = (1024, 2048, 4096, 8192, 12288)  # RQ3 context lengths (RQ/analysis/config.yaml)
MIN_COMMITS = 30
NO_PROGRAMMING = "No programming-language file"


# --------------------------------------------------------------------------- Linguist
def _ruby_to_python_regex(pattern: str) -> str:
    """Translate the few Ruby-only constructs used in heuristics.yml into Python `re` syntax."""
    pattern = pattern.replace(r"\z", r"\Z")  # Ruby \z (absolute end) is Python \Z
    pattern = pattern.replace(r"[\s&&[^\r\n]]", r"[^\S\r\n]")  # Ruby class intersection
    pattern = pattern.replace("(?-m)", "")  # Ruby (?-m) = dot excludes newline, Python's default
    k = pattern.find("(?i)")
    if k > 0:  # Ruby allows a mid-pattern flag that applies to the rest; Python needs a scoped group
        pattern = pattern[:k] + "(?i:" + pattern[k + 4:] + ")"
    return pattern


class Linguist:
    """Filename / extension / heuristics strategies of github-linguist, driven by its own data files."""

    def __init__(self, directory: Path = LINGUIST_DIR) -> None:
        self.languages: Dict[str, dict] = yaml.safe_load((directory / "languages.yml").read_text(encoding="utf-8"))
        heur = yaml.safe_load((directory / "heuristics.yml").read_text(encoding="utf-8"))
        self.by_filename: Dict[str, List[str]] = defaultdict(list)
        self.by_extension: Dict[str, List[str]] = defaultdict(list)
        for name, spec in self.languages.items():
            for fn in spec.get("filenames", []):
                self.by_filename[fn].append(name)
            for ext in spec.get("extensions", []):
                self.by_extension[ext.lower()].append(name)
        self.named_patterns: Dict[str, object] = heur.get("named_patterns", {})
        self.disambiguations: List[dict] = heur.get("disambiguations", [])

    # Linguist: Language.find_by_extension tries the longest compound extension first (".d.ts" before ".ts").
    def _extension_candidates(self, basename: str) -> List[str]:
        parts = basename.lower().split(".")
        for i in range(1, len(parts)):
            hit = self.by_extension.get("." + ".".join(parts[i:]))
            if hit:
                return hit
        return []

    def _regexes(self, rule: dict, key: str) -> Optional[List[re.Pattern]]:
        raw = rule.get(key)
        if raw is None:
            return None
        items = raw if isinstance(raw, list) else [raw]  # a list is a union: any item may match
        return [re.compile(_ruby_to_python_regex(p), re.MULTILINE) for p in items]  # Ruby ^/$ are line anchors

    def _rule_matches(self, rule: dict, data: str) -> bool:
        if "and" in rule:
            return all(self._rule_matches(sub, data) for sub in rule["and"])
        if "named_pattern" in rule:
            rule = {"pattern": self.named_patterns[rule["named_pattern"]]}
        pos, neg = self._regexes(rule, "pattern"), self._regexes(rule, "negative_pattern")
        if pos is not None:
            return any(p.search(data) for p in pos)
        if neg is not None:
            return not any(p.search(data) for p in neg)
        return True  # a rule without a pattern always matches

    def _heuristics(self, basename: str, data: str) -> List[str]:
        low = basename.lower()
        data = data.encode("utf-8")[:HEURISTICS_CONSIDER_BYTES].decode("utf-8", errors="ignore")
        for block in self.disambiguations:
            if any(low.endswith(ext) for ext in block["extensions"]):
                for rule in block["rules"]:
                    if self._rule_matches(rule, data):
                        lang = rule["language"]
                        return [lang] if isinstance(lang, str) else list(lang)
                return []
        return []

    def all_patterns_compile(self) -> int:
        """Compile every heuristics pattern once; returns how many were compiled (raises on failure)."""
        n = 0
        for rule in [r for b in self.disambiguations for r in b["rules"]] + [
                {"pattern": p} for p in self.named_patterns.values()]:
            for sub in rule.get("and", [rule]):
                for key in ("pattern", "negative_pattern"):
                    n += len(self._regexes(sub, key) or [])
        return n

    def detect(self, path: str, data: str) -> Tuple[Optional[str], List[str]]:
        """Return (language, remaining_candidates). language is None when Linguist stays ambiguous/unknown."""
        base = posixpath.basename(path)
        candidates = list(self.by_filename.get(base, [])) or self._extension_candidates(base)
        if len(candidates) > 1:
            narrowed = self._heuristics(base, data)
            if narrowed:
                candidates = narrowed
        return (candidates[0] if len(candidates) == 1 else None), candidates

    def is_programming(self, language: Optional[str]) -> bool:
        return language is not None and self.languages[language]["type"] == "programming"

    def group(self, language: str) -> str:
        return self.languages[language].get("group", language)


# --------------------------------------------------------------------------- measures
def wc_l(text: str) -> int:
    """POSIX `wc -l` line count, plus one for a final line without a trailing newline."""
    return text.count("\n") + (0 if text == "" or text.endswith("\n") else 1)


def quartiles(values: Iterable[float]) -> Tuple[int, Optional[float], Optional[float], Optional[float]]:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return 0, None, None, None
    p25, med, p75 = np.percentile(arr, [25, 50, 75])  # numpy default (linear) interpolation
    return int(arr.size), float(med), float(p25), float(p75)


def fmt(med: Optional[float], p25: Optional[float], p75: Optional[float]) -> str:
    return "—" if med is None else f"{med:.0f} ({p25:.0f}–{p75:.0f})"


def _http_get(url: str) -> Optional[bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": "ccs-token-budget-analysis"})
    token = os.environ.get("GITHUB_TOKEN")
    if token and url.startswith("https://api.github.com/"):
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def fetch_full_file(repo: str, sha: str, path: str, removed: bool) -> Tuple[str, Optional[str]]:
    """File content as stored on GitHub: post-image at `sha`, or pre-image at its first parent if deleted."""
    ref = sha
    if removed:
        meta = _http_get(f"https://api.github.com/repos/{repo}/commits/{sha}")
        if meta is None:
            return "", None
        ref = json.loads(meta)["parents"][0]["sha"]
    raw = _http_get(f"https://raw.githubusercontent.com/{repo}/{ref}/{urllib.parse.quote(path)}")
    return ref, None if raw is None else raw.decode("utf-8", errors="replace")


def load_cache(path: Path) -> Dict[Tuple[str, str], dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {(r["sha"], r["path"]): r for r in csv.DictReader(f)}


def measure_commit(row: dict, enc: tiktoken.Encoding, linguist: Linguist,
                   cache: Dict[Tuple[str, str], dict], refresh: bool) -> dict:
    diff = row["git_diff"]
    sha = row["sha"]
    repo = row["commit_url"].split("github.com/", 1)[1].split("/commit", 1)[0]
    tokens = enc.encode(diff, disallowed_special=())
    patch = PatchSet.from_string(diff)

    loc_by_lang: Dict[str, int] = defaultdict(int)
    tok_by_lang: Dict[str, int] = defaultdict(int)
    unresolved: List[str] = []
    for pf in patch:
        body = "\n".join(line.value.rstrip("\n") for hunk in pf for line in hunk)
        lang, cands = linguist.detect(pf.path, body)
        if lang is None and any(linguist.is_programming(c) for c in cands):
            # The diff only shows a slice of the file; Linguist's heuristics are meant for the whole file.
            key = (sha, pf.path)
            if refresh and key not in cache:
                ref, content = fetch_full_file(repo, sha, pf.path, pf.is_removed_file)
                full = linguist.detect(pf.path, content)[0] if content is not None else None
                cache[key] = {"sha": sha, "path": pf.path, "repo": repo, "content_ref": ref,
                              "fetched": content is not None, "language": full or ""}
            lang = (cache.get(key) or {}).get("language") or None
            if lang is None:
                unresolved.append(f"{pf.path}:{'/'.join(cands)}")
        if lang is not None and linguist.is_programming(lang):
            group = linguist.group(lang)
            loc_by_lang[group] += pf.added + pf.removed
            tok_by_lang[group] += len(enc.encode(str(pf), disallowed_special=()))
    changed = [k for k, v in loc_by_lang.items() if v > 0]
    # dominant language = most changed LOC, then most tokens, then name (deterministic)
    language = min(changed, key=lambda k: (-loc_by_lang[k], -tok_by_lang[k], k)) if changed else NO_PROGRAMMING

    lines_1024: Optional[int] = None
    loc_1024: Optional[int] = None
    if len(tokens) > WINDOW:
        lines_1024 = wc_l(enc.decode(tokens[:WINDOW]))
        positions = sorted(ln.diff_line_no for pf in patch for h in pf for ln in h
                           if (ln.is_added or ln.is_removed) and ln.diff_line_no is not None)
        loc_1024 = int(np.searchsorted(positions, lines_1024, side="right"))

    return {
        "sha": sha,
        "repo": repo,
        "language": language,
        "tokens_diff": len(tokens),
        "tokens_message_diff": len(enc.encode(row["commit_message"] + "\n\n" + diff, disallowed_special=())),
        "diff_lines": wc_l(diff),
        "changed_loc": patch.added + patch.removed,
        "diff_lines_first_1024": lines_1024,
        "changed_loc_first_1024": loc_1024,
        "unresolved_programming_files": ";".join(unresolved),
    }


# --------------------------------------------------------------------------- tables
def table_a(recs: List[dict]) -> List[dict]:
    by = defaultdict(list)
    for r in recs:
        by[r["language"]].append(r)
    big = sorted((k for k in by if k != NO_PROGRAMMING and len(by[k]) >= MIN_COMMITS), key=lambda k: (-len(by[k]), k))
    other = [r for k in by if k != NO_PROGRAMMING and k not in big for r in by[k]]
    groups = [(k, by[k]) for k in big] + [
        (f"Other programming languages (n < {MIN_COMMITS} each)", other),
        (NO_PROGRAMMING, by[NO_PROGRAMMING]),
        ("All", recs),
    ]
    out = []
    for label, cs in groups:
        n, lm, l25, l75 = quartiles(r["diff_lines_first_1024"] for r in cs if r["diff_lines_first_1024"] is not None)
        _, cm, c25, c75 = quartiles(r["changed_loc_first_1024"] for r in cs if r["changed_loc_first_1024"] is not None)
        out.append({
            "language": label, "commits": len(cs), "repos": len({r["repo"] for r in cs}),
            "commits_over_1024_tokens": n,
            "diff_lines_median": lm, "diff_lines_p25": l25, "diff_lines_p75": l75,
            "changed_loc_median": cm, "changed_loc_p25": c25, "changed_loc_p75": c75,
        })
    return out


def table_b(recs: List[dict]) -> List[dict]:
    n = len(recs)
    out = []
    for b in BUDGETS:
        x = sum(r["tokens_diff"] > b for r in recs)
        y = sum(r["tokens_message_diff"] > b for r in recs)
        out.append({"budget_tokens": b, "denominator": n,
                    "n_diff_over": x, "pct_diff_over": round(100 * x / n, 2),
                    "n_message_diff_over": y, "pct_message_diff_over": round(100 * y / n, 2)})
    return out


def write_csv(path: Path, rows: List[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--full-file-cache", type=Path, default=FULL_FILE_CACHE,
                    help="Linguist results on full files for paths the diff alone leaves ambiguous")
    ap.add_argument("--refresh-full-file-cache", action="store_true",
                    help="fetch missing full files from GitHub (network; set GITHUB_TOKEN for the API rate limit)")
    args = ap.parse_args(argv)

    csv.field_size_limit(10**9)
    enc = tiktoken.get_encoding(ENCODING_NAME)
    linguist = Linguist()
    cache = load_cache(args.full_file_cache)
    with args.input.open(encoding="utf-8") as f:
        recs = [measure_commit(r, enc, linguist, cache, args.refresh_full_file_cache) for r in csv.DictReader(f)]
    if args.refresh_full_file_cache and cache:
        write_csv(args.full_file_cache, sorted(cache.values(), key=lambda r: (r["repo"], r["sha"], r["path"])))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "commits.csv", recs)

    a = table_a(recs)
    write_csv(args.output_dir / "lines_per_1024_tokens_by_language.csv", a)
    md_a = [
        f"# Table A — diff lines and changed LOC inside the first {WINDOW:,} cl100k tokens",
        "",
        f"Source: `{args.input.name}` ({len(recs):,} commits). Language = Linguist v9.8.2 programming language with the "
        "most changed LOC in the commit. Line counts are measured on commits whose diff exceeds "
        f"{WINDOW:,} tokens (the window is full); values are median (p25–p75).",
        "",
        f"| Language | #commits | #repos | #commits > {WINDOW:,} tokens | diff lines within first {WINDOW:,} tokens "
        f"| changed LOC within first {WINDOW:,} tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ] + [
        f"| {r['language']} | {r['commits']:,} | {r['repos']} | {r['commits_over_1024_tokens']} | "
        f"{fmt(r['diff_lines_median'], r['diff_lines_p25'], r['diff_lines_p75'])} | "
        f"{fmt(r['changed_loc_median'], r['changed_loc_p25'], r['changed_loc_p75'])} |"
        for r in a
    ]
    (args.output_dir / "lines_per_1024_tokens_by_language.md").write_text("\n".join(md_a) + "\n", encoding="utf-8")

    b = table_b(recs)
    write_csv(args.output_dir / "budget_exceedance.csv", b)
    md_b = [
        "# Table B — share of commits exceeding each RQ3 token budget",
        "",
        f"Denominator = {len(recs):,} commits. Message + diff = cl100k(commit_message + \"\\n\\n\" + git_diff).",
        "",
        "| Budget (tokens) | Commits exceeding (diff only) | Commits exceeding (message + diff) |",
        "|---:|---:|---:|",
    ] + [
        f"| {r['budget_tokens']:,} | {r['n_diff_over']} ({r['pct_diff_over']:.1f}%) | "
        f"{r['n_message_diff_over']} ({r['pct_message_diff_over']:.1f}%) |"
        for r in b
    ]
    (args.output_dir / "budget_exceedance.md").write_text("\n".join(md_b) + "\n", encoding="utf-8")

    unresolved = Counter(x.split(":", 1)[1] for r in recs for x in r["unresolved_programming_files"].split(";") if x)
    print("\n".join(md_a) + "\n\n" + "\n".join(md_b))
    print(f"\nFiles left ambiguous by Linguist (not counted as any language): {sum(unresolved.values())} "
          f"{dict(unresolved.most_common(10))}")
    print(f"Wrote {args.output_dir.relative_to(ROOT) if args.output_dir.is_relative_to(ROOT) else args.output_dir}/")


if __name__ == "__main__":
    main()
