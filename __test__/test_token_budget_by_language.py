"""Pins the Linguist-based language rules used by datasets/scripts/analyze_token_budget_by_language.py."""

from analyze_token_budget_by_language import Linguist, wc_l

LINGUIST = Linguist()


def test_extension_maps_to_programming_language_and_group() -> None:
    assert LINGUIST.detect("src/app.ts", "")[0] == "TypeScript"
    lang = LINGUIST.detect("src/App.tsx", "")[0]
    assert lang == "TSX" and LINGUIST.group(lang) == "TypeScript"
    assert LINGUIST.is_programming("Java")


def test_heuristics_disambiguate_shared_extensions() -> None:
    assert LINGUIST.detect("src/lib.rs", "use std::io;\nfn main() {}\n")[0] == "Rust"
    md = LINGUIST.detect("README.md", "# Title\n")[0]
    assert md == "Markdown" and not LINGUIST.is_programming(md)


def test_data_files_are_not_programming() -> None:
    for path in ("package.json", ".github/workflows/ci.yml", "pom.xml"):
        assert not LINGUIST.is_programming(LINGUIST.detect(path, "")[0])


def test_every_vendored_heuristic_pattern_compiles() -> None:
    assert LINGUIST.all_patterns_compile() > 100


def test_wc_l_counts_unterminated_last_line() -> None:
    assert wc_l("") == 0
    assert wc_l("a\nb\n") == 2
    assert wc_l("a\nb") == 2
