# datasets: three-stage tangled-commit pipeline

These scripts build the multi-concern commit dataset. Run the stages in order. Each stage reads the output of the previous one.

| Stage | Script | Input -> output |
|-------|--------|-----------------|
| 1 | `scripts/build_repo_pool.py` | `data/CCS Dataset.csv` -> `data/repo_grouped_pool.csv` |
| 2 | `scripts/generate_repo_tangled.py` | pool -> `data/tangled_ccs_dataset_{train,test}.csv` and `data/repo_split.json` |
| 3 | `scripts/validate_repo_dataset.py` | all of the above -> PASS or FAIL report and distribution charts |
| Upload | `scripts/upload_to_huggingface.py` | validated CSVs -> Hugging Face dataset. Deletes remote files that are no longer local. Ask the author first and run `--dry-run` before a real upload |

- Stage 1 maps the taxonomy to seven types (style and perf become refactor, chore is dropped). It keeps commits of at most 12,288 tokens (`cl100k_base`) and repositories with at least five types.
- Stage 2 tangles commits only within one repository, so that coding style cannot leak across repositories. Commit selection is seeded (`SEED=43`) and reuse-weighted. The 80/20 repository-disjoint split is a deterministic greedy assignment and uses no seed.
- Stage 3 checks repository disjointness, per-type uniformity, exact row counts per concern count, no duplicate SHA sets, and the token budget with tiktoken.

The other scripts (`analyze_*`, `concern_token_boxplot`, `audit_combination_coverage`, `verify_hf_sync`, `plot_*`, `structural_validity/`) are diagnostics. They are not part of the build chain. Their outputs are in `results/analysis/` outside the `RQ<N>` folders.

## Invariants

The scripts assert these and fail loudly if they break.

- `SEED=43`, `MAX_TOKENS=12288`, seven types, concern counts 1 to 5.
- Train: 1,400 rows (280 per count, 21 repositories). Test: 350 rows (70 per count, 15 repositories).
- Per-type deviation is 0.00 percentage points. Train and test repositories are disjoint.
- `PINNED_TRAIN_REPO="camunda/zeebe"`.
- The 27B path (`RQ/SLM/unsloth/`) uses all 1,400 training rows. It excludes no rows for length.

## Conventions

- The CSV columns `types` and `shas` are JSON-encoded. Parse them with `json.loads`.
- Stage 2 copies the previous train and test CSVs to `data/legacy/` before it overwrites them.

## Rules

- Do not edit `data/*.csv` by hand. Regenerate them with the stage that owns them, so that the dataset stays reproducible from the seed.
- Do not add quality filters beyond the token budget. The design keeps every commit within the budget.
