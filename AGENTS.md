# Replication package: Detecting Multiple Semantic Concerns in Tangled Code Commits

This repository is the public replication package for the paper by Beomsu Koh, Neil Walkinshaw and Donghwan Shin (University of Sheffield). The paper is [arXiv:2601.21298](https://arxiv.org/abs/2601.21298) and is in its second revision at Empirical Software Engineering (EMSE-D-26-00042R1). The code builds the tangled-commit dataset, runs GPT-4.1 and Qwen inference, fine-tunes Qwen with LoRA, and analyses RQ1 to RQ4.

Reviewers and readers use this repository to check the numbers in the paper. A wrong path, a changed result file or a broken reproduction command is a visible error in a published artifact. So treat every change to `results/`, `supplementary/`, `RQ/analysis/config.yaml` and `README.md` as a change to the evidence of the paper.

## Layout

```
├── app.py                     # Streamlit app that runs and inspects evaluations (uses visual_eval/)
├── RQ/
│   ├── GPT/infer.py           # GPT-4.1 zero-shot inference -> results/gpt/
│   ├── SLM/                   # Qwen3.6-27B, see RQ/SLM/AGENTS.md
│   ├── analysis/              # RQ1-4 analysis, see RQ/analysis/AGENTS.md
│   └── main.py                # token-truncation helper, not the analysis entry point
├── datasets/                  # dataset pipeline, see datasets/AGENTS.md
├── utils/                     # metrics, prompts, LLM clients
├── visual_eval/               # Streamlit components
├── scripts/blackwell/         # helpers for the local 27B GPU host
├── results/                   # model outputs and generated analysis
├── supplementary/             # copies of the generated mean and CI tables
└── __test__/                  # CPU-only pytest suite
```

`CLAUDE.md` only points to this file and the three scoped files. Keep all guidance here so that the two files cannot drift apart.

## Results and versions

`main` tracks the latest reviewed replication package. Keep one active result set in `results/` and check it against the manuscript before submission.

- `results/gpt/`, `results/Qwen3.6-27B/` and `results/Qwen3.6-27B-LoRA/` hold three repeated runs per model and their `avg_result/` aggregates.
- `results/analysis/RQ1` to `RQ4` are generated from these by `RQ/analysis/run.py`.
- `supplementary/` holds seven tables copied by hand from `results/analysis/RQ1` to `RQ3`. No script writes them, so copy them again whenever their sources change. Each file must stay byte-identical to its source (for example, `supplementary/performance_summary.csv` and `results/analysis/RQ1/pf_summary/performance_summary.csv`).
- The other folders in `results/analysis/` are dataset diagnostics from `datasets/scripts/`. They do not read model outputs.

Within a revision, replace the active results in place. Preserve earlier runs through Git history and link the previous commit and the results PR in the draft release notes. Record what changed in the inputs, runs, analysis and reproduction commands.

Reserve release tags for milestones such as the dissertation, initial submission and each submitted revision. A rerun, seed change or refactor within a revision needs no new tag.

Folder names carry only the model name. Each run records its settings in `run_identity.json`. All models use the run seed (42, 1000042 or 2000042) plus the zero-based row index. The number 43 is the seed for tangled-commit sampling in `datasets/`. The train and test repository split itself is deterministic.

The arXiv v1 and v3 releases also cover EMSE R0 and R1. `arxiv-v1-results` is a data tag. `emse-r2` is a draft until submission.

| Tag | Milestone |
|-----|-----------|
| `dissertation` | MSc dissertation deadline, 2025-09-08 |
| `arxiv-v1`, `emse-r0` | arXiv v1 and the initial EMSE submission (Qwen3-14B) |
| `arxiv-v2` | arXiv v2 (Qwen3.6-27B) |
| `arxiv-v3`, `emse-r1` | arXiv v3 and the first EMSE revision |
| `arxiv-v1-results` | Last commit that holds the Qwen3-14B result folders |
| `emse-r2` | Second EMSE revision. The release is a draft, and GitHub creates the tag when the draft is published at submission |

To rerun the arXiv v1 analysis, follow "Earlier versions" in `README.md`. Use a separate clone at tag `arxiv-v1` with its own environment. Do not run it with the `.venv` of this checkout: its editable install imports `RQ` from this checkout, so the run silently analyses the current 27B results.

## Commands

```bash
uv sync --frozen --extra dev           # dependencies (GPU host: --extra local-gpu)
uv run --frozen --extra dev python -m pytest __test__ RQ/analysis -q  # CPU tests
uv run python RQ/analysis/run.py --all # regenerate results/analysis/
streamlit run app.py                   # Streamlit evaluation app
```

## Verification

A change is done when the check for its type passes:

- Code: the CPU tests above pass. CI runs the same suite on pushes to `main` and on pull requests.
- Analysis code, config or result paths: start from a clean `git status`, run `uv run python RQ/analysis/run.py --all`, and read the log. A script that cannot find an input prints a warning, writes nothing and still reports `SUCCESS`, so an old output file can survive and look current. To prevent that, delete the outputs first: `rm -rf results/analysis/RQ1 results/analysis/RQ2 results/analysis/RQ3 results/analysis/RQ4`. Then run the analysis. Every RQ must report `SUCCESS`, and the log must have no `[SKIP]` line and no warning about a missing file, column or data. `git status --short results/analysis` must show no deleted file, because a deleted file means a script did not write its output. When run folders, result paths or the aggregation code change, rebuild the aggregates before the analysis. For each model folder, delete `results/<model>/avg_result/` and run `uv run python RQ/analysis/data_aggregation/aggregate_experiments.py --model <model>`. The aggregator can skip a model after printing an error, so check the log for errors. Each model must have three run folders, and each run folder must hold one CSV for every condition that the paper uses (five budgets with the message and 12288 without). The aggregator silently merges whatever files exist, so a run that lacks a condition still produces a complete-looking `avg_result/`. Rejected LoRA outputs stay in `failures.jsonl` and are the only allowed missing rows. An unchanged run set rebuilds byte-identical aggregates. Then compare the outputs with `git diff`. CSV files must be byte-identical. JSON files must be identical except for timestamp fields. PNG files can differ in bytes between machines, so compare a PNG against a run of `main` on the same machine before you treat it as a change. Restore only the files you checked, by path, with `git restore <file>`. Check that each `supplementary/` file is still byte-identical to its source with `cmp`.
- Reproduction commands in `README.md`: run the analysis commands as written in a fresh clone. Training, inference and upload commands need approval first (see Approval).

## Rules

- Do not edit `results/` or `results/analysis/` by hand. Regenerate them with the inference scripts or `run.py`, so that every number traces to code.
- The historical 14B pipeline and Stanage jobs remain available through the tags above.
- Python is pinned to 3.12, but the package floor is 3.10. Do not use syntax that needs 3.11 or later, such as `type X = ...` statements.
- `RQ/SLM/unsloth/` must have 0 errors and 0 warnings under basedpyright, without `Any` or `# type: ignore`. Use `cast` only after a runtime check that proves the type, as `_memory_worker.py` does.
- `README.md` is the public front door. It carries the paper link, the authors, the Sheffield attribution and the citation. Update it in the same change when results, paths or tags change.

## Approval

Do these steps without asking: read code, run tests and the analysis, edit code and documentation on a branch, open a pull request, and restore generated files that you checked differ only in timestamps or PNG rendering. The verification steps above may delete and regenerate the derived folders `results/analysis/RQ1` to `RQ4` and `results/<model>/avg_result/` in a checkout with no other uncommitted change. They never delete the timestamped run folders or `failures.jsonl`, because those are the raw evidence and cannot be regenerated without a new run.

Ask the author before these steps, because they change published evidence or cost money:

- Merge into `main`.
- Create, move or delete a tag or a release.
- Commit a change to any file under `results/` or `supplementary/`, or delete a run folder.
- Publish anything to Hugging Face. `datasets/scripts/upload_to_huggingface.py` overwrites the public dataset files and deletes a fixed list of obsolete remote files. Run it with `--dry-run` first and show the author the result. A full 27B training run uploads its adapter when it finishes, even with `--max-steps`. The historical 14B training and conversion scripts also upload.
- Run GPT inference (API cost) or any command that allocates GPU memory. This includes memory qualification, template inspection, smoke training and the inference canary, and it overrides the runbook where `RQ/SLM/unsloth/RUNBOOK.md` lets an agent run those steps alone.
- Force-push.

## Facts

- RQ numbering: RQ1 concern count, RQ2 commit message, RQ3 token budget, RQ4 efficiency.
- LoRA uses rank 32 and alpha 48. The 27B path uses dropout 0.05.
- Concern types and default DataFrame columns are in `utils/llms/constant.py` (`COMMIT_TYPES`, `DEFAULT_DF_COLUMNS`).
- Environment variables: `OPENAI_API_KEY` (GPT inference), `HF_HUB_TOKEN` (Hugging Face, model tooling; the dataset uploader reads other names, see `datasets/AGENTS.md`), `WANDB_API_KEY` (27B training).
- The wheel packages only `utils` and `visual_eval` (hatchling).
