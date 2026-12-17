# RQ/analysis: RQ1-4 dispatcher

`run.py` runs the 17 analysis scripts that `config.yaml` lists. This folder is not a library. Run everything through `run.py`.

```bash
uv run python RQ/analysis/run.py --rq 1 2 3 4   # selected RQs
uv run python RQ/analysis/run.py --all          # every RQ
uv run python RQ/analysis/run.py --list         # list the scripts without running them
```

For each script, `run.py` starts `python -m RQ.analysis.RQ<N>.<module>` as a subprocess. The module name is the `file` field of the entry without `.py`, with hyphens changed to underscores. When you add a script to `config.yaml`, check that `run.py --list` shows it and that the module path resolves.

## Configuration

`config.yaml` sets the paths for almost every script:

- `common`: token budgets `[1024, 2048, 4096, 8192, 12288]` and default budget 12288. The output folder `results/analysis` is fixed in `RQ/analysis/__init__.py`, not by `common.output_base`.
- `models`: GPT-4.1, Qwen and QwenFT, bound to `results/gpt`, `results/Qwen3.6-27B` and `results/Qwen3.6-27B-LoRA`. CSV paths follow `msg{msg}/{context}_zs.csv`.
- `rq1` to `rq4`: name, description, and each script's file and input CSVs. Only RQ4 scripts list `required_columns`.

One exception: `RQ2/msg_impact_analysis.py` has its own default paths in `DEFAULT_MODEL_CONFIGS` and does not read `config.yaml`. When you change a result path, change it there too.

## The four RQs

| RQ | Question | Primary columns |
|----|----------|-----------------|
| RQ1 | Effect of concern count | `hamming_loss` by `concern_count` |
| RQ2 | Effect of the commit message | `hamming_loss` by `with_message` (0 or 1) |
| RQ3 | Robustness to the token budget | `hamming_loss` by `context_len` |
| RQ4 | Inference efficiency | `inference_time` by concern count, token budget (`context_len`) and message |

Shared helpers: `plot_utils.py` (styling, `display_model_name`), `stats_utils.py` (paired Wilcoxon signed-rank test and Vargha-Delaney Â12 effect size), `summary_ci.py` (commit-level 95% CI for the manuscript tables).

`data_aggregation/aggregate_experiments.py --model <folder>` builds `avg_result/` from the run folders of one model. It concatenates the repeats. It does not average them. `data_aggregation/average_experiments.py` is an older script for per-run JSON summaries, and the current runs do not have those summaries.

## Inputs and outputs

- Inputs: `results/<model>/avg_result/msg{0,1}/<context>_zs.csv`. QwenFT also reads an aggregated CSV.
- Outputs: `results/analysis/RQ<N>/`. `supplementary/` holds hand copies of seven of these tables. The root `AGENTS.md` lists the check.
- The arXiv v1 14B results are at tag `arxiv-v1-results`. The root `AGENTS.md` explains how to rerun them.

## Rules

- Do not edit `results/analysis/` by hand. Rerun the RQ, so that every number traces to code.
- The analyses assume the uniform type distribution (1/7 per type) that `datasets/` guarantees. If the dataset changes, check that assumption first.
