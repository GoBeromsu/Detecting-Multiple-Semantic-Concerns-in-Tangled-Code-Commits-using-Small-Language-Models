# RQ/analysis: RQ1-4 dispatcher

`run.py` runs the 17 analysis scripts that `config.yaml` lists. This folder is not a library. Run everything through `run.py`.

```bash
python RQ/analysis/run.py --all
python RQ/analysis/run.py --rq 1 2 --stage analysis
python RQ/analysis/run.py --only msg_impact_analysis --stage visualization
python RQ/analysis/run.py --list
```

Each key under `rq<N>.scripts` in `config.yaml` names a module in `RQ.analysis.RQ<N>`. Its value selects analysis, visualization or both. The dispatcher launches one subprocess per module. Mixed modules accept `--stage` to restrict which outputs they write. Check new entries with `--list`.

`common` sets the token budgets, default budget and CSV pattern. `models` supplies the result directories and comparison labels for all four RQs. `csv_path` resolves each condition. RQ4 also uses the combined message-on LoRA CSV. The output root is `ANALYSIS_OUTPUT_BASE` in `__init__.py`.

## The four RQs

| RQ | Question | Primary columns |
|----|----------|-----------------|
| RQ1 | Effect of concern count | `hamming_loss` by `concern_count` |
| RQ2 | Effect of the commit message | `hamming_loss` by `with_message` (0 or 1) |
| RQ3 | Robustness to the token budget | `hamming_loss` by `context_len` |
| RQ4 | Inference efficiency | `inference_time` by concern count, token budget (`context_len`) and message |

Shared helpers: `plot_utils.py` (styling, `display_model_name`), `stats_utils.py` (paired Wilcoxon signed-rank test and Vargha-Delaney Â12 effect size), `summary_ci.py` (commit-level 95% CI for the manuscript tables).

`data_aggregation/aggregate_experiments.py --model <folder>` builds `avg_result/` from the run folders of one model. It concatenates repeats in seed order. The paired comparisons use the commit and seed within each condition. The confidence intervals use one mean per commit.

## Inputs and outputs

- Inputs: `results/<model>/avg_result/msg{0,1}/<context>_zs.csv`. QwenFT also reads an aggregated CSV.
- Outputs: `results/analysis/RQ<N>/`. `supplementary/` holds hand copies of seven of these tables. The root `AGENTS.md` lists the check.
- The arXiv v1 14B results are at tag `arxiv-v1-results`. The root `AGENTS.md` explains how to rerun them.

## Rules

- Do not edit `results/analysis/` by hand. Rerun the RQ, so that every number traces to code.
- The analyses assume the uniform type distribution (1/7 per type) that `datasets/` guarantees. If the dataset changes, check that assumption first.
