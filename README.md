# Detecting Multiple Semantic Concerns in Tangled Code Commits

Replication package for the preprint **[Detecting Multiple Semantic Concerns in Tangled Code Commits](https://arxiv.org/abs/2601.21298)** (arXiv:2601.21298, cs.SE).

| | |
|---|---|
| **Paper** | [arXiv:2601.21298](https://arxiv.org/abs/2601.21298) — preprint|
| **Authors** | Beomsu Koh, Neil Walkinshaw, Donghwan Shin |
| **Affiliation** | The main part of this work was carried out at the **University of Sheffield** |
| **Dataset** | [`Berom0227/tangled-ccs-commits`](https://huggingface.co/datasets/Berom0227/tangled-ccs-commits) |
| **Model** | [`Berom0227/Semantic-Concern-SLM-Qwen3.6-27B-adapter`](https://huggingface.co/Berom0227/Semantic-Concern-SLM-Qwen3.6-27B-adapter) (LoRA adapter) |
| **License** | MIT |

Until the paper completes peer review, please cite the arXiv version ([citation](#citation)). This repository tracks the **revised manuscript**, whose primary SLM is Qwen3.6-27B; the arXiv v1 preprint reports the earlier Qwen3-14B configuration, which is kept here unchanged for provenance.

## Overview

Commits should be atomic, but developers routinely bundle several concerns into a single tangled commit. This repository frames multi-concern detection as a **multi-label classification** problem over the Conventional Commits Specification (CCS) taxonomy, builds a controlled dataset of artificially tangled commits from real-world data, and evaluates Small Language Models (SLMs) against a GPT-4.1 baseline.

The package contains everything needed to reproduce the study end to end:

1. **Dataset construction** — a 3-stage, seeded, repo-disjoint tangling pipeline (`datasets/`)
2. **Inference** — GPT-4.1 zero-shot and Qwen zero-shot / LoRA fine-tuned runs (`RQ/GPT/`, `RQ/SLM/`)
3. **Analysis** — one dispatcher covering RQ1–RQ4 with statistics and figures (`RQ/analysis/`)
4. **Exploration** — a Streamlit dashboard over the raw prediction CSVs (`app.py`, `visual_eval/`)

### Two model paths in this repository

| Path | Model | Status | Results |
|------|-------|--------|---------|
| **Current manuscript** | Qwen3.6-27B + LoRA (BF16, Unsloth), trained on a single local workstation GPU | R2 results selected by `RQ/analysis/config.yaml`; see coverage exception below | `results/gpt/`, `results/Qwen3.6-27B/`, `results/Qwen3.6-27B-LoRA/` |
| **arXiv v1** | Qwen3-14B + LoRA, trained on Sheffield's Stanage HPC (A100/H100) | Frozen — scripts are hash-locked and must stay byte-identical | Tag [`arxiv-v1-results`](https://github.com/GoBeromsu/Detecting-Multiple-Semantic-Concerns-in-Tangled-Code-Commits-using-Small-Language-Models/tree/arxiv-v1-results/results): `results/gpt/`, `results/Qwen/`, `results/Qwen3-14B-LoRA/` |

`results/` holds only the current results. `results/analysis/` is regenerated from `RQ/analysis/config.yaml`; `supplementary/` mirrors the generated summaries. The `arxiv-v1-results` tag stores the 14B result files, but its analysis config selects the 27B arm. To reproduce the arXiv v1 analysis, use a separate clone at the `arxiv-v1` tag with its own environment, and copy the three 14B directories in from `arxiv-v1-results`:

```bash
git clone --branch arxiv-v1 https://github.com/GoBeromsu/Detecting-Multiple-Semantic-Concerns-in-Tangled-Code-Commits-using-Small-Language-Models.git v1
cd v1
git archive arxiv-v1-results results/gpt results/Qwen results/Qwen3-14B-LoRA | tar -x
uv run --extra dev python RQ/analysis/run.py --all
```

### Versions

| Tag | Milestone |
|-----|-----------|
| `dissertation` | MSc dissertation, University of Sheffield (2025-09-08) |
| `arxiv-v1`, `emse-r0` | arXiv:2601.21298v1 and the initial EMSE submission (Qwen3-14B) |
| `arxiv-v2` | arXiv:2601.21298v2 (Qwen3.6-27B) |
| `arxiv-v3`, `emse-r1` | arXiv:2601.21298v3 and the first EMSE revision |
| `arxiv-v1-results` | Last commit holding the Qwen3-14B result directories |
| `emse-r2` | Second EMSE revision (added at submission) |

## Corrected paper sweep (R2)

The active GPT and 27B directories use `--paper`: five budgets with messages and only 12,288 without. The four extra no-message budgets from the default ten-cell sweep are **not** part of this result set. [August results](https://github.com/GoBeromsu/Detecting-Multiple-Semantic-Concerns-in-Tangled-Code-Commits-using-Small-Language-Models/tree/254a976059b477fb1143897f03357fa4fea95ba1/results) remain in Git history. The 14B arm is unchanged. The [earlier audit snapshot](https://github.com/GoBeromsu/Detecting-Multiple-Semantic-Concerns-in-Tangled-Code-Commits-using-Small-Language-Models/tree/e17e3635b5cf258bfbf04546e420baa0744df3ac/replication/r2) includes a resumed GPT run and is **not** the source of the active GPT summaries.

Use a clean output root for each new experiment. Do not run inference into a checkout containing the published runs. Each command below shows one repeat; the recorded design uses three per model. Inference costs API credits or GPU time and is not needed to analyze the checked-in CSVs.

```bash
OUT=$(mktemp -d)
python -m RQ.GPT.infer --paper --dataset-repo Berom0227/tangled-ccs-commits \
  --dataset-revision 65b09af76f3e9badf4a28bf7a641b1d2930a26b5 --results-dir "$OUT/gpt"
export UNSLOTH_COMPILE_DISABLE=1
python -m RQ.SLM.unsloth.infer --paper --base --output "$OUT"
python -m RQ.SLM.unsloth.infer --paper --adapter "$ADAPTER_DIR" --output "$OUT"
```

The package runners generated the CSVs. The interrupted GPT sweep `20261216052443` is excluded in full, including its resumed suffix. The replacement is a fresh sweep, not a selective retry. The other two GPT runs are unchanged. GPT uses `gpt-4.1-2025-04-14`, seed 42 and temperature 0.3. Qwen uses the same per-row seed schedule across repeats (42 + row index). Repeats are not independent samples. GPU inference used RTX PRO 6000 Blackwell Server Edition and the unmerged [adapter](https://huggingface.co/Berom0227/Semantic-Concern-SLM-Qwen3.6-27B-adapter/tree/8e1ff7ec0782fc4ce8f018a85cc20a8be129a4e9). The budget counts rendered commit text with `cl100k_base`, not the model's full prompt.

**Coverage exception:** `--paper --verify-only` succeeds for the three base runs but fails for all three LoRA runs. Each LoRA repeat has 2,088 scored responses and 12 rejected duplicate-label outputs retained in `failures.jsonl`. They are missing predictions, not latency outliers. No repair, imputation or selective retry was used. This is an available-case analysis, not a complete-case certification under the full runbook. Synthetic observations reuse source commits, so pooled row-level tests should not be treated as independent evidence. The same 12 row-condition pairs (seven test rows) fail in every repeat, so missingness may be systematic. At 12,288 with messages the table covers 350 GPT and base rows each versus 348 LoRA rows per repeat. Timing is descriptive and sensitive to warm-up.

[Three-seed sensitivity results](replication/seed-sensitivity/) report a separate Qwen3.6-27B experiment on one Max-Q GPU, with a fresh run at seed 42 and runs at 1,000,042 and 2,000,042 for each model. The R2 summaries below use the original fixed-seed repeats.

Regenerate from the three retained run directories per active model, with no other timestamp directories or stale aggregates. Keep the `results/analysis/RQ1` through `RQ4` output directories clean before regenerating. The aggregation command concatenates repeats; it does not average them.

```bash
for model in gpt Qwen3.6-27B Qwen3.6-27B-LoRA; do
  python RQ/analysis/data_aggregation/aggregate_experiments.py --model "$model"
done
python RQ/analysis/run.py --all
```

## Quickstart

```bash
uv sync                             # base deps  (extras: --extra dev|hpc|local-gpu)
uv run pytest __test__/ -q          # CPU-only test suite (same as CI)
python RQ/analysis/run.py --list    # show every analysis script
python RQ/analysis/run.py --all     # regenerate results/analysis/
streamlit run app.py                # interactive result explorer
```

Python is pinned to 3.12 (`.python-version`); the package floor is `>=3.10`.
Environment variables: `OPENAI_API_KEY` (GPT inference), `HF_HUB_TOKEN` (HuggingFace), `WANDB_API_KEY` (27B training runs).

## Repository structure

```text
├── datasets/                       # 3-stage tangled-commit pipeline (see datasets/AGENTS.md)
│   ├── data/                       # CCS Dataset.csv, repo_grouped_pool.csv, repo_split.json,
│   │                               # tangled_ccs_dataset_{train,test}.csv, legacy/
│   └── scripts/
│       ├── build_repo_pool.py            # Stage 1: CCS Dataset.csv -> repo_grouped_pool.csv
│       ├── generate_repo_tangled.py      # Stage 2: pool -> train/test CSVs + repo_split.json
│       ├── validate_repo_dataset.py      # Stage 3: PASS/FAIL validation report
│       ├── upload_to_huggingface.py      # publish validated CSVs to HuggingFace
│       ├── structural_validity/          # diff-level colocation / structural-validity checks
│       └── analyze_*.py, plot_*.py       # diagnostics, not part of the build chain
│
├── RQ/
│   ├── GPT/infer.py                # GPT-4.1 zero-shot inference -> results/gpt/
│   ├── SLM/                        # two independent model paths (see RQ/SLM/AGENTS.md)
│   │   ├── train.py infer.py convert_to_gguf.py   # frozen arXiv v1 14B path
│   │   ├── configs/                # legacy model configs + hosts/ profile
│   │   └── unsloth/                # Qwen3.6-27B BF16 LoRA package + RUNBOOK.md
│   ├── analysis/                   # unified RQ1-4 dispatcher (see RQ/analysis/AGENTS.md)
│   │   ├── config.yaml             # input paths for every RQ script except RQ2/msg_impact_analysis.py
│   │   ├── run.py                  # entry point
│   │   ├── RQ1/ RQ2/ RQ3/ RQ4/     # per-RQ scripts
│   │   ├── data_aggregation/       # aggregate/average repeated experiment runs
│   │   └── plot_utils.py stats_utils.py summary_ci.py
│   └── main.py                     # header-preserving token-truncation helper
│
├── utils/                          # eval.py prompt.py model.py llms/{openai,hugging_face,lmstudio}
├── visual_eval/                    # Streamlit dashboard components
├── scripts/
│   ├── hpc/stanage-slurm/          # frozen Sheffield Stanage SLURM scripts (arXiv v1)
│   └── blackwell/                  # local GPU-host session helpers
├── results/                        # generated output only, timestamped, never hand-edited
├── supplementary/                  # extended result tables from the paper
├── __test__/                       # pytest suite (CPU-only), incl. unsloth/ subtree
└── app.py                          # Streamlit entrypoint
```

## Dataset

Built from the Conventional Commits Specification (CCS) dataset by tangling atomic commits **within the same repository** (no cross-repo tangling, which would leak coding style).

- **Train** — `tangled_ccs_dataset_train.csv`: 1400 rows, 280 per concern count, 21 repositories
- **Test** — `tangled_ccs_dataset_test.csv`: 350 rows, 70 per concern count, 15 repositories
- Concern counts 1–5, 7 concern types, per-type uniformity enforced to 0.00pp deviation
- Repo-disjoint 80/20 split, `SEED=43`, token budget 12288 (cl100k)

Reproduce with `build_repo_pool.py` → `generate_repo_tangled.py` → `validate_repo_dataset.py`. Never hand-edit `datasets/data/*.csv`.

### Token budgets in lines of code

How much of a commit fits in a token budget? `datasets/scripts/analyze_token_budget_by_language.py` measures this on the source corpus, `datasets/data/CCS Dataset.csv` (2,000 atomic commits, 132 repositories), and writes two tables:

- **Table A**: for each programming language with at least 30 commits, how many diff lines and how many changed lines (added + removed) fall inside the first 1,024 tokens of the diff. It is measured on the 689 commits whose diff is longer than 1,024 tokens, as a median with p25–p75. Across all commits the answer is 98 diff lines (84–112), or 43 changed lines (26–66); per language the medians range from 93 to 107 diff lines.
- **Table B**: the share of the 2,000 commits whose diff, or message plus diff, exceeds each RQ3 budget (1,024–12,288 tokens).

Every count comes from a published tool, not a hand-written rule:

| Quantity | Tool | Definition |
|---|---|---|
| Tokens | [`tiktoken`](https://github.com/openai/tiktoken) (locked at 0.9.0), `cl100k_base` | `len(encode(git_diff))`, the same encoding as `RQ/main.py` |
| Diff lines, changed LOC | [`unidiff`](https://github.com/matiasb/python-unidiff) 1.0.1 | Diff lines are counted as `wc -l` on the diff text. Changed LOC is `PatchSet.added + PatchSet.removed`. Inside the window, the diff-line count is the number of lines in the decoded first 1,024 tokens, with a partly included last line counted as a line; the LOC count is the number of changed lines whose unidiff `diff_line_no` is at most that diff-line count |
| Language | [GitHub Linguist](https://github.com/github-linguist/linguist) v9.8.2 `languages.yml` + `heuristics.yml`, vendored in `datasets/scripts/linguist/` | Linguist's filename → extension → heuristics order. Only languages of Linguist type `programming` count, and a commit's language is the one with the most changed LOC |

```bash
uv run python datasets/scripts/analyze_token_budget_by_language.py   # offline, ~20 s
```

The outputs are written to `results/analysis/token_budget_by_language/`: `lines_per_1024_tokens_by_language.csv` (Table A), `budget_exceedance.csv` (Table B), `lines_per_budget.csv` (Table C: diff lines and changed LOC inside each RQ3 budget) and `commits.csv` (per-commit values). See `datasets/scripts/linguist/README.md` for the pinned Linguist commit and for how files are handled when the diff alone does not identify their language.

**Source data.** `CCS Dataset.csv` is the CCS-labelled commit corpus released by Zeng et al. on Hugging Face as [`0x404/ccs_dataset`](https://huggingface.co/datasets/0x404/ccs_dataset). If you use it, cite the original paper:

> Qunhong Zeng, Yuxia Zhang, Zhiqing Qiu, Hui Liu. A First Look at Conventional Commits Classification. *2025 IEEE/ACM 47th International Conference on Software Engineering (ICSE)*, 2025.

## Research questions

| RQ | Question | Signal |
|----|----------|--------|
| **RQ1** | How does performance degrade as concern count grows? | `hamming_loss` × `concern_count` |
| **RQ2** | Do commit messages provide useful semantic cues? | `hamming_loss` × `with_message` |
| **RQ3** | How robust are models to per-diff prefix truncation on overflow? | `hamming_loss` × `context_len` (1024–12288) |
| **RQ4** | How does latency vary? | `inference_time` × count / configured budget / message |

RQ1–RQ3 include performance summaries, boxplots, pairwise significance tests (paired Wilcoxon signed-rank on aligned repeat rows), and 95% confidence intervals for the manuscript tables; RQ4 uses configured `context_len`, not measured prompt token counts. Run them through `RQ/analysis/run.py`; outputs land in `results/analysis/RQ<N>/`.

## Models

- **GPT-4.1** — OpenAI API baseline, zero-shot
- **Qwen3.6-27B** — base SLM, zero-shot
- **Qwen3.6-27B-LoRA** — fine-tuned SLM reported in the current manuscript (rank=32, alpha=48, dropout=0.05, BF16, unmerged PEFT adapter), released as [`Berom0227/Semantic-Concern-SLM-Qwen3.6-27B-adapter`](https://huggingface.co/Berom0227/Semantic-Concern-SLM-Qwen3.6-27B-adapter)
- **Qwen3-14B / Qwen3-14B-LoRA** — the arXiv v1 arm (rank=32, alpha=48), retained unchanged

### Qwen3.6-27B (current)

Full flags, memory-qualification ladder, and evidence requirements are in [`RQ/SLM/README.md`](RQ/SLM/README.md). Highlights:

- `Qwen/Qwen3.6-27B` pinned at revision `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`, text tower only, configured by `RQ/SLM/unsloth/configs/qwen3_6_27b.yml`
- BF16 end to end — 4-bit, 8-bit, `adamw_8bit`, `flash_attention_2`, left padding, packing, and `device_map: auto` are rejected by config validation
- Response-only supervision (loss masked to the assistant turn), recorded as `objective: response_only_json_eos`
- Training refuses to start until `python -m RQ.SLM.unsloth.memory` records `approved_16384` evidence whose config, host-profile, and measurement hashes still match on disk
- Dataset pinned to `Berom0227/tangled-ccs-commits` @ `65b09af76f3e9badf4a28bf7a641b1d2930a26b5`; at `max_seq_length=16384` no row overflows, so all 1400 train rows are retained

```bash
uv sync --frozen --python 3.12 --extra local-gpu
python -m RQ.SLM.unsloth.train --config RQ/SLM/unsloth/configs/qwen3_6_27b.yml
python -m RQ.SLM.unsloth.infer --paper --adapter "$ADAPTER_DIR" \
  --config RQ/SLM/unsloth/configs/qwen3_6_27b.yml --output "$(mktemp -d)"
```

### Qwen3-14B (arXiv v1)

```bash
python RQ/SLM/train.py --config RQ/SLM/configs/qwen.yml
python RQ/SLM/infer.py
python RQ/SLM/convert_to_gguf.py --model qwen
```

These three scripts and the Stanage SLURM job scripts under `scripts/hpc/stanage-slurm/` are hash-locked in `__test__/fixtures/slm/protected-files.sha256` so the earlier pipeline stays byte-identical.

## Supplementary results

R2 mean Hamming Loss with commit-level 95% confidence intervals (available responses per model, not an all-model intersection). Machine-readable copies live in `supplementary/`; their generated sources live under `results/analysis/RQ1/`, `RQ2/`, and `RQ3/`.

### By concern count (RQ1)

| Count | GPT-4.1 | Qwen3.6 | Qwen3.6-FT |
|-------|---------|---------|------------|
| 1 | 0.11 [0.08, 0.14] | 0.09 [0.06, 0.13] | 0.04 [0.02, 0.06] |
| 2 | 0.15 [0.11, 0.18] | 0.17 [0.12, 0.22] | 0.11 [0.07, 0.15] |
| 3 | 0.21 [0.17, 0.25] | 0.24 [0.19, 0.29] | 0.14 [0.10, 0.18] |
| 4 | 0.22 [0.18, 0.26] | 0.24 [0.20, 0.28] | 0.14 [0.10, 0.18] |
| 5 | 0.16 [0.12, 0.19] | 0.16 [0.13, 0.19] | 0.06 [0.04, 0.09] |
| **All** | **0.17 [0.15, 0.19]** | **0.18 [0.16, 0.20]** | **0.10 [0.08, 0.12]** |

### By commit-message inclusion (RQ2)

| Condition | GPT-4.1 | Qwen3.6 | Qwen3.6-FT |
|-----------|---------|---------|------------|
| Without Msg | 0.18 [0.17, 0.20] | 0.21 [0.19, 0.23] | 0.15 [0.13, 0.17] |
| With Msg | 0.17 [0.15, 0.19] | 0.18 [0.16, 0.20] | 0.10 [0.08, 0.12] |

For Qwen3.6-FT, mean Hamming Loss is 0.1510 without messages (349 commits) and 0.0998 with messages (348 commits). These are marginal means; the package pairs 1,041 repeat rows from 347 commits, not 1,041 independent commits.

### By token budget (RQ3)

| Token budget | GPT-4.1 | Qwen3.6 | Qwen3.6-FT |
|--------------|---------|---------|------------|
| 1024 | 0.16 [0.14, 0.17] | 0.17 [0.15, 0.19] | 0.11 [0.10, 0.13] |
| 2048 | 0.16 [0.14, 0.17] | 0.17 [0.15, 0.19] | 0.11 [0.09, 0.13] |
| 4096 | 0.15 [0.14, 0.17] | 0.18 [0.16, 0.20] | 0.10 [0.09, 0.12] |
| 8192 | 0.17 [0.15, 0.18] | 0.18 [0.16, 0.20] | 0.10 [0.08, 0.12] |
| 12288 | 0.17 [0.15, 0.19] | 0.18 [0.16, 0.20] | 0.10 [0.08, 0.12] |

## Citation

```bibtex
@misc{koh2026detecting,
  title         = {Detecting Multiple Semantic Concerns in Tangled Code Commits},
  author        = {Koh, Beomsu and Walkinshaw, Neil and Shin, Donghwan},
  year          = {2026},
  eprint        = {2601.21298},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  url           = {https://arxiv.org/abs/2601.21298}
}
```

## License

MIT — see [LICENSE](LICENSE).
