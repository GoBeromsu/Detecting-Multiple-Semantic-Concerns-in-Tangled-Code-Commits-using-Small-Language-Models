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
| **Current manuscript** | Qwen3.6-27B + LoRA (BF16, Unsloth), trained on a single local workstation GPU | [R2 inference](#corrected-paper-sweep-r2) | `results/gpt/`, `results/Qwen3.6-27B/`, `results/Qwen3.6-27B-LoRA/` |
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

We evaluate all three models on the same 350 test commits under six conditions with base seeds 42, 1,000,042 and 2,000,042. Each request uses the base seed plus the zero-based row index at temperature 0.3. We include the message at all five budgets and omit it in one additional condition at 12,288 tokens. Budgets count rendered commit text in `cl100k_base` tokens.

Predictions live in `results/<model>/seed_<n>/msg{0,1}/`. Each run records its settings in `run_identity.json`. The `avg_result/` files concatenate scored rows with their base seed. The [LoRA adapter](https://huggingface.co/Berom0227/Semantic-Concern-SLM-Qwen3.6-27B-adapter/tree/8e1ff7ec0782fc4ce8f018a85cc20a8be129a4e9) produced 12, 12 and 3 duplicate-label responses respectively. These remain in `failures.jsonl` and are excluded from scoring. Paired comparisons match commits, conditions and seeds. Repeated measurements share commits.

We ran Qwen on one RTX PRO 6000 Blackwell Max-Q and sent requests to `gpt-4.1-2025-04-14` from the same workstation. GPT timings include network and API latency. The API treats the [seed](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) as a best-effort setting.

### Rebuild from the checked-in predictions

```bash
python RQ/analysis/data_aggregation/aggregate_experiments.py
python RQ/analysis/run.py --all
```

### Rerun inference

Set `OPENAI_API_KEY` and `ADAPTER_DIR` before running. This consumes API credits and GPU time.

```bash
OUT=$(mktemp -d)
export UNSLOTH_COMPILE_DISABLE=1
for seed in 42 1000042 2000042; do
  python -m RQ.GPT.infer --paper --seed "$seed" --results-dir "$OUT/gpt" \
    --dataset-repo Berom0227/tangled-ccs-commits \
    --dataset-revision 65b09af76f3e9badf4a28bf7a641b1d2930a26b5
  python -m RQ.SLM.unsloth.infer --paper --seed "$seed" --base --output "$OUT"
  python -m RQ.SLM.unsloth.infer --paper --seed "$seed" --adapter "$ADAPTER_DIR" --output "$OUT"
done
```

## Quickstart

```bash
uv sync --extra dev                 # Python 3.12
uv run pytest __test__/ -q          # CPU-only test suite (same as CI)
python RQ/analysis/run.py --list    # show every analysis script
streamlit run app.py                # interactive result explorer
```

Python is pinned to 3.12 (`.python-version`); the package floor is `>=3.10`.
Environment variables: `OPENAI_API_KEY` (GPT inference), `HF_HUB_TOKEN` (HuggingFace), `WANDB_API_KEY` (27B training runs).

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

RQ1–RQ3 use paired Wilcoxon signed-rank tests on aligned rows. The [supplementary tables](supplementary/) report Hamming loss and 95% intervals over commit means. [RQ4](results/analysis/RQ4/) groups timings by the configured token budget.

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
```

### Qwen3-14B (arXiv v1)

```bash
python RQ/SLM/train.py --config RQ/SLM/configs/qwen.yml
python RQ/SLM/infer.py
python RQ/SLM/convert_to_gguf.py --model qwen
```

These three scripts and the Stanage SLURM job scripts under `scripts/hpc/stanage-slurm/` are hash-locked in `__test__/fixtures/slm/protected-files.sha256` so the earlier pipeline stays byte-identical.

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
