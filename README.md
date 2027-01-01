# Detecting Multiple Semantic Concerns in Tangled Code Commits

Beomsu Koh, Neil Walkinshaw and Donghwan Shin · [Paper](https://arxiv.org/abs/2601.21298) · [Citation](#citation) · [MIT license](LICENSE)

The main part of this work was carried out at the **University of Sheffield**. We predict which of seven Conventional Commits types appear together in a commit. This revision compares GPT-4.1, Qwen3.6-27B and Qwen3.6-27B with a LoRA adapter.

## Reproduce the results on CPU

The predictions are included. From the repository root, use [uv](https://docs.astral.sh/uv/) and the pinned Python 3.12 environment. These commands rebuild all tables and figures without model weights, credentials or inference.

```bash
uv sync --frozen --extra dev
source .venv/bin/activate
python RQ/analysis/data_aggregation/aggregate_experiments.py
python RQ/analysis/run.py --all
```

The aggregation script concatenates scored rows from `results/<model>/seed_<n>/msg{0,1}/` into `avg_result/`, retaining the seed. Pass `--model gpt` to rebuild one model. The second script writes [RQ1–RQ4 outputs](results/analysis/). Seven [supplementary tables](supplementary/) mirror the generated CSVs.

## Analysis and visualization

Each stage can read the checked-in aggregates directly. Select one or more questions with `--rq` or a single module with `--only msg_impact_analysis`. Omit `--stage` to produce both tables and figures.

```bash
python RQ/analysis/run.py --list
python RQ/analysis/run.py --rq 2 --stage analysis
python RQ/analysis/run.py --all --stage visualization
```

| Question | Comparison |
| --- | --- |
| [RQ1](results/analysis/RQ1/) | Hamming loss by model and number of concerns |
| [RQ2](results/analysis/RQ2/) | With and without commit messages at 12,288 tokens |
| [RQ3](results/analysis/RQ3/) | Five token budgets with messages |
| [RQ4](results/analysis/RQ4/) | LoRA inference time by concern count, configured budget and message |

Lower Hamming loss is better. RQ1–RQ3 pair predictions by commit and run seed, holding the other conditions fixed. The paired Wilcoxon tests use matched rows. The 95% intervals use one mean per commit.

## Dataset preparation

The [dataset](https://huggingface.co/datasets/Berom0227/tangled-ccs-commits/tree/65b09af76f3e9badf4a28bf7a641b1d2930a26b5) contains 1,400 training and 350 test examples from disjoint repositories. To rebuild [the splits](datasets/data/) from the included source CSV, run the following in a subshell. Sampling uses seed 43.

```bash
(
  cd datasets
  python scripts/build_repo_pool.py
  python scripts/generate_repo_tangled.py
  python scripts/validate_repo_dataset.py
)
```

For the source [CCS dataset](https://huggingface.co/datasets/0x404/ccs_dataset), please cite Qunhong Zeng, Yuxia Zhang, Zhiqing Qiu and Hui Liu, *A First Look at Conventional Commits Classification*, ICSE 2025. The [token-budget analysis](datasets/scripts/analyze_token_budget_by_language.py) produces the [language and truncation tables](results/analysis/token_budget_by_language/).

## Fine-tuning

Use the [released adapter](https://huggingface.co/Berom0227/Semantic-Concern-SLM-Qwen3.6-27B-adapter/tree/8e1ff7ec0782fc4ce8f018a85cc20a8be129a4e9) to skip training. The [training configuration](RQ/SLM/unsloth/configs/qwen3_6_27b.yml) pins Qwen3.6-27B and the dataset. Unsloth trains a BF16 LoRA adapter with rank 32, alpha 48 and dropout 0.05.

```bash
python -m RQ.SLM.unsloth.train --dry-run
```

For GPU setup, memory qualification and training, follow the [Blackwell runbook](RQ/SLM/unsloth/RUNBOOK.md). A full training run uploads the adapter to Hugging Face.

## Inference

We used the same 350 test commits for each run, temperature 0.3 and the run seed plus the zero-based row index. GPT-4.1 requests came from the same RTX PRO 6000 Blackwell Max-Q workstation that ran Qwen. GPT timings include network and service latency. The API [seed](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) is best effort.

Use `--commit-message yes` or `no` and one or more values for `--token-budget`. Omit either option to include all its values. Repeat the pair to give each message setting different budgets. `--dry-run` lists the selected files without calling the API or loading a model.

```bash
python -m RQ.GPT.infer --commit-message yes --token-budget 4096 8192 --dry-run
python -m RQ.SLM.unsloth.infer --base --commit-message no --token-budget 12288 --dry-run
```

The following Bash loop **uses API credits and GPU time**. Set `OPENAI_API_KEY` and point `ADAPTER_DIR` at the downloaded adapter. Use the GPU environment in the runbook. The loop writes to a fresh directory and evaluates the unmerged adapter with Transformers and PEFT.

```bash
conditions=(
  --commit-message no  --token-budget 12288
  --commit-message yes --token-budget 12288 8192 4096 2048 1024
)
OUT=$(mktemp -d)
export UNSLOTH_COMPILE_DISABLE=1
for seed in 42 1000042 2000042; do
  python -m RQ.GPT.infer "${conditions[@]}" --seed "$seed" --results-dir "$OUT/gpt" \
    --dataset-repo Berom0227/tangled-ccs-commits \
    --dataset-revision 65b09af76f3e9badf4a28bf7a641b1d2930a26b5
  python -m RQ.SLM.unsloth.infer "${conditions[@]}" --seed "$seed" --base --output "$OUT"
  python -m RQ.SLM.unsloth.infer "${conditions[@]}" --seed "$seed" --adapter "$ADAPTER_DIR" --output "$OUT"
done
```

The six R2 conditions use `seed_<seed>/`. Other selections use a timestamp. Each run records its settings in `run_identity.json`. LoRA produced 12, 12 and 3 duplicate-label responses in seed order. We kept them in `failures.jsonl` and excluded them from scoring.

## Earlier versions

`main` tracks the latest reviewed revision. Use the [releases](https://github.com/GoBeromsu/Detecting-Multiple-Semantic-Concerns-in-Tangled-Code-Commits-using-Small-Language-Models/releases) and tags for earlier milestones.

| Milestone | Tags |
| --- | --- |
| Sheffield MSc dissertation | `dissertation` |
| arXiv v1 and initial EMSE submission | `arxiv-v1`, `emse-r0` |
| arXiv v2 | `arxiv-v2` |
| arXiv v3 and first EMSE revision | `arxiv-v3`, `emse-r1` |
| Second EMSE revision | `emse-r2` at submission |

To reproduce the 14B analysis, use a separate clone with the v1 code and environment. The later `arxiv-v1-results` tag supplies the three result directories only.

```bash
git clone --branch arxiv-v1 https://github.com/GoBeromsu/Detecting-Multiple-Semantic-Concerns-in-Tangled-Code-Commits-using-Small-Language-Models.git v1
cd v1
git archive arxiv-v1-results results/gpt results/Qwen results/Qwen3-14B-LoRA | tar -x
uv run --extra dev python RQ/analysis/run.py --all
```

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
