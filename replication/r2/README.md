# R2 replication: corrected commit budgets

This directory is separate from all earlier results. The inference source tree is `612ac6083a60e3cbd411eed148b856d3afb83115` (commit `4be2a5f`). No earlier output belongs in the new analysis. The reference renderer for comparisons is `254a976:RQ/main.py`.

## Inputs and boundaries

The data source is the existing [350-row test split](../../datasets/data/tangled_ccs_dataset_test.csv), SHA-256 `5d47e22b801eb6f92d526fbf3c12cf4fc217b1518f5ccd90867c12a86f6c5494`, matching `Berom0227/tangled-ccs-commits` at `65b09af76f3e9badf4a28bf7a641b1d2930a26b5`. `inputs.csv` is the model-independent input index for all six conditions. Rows refer to the zero-based CSV **record**, not a physical line. The last column hashes the UTF-8 commit string, not the system prompt, chat template or completion. No redistribution of source text is needed.

From the repository root with Python 3.12 and the locked dependencies, run:

```sh
python replication/r2/inputs.py
python replication/r2/boundaries.py
```

A budget measures the entire rendered commit with `cl100k_base`, including labels and separators. If it fits, retain it in full. Otherwise cap each constituent diff equally, keep its prefix, avoid split UTF-8 characters, and check the joined length. Do not redistribute unused shares. This is **not** a guarantee that every file header or entire first hunk survives. The ceiling is not the number of tokens consumed by Qwen.

`boundaries.csv` compares individual inputs to the previous renderer. A header is counted only when the complete `diff --git` line survives; the first `@@` marker is not the entire hunk. Across the four lower message-on budgets, 835/1,400 input strings changed, 350 file-header lines were restored and 8 previously complete lines were clipped. At 12,288, both message conditions now preserve the complete diff for all 350 rows. The six conditions comprise 2,100 input strings per run, not 2,100 independent commits.

## Execution contract

Use `--paper` on both runners. Use the pinned dataset and revision above explicitly on GPT, not the default repository. For Qwen use the locked `local-gpu` extra and `UNSLOTH_COMPILE_DISABLE=1` before importing Unsloth, BF16, one NVIDIA RTX PRO 6000 Blackwell Server Edition per process. Use the original unmerged adapter `Berom0227/Semantic-Concern-SLM-Qwen3.6-27B-adapter` at `8e1ff7ec0782fc4ce8f018a85cc20a8be129a4e9`, selecting the files listed in `run_manifest.json` plus the manifest itself. Check the manifest and config before loading. Three repeats per model use seed 42, not three independent test samples. Use a fresh output directory per run. A prediction failure must be distinguished from a transport failure. Do not add failed or partial attempts to the aggregate.
