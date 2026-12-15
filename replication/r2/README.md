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

## Analysis protocol

Only run `python replication/r2/reproduce.py /path/to/new-output` after all nine runs are present under `replication/r2/raw/<model>/<timestamp>/`. Use Python 3.12 with the project dependencies and matplotlib/seaborn. An empty, partial, duplicated, mismatched or unrecognized result must not silently become a completed run. The verification layer expects 54 CSVs, 350 attempts each, reconciles the exact ordered SHAs and truth labels, recalculates all metrics, and accounts for rejected duplicate-label outputs separately. Other failures require investigation. No failed model prediction is silently retried or replaced.

The legacy dispatcher is run unchanged in a temporary directory containing **only** these runs. `avg_result` concatenates repeats. Interpret the legacy row-wise tests as a reproduction, not as tests on 1,050 independent commits. The separate exploratory sensitivity analysis does not overwrite the legacy results:

- `coverage.csv`: successful rows, missing predictions, per-commit variability, available- and complete-repeat means, treating failed predictions as empty, and bounds assigning 0 or 1 Hamming loss per missing attempt. Condition `0` means messages off at 12,288; all nonzero budgets mean messages on.
- `paired.csv`: per-commit average Hamming loss (HL), left minus right, over pairwise matched commits. Repeated predictions share the same seed schedule. Ties use integer error counts scaled by six before a two-sided approximate Wilcoxon signed-rank test. Holm correction is applied within each named family. Percentile intervals resample test repositories with replacement 20,000 times, seed 20261216; there are only 15 repositories. These are sensitivity checks, not evidence of equivalence. `RQ3-exclude-eight` removes the eight identified inputs' commit IDs from both sides at every budget. `RQ3-common` requires at least one valid observation in every cell. `RQ3-truncated` uses commits actually shortened at the lower budget.
- `latency.csv`: LoRA measurements with no exclusion, after pooled 1.5×IQR filtering per factor, and without the first timed request per run. Cold starts are retained in the raw files. The budget is not the realized model token count. These runs are not pooled with the prior workstation measurements.

The original 2026-08 outputs are left intact. Before applying these checks to R2, the isolated dispatcher was tested on the corresponding six historical conditions. All 15 legacy CSVs reproduced byte-for-byte. This is a software regression check, not a claim about the new model results.
