# Qwen3.6-27B inference across three seeds

We evaluated the base model and its unmerged LoRA adapter once each with seeds 42, 1,000,042 and 2,000,042. All six runs used the same RTX PRO 6000 Blackwell Max-Q GPU, including the new run at 42. The [R2 results](../../results/) retain the earlier three repeats at seed 42 on a Server Edition GPU. We kept them separate to avoid conflating seed differences with changes between runs on the two hosts.

Each run used the same 350 test inputs, five token budgets with commit messages and the 12,288-token budget without messages. The runner adds the zero-based input index to the selected seed. The sampling temperature was 0.3 and the output limit was 128 tokens.

## Hamming loss with messages at 12,288 tokens

Lower values indicate fewer incorrect decisions across the seven labels. Each cell uses the scored inputs for that run. The last column gives the mean and sample standard deviation of three run means, with equal weight per seed.

| Model | 42 | 1,000,042 | 2,000,042 | Mean ± SD |
|---|---:|---:|---:|---:|
| Base | 0.18531 | 0.18204 | 0.18327 | 0.18354 ± 0.00165 |
| LoRA | 0.10222 | 0.10386 | 0.10653 | 0.10420 ± 0.00218 |

Base scored 350 inputs at each seed. LoRA scored 348, 348 and 350. On the 347 inputs scored in all six runs, the means were 0.18320 for Base and 0.10375 for LoRA. Both sample standard deviations were 0.00165. The predicted label set changed at least once across the three seeds for 117 of these inputs with Base and 27 with LoRA.

For each of the six conditions, we matched the inputs scored in all six runs. LoRA had lower Hamming loss in each of the 18 comparisons of a condition and a seed. This is a descriptive check on a fixed test set and a fixed adapter.

## Coverage and files

- [Run metrics](seed_metrics.csv) and [variation by seed](seed_variation.csv) use each run’s available predictions. `hl` is Hamming loss, `exact` is the fraction of exactly matching label sets and `span` is the maximum minus the minimum.
- [Matched comparisons](matched_hl.csv) use the intersection of all six runs within each condition. A positive gap means that Base had higher loss. The two `*_changed` columns count inputs with a change in the predicted set across seeds.
- [Pairwise comparisons](paired_changes.csv) match the two indicated seeds within one model. [Seed 42 across environments](same_seed_environment.csv) compares the old and new runs. The earlier three repeats had identical predicted sets and rejection positions within each model, so each model has one reference at 42.
- `with_message=1` includes the commit message. `with_message=0` omits it.
- [Raw outputs](raw/) include six prediction CSVs, `run_identity.json` and `failures.jsonl` per run. Use the ordered SHA tuples in the identity file to align predictions across runs. A rejection creates a gap in the CSV.

Across all 12,600 input–condition pairs, Base scored 6,300 and LoRA scored 6,273. LoRA rejected 12, 12 and 3 outputs for duplicate labels, respectively. We retained these rejections without retry or imputation. The runner’s `--paper --verify-only` check passed for Base and failed for LoRA because it requires a contiguous sequence of successful rows. Matching successes and rejections by input SHA accounted for all 350 inputs exactly once in each of the 36 run conditions.

The runs used the [R2 inference workflow](../../README.md#corrected-paper-sweep-r2) with `--seed` and a separate output root for each model and seed. Some runs resumed after interruptions. We kept previously scored rows and previously rejected outputs. We excluded a preliminary incomplete attempt and the preflight runs. Cooling pauses occurred between requests, outside the timed generation call. This comparison covers prediction quality only.
