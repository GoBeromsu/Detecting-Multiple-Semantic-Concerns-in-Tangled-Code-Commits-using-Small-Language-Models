# Inference selectors (GPT and Qwen3.6-27B)

One message state uses `--message on|off --context-windows N [N ...]`. Both options are required together. Use only distinct budgets among 12288, 8192, 4096, 2048 and 1024. `all`, implicit booleans, unknown flags, duplicate branches and repeated budgets are rejected. **Migration:** a GPT invocation with `--context-windows` alone now fails instead of silently issuing both message states. Omitting *all* selection options still requests the ten legacy cells.

```bash
# Preview a single cell (350 rows); substitute --adapter PATH for --base to select LoRA.
python -m RQ.SLM.unsloth.infer --base --message off --context-windows 12288 --dry-run
python -m RQ.GPT.infer --message on --context-windows 4096 2048 --dry-run
# Mixed states in a single model load: 6 cells, 2,100 expected rows per run.
python -m RQ.SLM.unsloth.infer --base --plan RQ/plans/paper.json --dry-run
python -m RQ.GPT.infer --plan RQ/plans/paper.json --dry-run
```

The JSON object can specify one or both of `on` and `off`, each once, each a nonempty list of distinct integer budgets. Only listed cells run. Equivalent selections normalize to the same set regardless of key or argument order. Each runner preserves its legacy traversal order. A plan cannot be combined with inline selectors. Preview does not test model access, hardware, dataset availability, API quotas or billing. It reports nominal rows, not a ceiling on HTTP retries.

Before running, check the dataset revision, resources and cost. Do not start a real run by accident: removing `--dry-run` enables inference. For explicit selections, use a fresh, non-existing job root outside the repository's `results/` tree per model and repetition, e.g. SLM `--output stage/base-r1`, GPT `--results-dir stage/gpt-r1`. Pin the matching GPT `--dataset-revision`; explicit GPT selections require the repository test data and reject `--limit`. Neither scheduler nor cost cap is included.

```bash
# Verify an existing timestamped run without generating predictions.
python -m RQ.SLM.unsloth.infer --verify-only --output "$SLM_RUN" --plan RQ/plans/paper.json
python -m RQ.GPT.infer --verify-only "$GPT_RUN" --plan RQ/plans/paper.json
```

SLM resume: repeat the original model and selection with `--resume --run-directory "$SLM_RUN"`; omit `--output`. A different plan is rejected before loading the backend. Never run competing writers. GPT explicit runs stop on API errors; no automatic resume. A failed run may already have cost money. Only explicit GPT selections get a `COMPLETE` integrity receipt; recheck it before import, rather than trusting its existence. Invalid/duplicate predictions are not silently replaced. Legacy GPT mode retains historical error handling and is not covered by this receipt.

The existing aggregator does not check provenance. Import only verified complete repetitions of the same plan, renderer, ordered split and model settings into a separate, clean analysis tree. Do not merge partial staging runs or copies with archived results.
