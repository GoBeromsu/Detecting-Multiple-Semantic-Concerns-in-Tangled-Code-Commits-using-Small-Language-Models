# R2 final results, 16 December 2026 (KST)

From the repository root, use the [protocol and environment](README.md) with Python 3.12. Choose previously unused directories. These commands do not run inference.

```sh
(cd replication/r2 && shasum -a 256 -c SHA256SUMS)
python replication/r2/reproduce.py /tmp/r2-new
diff -qr replication/r2/analysis /tmp/r2-new
python replication/r2/compare_august.py /tmp/aug-new
diff -qr replication/r2/august /tmp/aug-new
```

## Accounting

350 test commits, 15 repositories, 6 conditions, 3 repeats, 3 models. Of 18,900 attempts, 18,864 scored. All 36 rejected outputs were LoRA duplicate labels (12 per repeat; nonzero runner exits). See the original `failures.jsonl` files and [cell counts](analysis/cell_counts.csv). No replacement, deduplication or transport failure was scored. The earlier interrupted GPU batch without the compile flag was quarantined and excluded. Only the six completed jobs with `UNSLOTH_COMPILE_DISABLE=1` enter the results. GPU directories use UTC, GPT uses KST. GPT-4.1 round 1 resumed after 340 saved rows; the byte prefix was verified. See [pre-resume identity](provenance/gpt-before-resume.json), [hardware](provenance/hardware.csv) and [selected completion events](provenance/events.txt). The GPT directory name is historical; the configured seed was 42. Local launchers retried after completion; those control-plane errors are not additional data. Full infrastructure logs and interrupted attempts are private, not part of the released sample.

## Inference and bias

Hamming loss (HL) is the fraction of seven labels in error; lower is better. [Legacy](analysis/legacy) reproduces all 17 scripts but pools repeated rows. Do not treat 1,050 observations as independent commits. [Paired estimates](analysis/sensitivity/paired.csv) average valid repeats per commit, then use two-sided signed ranks with zero differences dropped and Holm correction within each named family. Intervals are unadjusted percentile intervals from 20,000 whole-repository bootstrap resamples, weighted by commit count. Small cluster counts (9 to 15 in RQ1) limit precision. The tests and intervals need not agree. This is exploratory, not a causal estimate or an equivalence test.

* RQ1: At 12,288 with messages, LoRA beats both alternatives after adjustment for 1, 3, 4 and 5 concerns, not 2. GPT vs base is not significant in any concern stratum. Equal counts per concern level need not reflect deployed prevalence.
* RQ2: Off minus on at 12,288 is +0.01510 GPT (350), +0.02816 base (350), +0.05064 LoRA (347); all three adjusted p < .05. Messages may expose label cues; this does not separate lexical shortcuts from semantic understanding.
* RQ3: At 12,288 with messages, GPT minus LoRA is +0.07033 [0.03732, 0.11433], base minus LoRA +0.08087 [0.04464, 0.12442] (348 each). GPT minus base is -0.01061 [-0.04218, 0.01511] (350, adjusted p=.534). Across five message-on budgets only the ten contrasts involving LoRA survive within the model family. Of twelve smaller-vs-full contrasts only GPT 4,096 survives (−0.01565, adjusted p=.00030). It persists excluding the eight newly clipped header cases (−0.01337, n=342), on shared commits (−0.01624, n=343), and among truncated cases (−0.04336, n=123). No monotonic benefit follows.
* RQ4: [LoRA timing](analysis/sensitivity/latency.csv) shows correlation with concern count r=.662; nominal budget r=.358 (.283 after pooled IQR filtering). Message off/on means are 2.025/1.987 seconds unfiltered, 1.903/1.987 after IQR and 1.906/1.987 excluding first requests. The sign reverses. Order, warm-up, output length and hardware confound latency. Do not pool August Max-Q workstation and December server GPU times.

[Coverage](analysis/sensitivity/coverage.csv) reports missingness by condition. At 12,288 with messages LoRA scores .09975 on 348 valid commits; imputing empty predictions gives .10204 and extreme bounds are .09918 to .10490. Missingness is model-specific. Bounds do not remove selection bias in paired tests. Repeating a seed is not independent sampling.

## August 6 versus R2

The comparator validates just the six common cells from each historical run (30 invalid attempts), not the four extra message-off budgets. It joins ordered SHA tuples against the same test labels, never CSV positions. [Paired](august/paired.csv) reports R2 minus August on complete triples in both periods, overall and by [input change](boundaries.csv); Holm covers all 54 contrasts. None survives .05. [Repeat counts](august/repeats.csv) pair chronological repeats descriptively, comparing unordered predicted label sets. [Common model support](august/matched_models.csv) additionally intersects all models within each condition. LoRA, GPT, base rank from lowest to highest HL in all six conditions in both periods. At 12,288 with messages (348 shared commits), August to R2 is .10140 to .09975, .16229 to .17009 and .18678 to .18062 respectively.

1,009 of 2,100 rendered inputs changed. Across valid repeat pairs, label sets switched on changed vs unchanged inputs for GPT 807/3027 vs 546/3273, base 528/3027 vs 183/3273, LoRA 285/3000 vs 102/3258. These are repeated observations, not independent trials. Input change is nonrandom and predictions move even when the rendered commit is unchanged. Do not attribute all movement to the renderer.
