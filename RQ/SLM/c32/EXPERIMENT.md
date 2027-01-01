# C3.2 · Can a correct detector help recover atomic changes?

This exploratory study uses the saved detection results from the revision after PR #43. The existing RQ1–4 data, analysis, and classifier stay frozen. All C3.2 run files live under the ignored `outputs/c32/<run_id>/` tree. Run the commands below from the replication repository.

## Replication scope

This review snapshot replaces the local drive owner's directory with `/media/LOCAL_OWNER/Elements` in five modules. The private worker archive retains the executed paths and digests. The published tree is intended for CPU review. It cannot verify a historical GPU run without its original environment and sealed sources.

For historical input preparation in a separate clone, start from the reviewed branch, record its tip with `review=$(git rev-parse HEAD)`, then run `git switch -c r2/c32-hunk-recovery-0101 aeca6febbf300750529b9edbaef405192e715398` and `git restore --source="$review" --worktree -- RQ/SLM/c32 __test__/c32`. This reconstructs the base revision and overlay expected by the manifest. The anonymized path must be configured for the authorized host before freezing a new identity. The CPU tests can run directly at the PR tip.

## Observed results

The same 148 cases appear in each row. Q1 measures exact grouping. Q2 adds the correct type for every group. Q3 checks the reconstructed patch signatures. All three retain invalid outputs as failures.

| Model | Hint | Valid | Invalid | Q1 | Q2 | Q3 |
|---|---|---:|---:|---:|---:|---:|
| Base | A · none | 127 | 21 | 62 | 45 | 62 |
| Base | B · true count | 133 | 15 | 74 | 52 | 74 |
| Base | C · saved types | 131 | 17 | 75 | 71 | 75 |
| Detection LoRA | A · none | 121 | 27 | 70 | 67 | 70 |
| Detection LoRA | B · true count | 113 | 35 | 78 | 72 | 78 |
| Detection LoRA | C · saved types | 117 | 31 | 77 | 76 | 77 |

The 888 terminal responses include 20 preserved before the compiler recovery described below. File grouping alone recovered 16 cases. With the saved type set, the detection adapter recovered 16 of 16 one-file-per-group cases, 58 of 115 cases involving multiple files without shared files, and 3 of 17 cases in which original commits shared a file. These observations concern synthetic examples with consistently correct detection. They do not estimate the end-to-end success rate on unselected changes.

## Cohort and predictions

Match ordered source SHAs in the 350 test rows to the three `msg1/12288_zs.csv` runs and their failures. Of 280 multi-concern rows, the detection adapter predicted the exact type set in all three runs on 162 rows. Fourteen of these contain at least one file with no text hunk. The remaining 148 rows contain 3,241 hunks. The same 148 cases appear once in every cell.

A hunk is one unified diff block beginning with `@@ -old +new @@`. Paths are shared by hunks of the same file. Each block keeps its positions, context, additions, deletions and whitespace. A fixed shuffle assigns opaque IDs. A partition puts each ID in exactly one group. One file can have several groups and one group can span files.

Before transfer, mask identifying or sensitive text consistently across the three arms. In this cohort 21 cases have a masked message and 21 have masked hunk text. These are 42 distinct cases. Paths, hunk positions and IDs stay fixed. Q3 looks up the returned IDs in the unmasked local data. It tests the grouping against the original changes without asking the model to reproduce source text.

| Arm | Input alongside the whole synthetic commit message, paths and hunks | Output for either model |
|---|---|---|
| A | No hint | JSON groups of hunk IDs with one CCS type per group |
| B | Number of original commits | Same schema |
| C | Sorted saved type set from the detection adapter | Same schema |

The JSON mask constrains syntax and the type vocabulary. It leaves group count, ID coverage and agreement with the hint to the model. Each chat starts fresh. The same case uses seed 42 plus its original zero-based row index across arms and models.

The [Qwen3.6-27B model card](https://huggingface.co/Qwen/Qwen3.6-27B) describes the non-thinking template and sampling settings. The earlier detector used a 128-token response cap and temperature 0.3. Here Qwen3.6-27B runs in BF16 with SDPA, without thinking, first as the base model and then with the detection adapter attached without merging. After JSON masking, apply one 1.5 logit penalty per distinct generated token, temperature 0.7, top-k 20, top-p 0.8 and sampling. Prompt-only tokens get no penalty. Min-p is disabled and the repetition multiplier is 1. Each record stores the effective processor order.

The output reservation is 125% of the token count of a compact one-ID-per-group example, rounded up, plus 32 tokens. The longest input is 14,630. A single 133-ID case exceeds 16,384 total tokens in A, B and C. Its largest total is 16,549. The model configuration allows 262,144 tokens. Deployment still requires both measured stress pairs (14,630, 1,207) and (14,517, 2,032) on each model. No example is shortened.

## Reproduce the CPU inputs

Use a fresh run directory. The pinned tokenizer snapshot must contain only `chat_template.jinja`, `config.json`, `generation_config.json`, `tokenizer.json` and `tokenizer_config.json`. Set `C32_ASSETS` to a local directory with the verified snapshot in `tokenizer/` and checksum inventories in `facts/`. Keep these inputs separate from the new output directory. The base revision and the hashes of the existing adapter are recorded in `common.py` and the archived run identities. The two SHA-256 inventories use relative file names and two spaces between each checksum and path.

```bash
set -eu
umask 077
test -d "$C32_ASSETS/tokenizer"
test -f "$C32_ASSETS/facts/base.sha"
test -f "$C32_ASSETS/facts/adapter.sha"
mkdir -p outputs/c32
run=$(mktemp -d outputs/c32/repro-XXXXXXXX)
printf 'Local run %s\n' "$run"
uv run --frozen --extra dev python -m RQ.SLM.c32.prepare "$run"
uv run --frozen --extra dev python -c 'from pathlib import Path; import sys; from RQ.SLM.c32.score import baseline; print(baseline(Path(sys.argv[1])))' "$run/local"
HF_HUB_OFFLINE=1 uv run --no-project --python 3.12 --with transformers==5.5.0 --with tokenizers==0.22.2 --with jinja2 --with unidiff==1.0.1 python -m RQ.SLM.c32.budget "$run" "$C32_ASSETS/tokenizer"
uv run --frozen --extra dev python -m RQ.SLM.c32.audit "$run"
uv run --frozen --extra dev python -m RQ.SLM.c32.manifest "$run" "$C32_ASSETS/facts"
```

`manifest` expects `base.sha` and `adapter.sha` in the facts directory. It freezes the dedicated branch, base commit, file digests, model and adapter inventories, software versions, identity, prompt bundle, and an independent source snapshot. The source tree must match the recorded revision. Never reuse an identity after changing a dependency.

Only the allowlisted Python modules and configuration files, the sealed identity and the four files in `inference/` are required for the mandatory stages. The Linux interruption fixture is a separate test asset. Keep `local/`, answers, mappings, raw data, audit flags and training rows on the local machine. The server receives no service credential.

## Supervised run on the approved workstation

**Observed limitation on the shared host.** The following procedure records how the mandatory run was executed. Its one-second GPU snapshots missed one short-lived external context that a simultaneous 500 ms reader and the display observed. About 57 seconds elapsed between the first observation and a manual stop decision. The supervisor returned the allocation 0.454 seconds after that decision. The two-second detection target was missed. After another observed idle interval, the last 53 requests ran with an additional foreground PID reader at 250 ms. That temporary reader is outside the sealed worker. It did not establish complete coverage for future runs.

Before another shared-device run, address this gap and verify short-lived contention with owned test work, including a signal between two ordinary samples. Check observation latency separately from the time to release memory. A completed score report establishes data completeness only. It cannot certify this safety condition or authorize training.

Use a distinct release directory named for the code digest. Use the Linux Python environment listed in `manifest.ENVIRONMENT`. Run the controller as a module from that directory with the run root under `$HOME/emse-c32/outputs/c32/`. The CPU conformance checks use a tiny random model and an empty `CUDA_VISIBLE_DEVICES`. Validate cached bytes with `control validate-cache` or verify the same signed-off inventory and all file stamps against a previously completed hash pass.

1. Review the reservation, host, processes, mounted storage, versions, code and input hashes. Record the host, stage, identity digest, observation timestamp and authorized end in `reservation.json`. A failed or missing check blocks admission.
2. Each ordered sequence uses a transient user process with systemd notification, a 6-second watchdog, control-group shutdown, 12-second stop timeout, no restart, private file permissions, 12 GiB memory high, 16 GiB memory max and no new swap. Use `python -Bs -m RQ.SLM.c32.control start "$root" "$stage" --through "$last"` with the same ordered stages in the reservation. Omit the last option for one stage. Calling the worker directly is rejected.
3. Run `probe`, `test-release`, `test-sensor` and `test-tcp` in order. The tests use a tiny owned CUDA tensor. The first ignores TERM to exercise KILL. The second loses its dedicated sensor. The third uses one zero-payload TCP connection to the local listener. Acknowledge only the particular drill after reconnecting and inspecting the matching supervisor receipt and Orca alert. Supply its session and systemd invocation to `control accept-drill`. A general incident cannot pass this check.
4. Qualify `qualify-base` and `qualify-detect` before `run-base` and `run-detect`. Use three disjoint development cases per model, plus both forced-budget trials. The warm-up and development replay use an isolated database to test rollback and reopening. Their times and keys never enter the 888 cases. Automatic restart stays off.
5. An observed competing GPU context, loss of the sensor, missing listener, socket activity or an exceeded resource limit stops the owned process group. The first entry and any return after contention, observer loss or uncertain continuity require a fresh 300 seconds of observed idle. Within one invocation, the same independent sensor monitors GPU, socket state and events, service identity, resources and heartbeat through worker release and all transition checks. A new sample, a verified release, a free device and all preflight checks are required at every boundary. The observation logs in `windows/` and the receipts in `admission/` are evidence only. Neither the dashboard nor a previous receipt can grant entry. The supervisor verifies context disappearance and restoration to the pre-run free VRAM value within 10 seconds. A failed release writes `BLOCKED`. No service or other user process is modified.

The independent guard checks the current T.Limit and the device-reported operating, slowdown and shutdown limits using the same NVIDIA XML sample as the GPU context list. At 82°C, report a warning. Margin is the current T.Limit minus the maximum operating T.Limit. The study reserves the operating-to-shutdown span on the safe side of the operating limit. Stop immediately at that reserve or less. Stop if the margin stays within one additional operating-to-slowdown span of the reserve for three seconds. These are study buffers, not NVIDIA recommendations. Hardware limits and clocks are unchanged.

An active software or hardware thermal event, a changed thermal time counter, a change in the threshold tuple, missing or inconsistent fields, or a zero fan command under heat triggers a stop. The fan command is an intended percentage. A blocked physical fan cannot be ruled out by a nonzero command. Read the margin trend and thermal events together. See [NVIDIA SMI temperature and event documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html).

Run three sequences under normal conditions. Start with `probe --through test-sensor`. During the deliberate release review the observer stays active for up to 300 seconds. Reconnect to check and acknowledge this alert before the next drill. Losing the sensor forces a new idle interval before the standalone `test-tcp` stage. Its own TCP signal invalidates that interval. After reviewing it, start `qualify-base --through run-detect`. A failed check stops the sequence. Stage order, individual load checks, the time limit and manual resumption rules remain in force.

The TCP rule supersedes the original request-counter condition. Read both kernel TCP tables and listen for socket destroy events on port 11434. This signal may include idle connections. It cannot measure request volume. Logins alone are informational. The live display never queries an HTTP endpoint. F2 shows the overview, F3 GPU owners and memory, F4 cell details and qualification, F5 the conditional training track, and F6 hourly history. During an interruption the durable ledger and supervisor receipts take precedence over the display.

## Compiler interruption and provenance

The first Base worker stopped during its 21st request with PyTorch 2.7.1 `FailOnRecompileLimitHit`. Its 20 terminal outcomes and 42 attempt events remain in the original ledger. For this recovery only, supply `--prior <reviewed-directory>` to the local manifest command. The directory contains the closed SQLite ledger, original identity, alert and matching GPU return receipt. At the server, initialize a new ledger once under both writer locks with `Ledger(new, identity, prior=old)`. This imports the reviewed results and events, with a new run key and unchanged bodies. Source identity, database, receipt, ordered results and events are bound by SHA-256. No supervisor approval is imported. Requalify the release from the beginning.

For both models the replacement worker clears PyTorch's compiler cache at each new matched case (arm A) and before each development example. The first interrupted C resumes in a fresh worker after warm-up. Decoding, model, sampler, input order and seeds are unchanged. The development replay must equal its warm-up output after a reset. This cannot establish equivalence on unobserved test outputs. Preserve the release boundary in analyses and do not compare timings across it.

## Recovery and interpretation

Use the exact recorded Python sources to recover a run. The verifier checks them against both the archived source tree and the server identity. The two read-only renderers under `orca/` are versioned separately. Their final view measures stage time from the first attempt of the current release through completion, including idle intervals. Use the ledger for prior-release results and per-request timing.

Retrieve `export/{identity.json,records.jsonl,events.jsonl,receipt.json}` into an empty local transfer directory. Preserve the separate proof files. Run `uv run --frozen --extra dev python -m RQ.SLM.c32.recover "$run" "$transfer"`. This verifies local evidence, code and transfer digests, attempt order, key coverage, seed, ID list, budget and recorded status. A partial transfer can have a receipt. Only a verified six-cell result with 148 terminal keys in each cell gets a completion report and full scoring. A cancelled attempt can resume on the unfinished key after cause review. A terminal model failure remains in the denominator and is never retried.

- Q1 requires the exact partition up to permutation. Q2 also requires correct CCS types. Invalid output scores zero on both.
- Q3 reconstructs per-group patches and compares multisets of paths, normalized ranges and changed lines against independent source-commit signatures. It makes no claim about Git application or a successful build.
- For each valid partition, calculate the fraction of unordered hunk pairs for which the model agrees with the source on whether the pair belongs together. Average the resulting scores equally across cases that are valid for both sides of a contrast. Report the common denominator. This follows the Rand index in [SmartCommit, §4.3.1](https://www.cs.cmu.edu/~ckaestne/pdf/fse21_sc.pdf#page=8). Our file baseline simply groups hunks by path pair. It does not implement SmartCommit.
- Report paired improvements and regressions, output error categories, common-valid-case mean Rand index, split and merge counts, repository omission sensitivity and the eight cases chosen before inference. The file baseline yields 16/148 exact partitions and mean RI 0.71449.
- Interpret C together with C−B. All 148 saved type sets equal the gold set and have the same size as the original grouping. This selection conditions on correct detection by one adapter. The base model has no comparable detection guarantee. Of 148 cases, 140 reuse at least one original commit. Shared sources, repository imbalance, synthetic message clues, and one grouping seed limit generalization.

A successful transfer produces `local-receipt.json`. Full recovery also writes `complete.json` and the three files in `scores/`. Use `summary.json` for per-cell and paired metrics, `per_case.jsonl` to trace a cell back to its 148 cases, and `examples.jsonl` for the eight cases selected before inference. Output failures appear in the rates, while cancellations remain in the attempt log.

The optional grouping adapter requires separate approval after recovery. The candidate training pool retains 1,371 of 1,400 rows and 18,862 hunks including single-group changes. It uses the original 12 target modules, rank 32, alpha 48, dropout 0.05, five epochs and the original optimizer settings. Its 16,384-token training limit, JSON-plus-EOS mask, full memory ladder, checkpoint restoration and release evidence are independent of inference. The mandatory controller cannot launch training or upload an adapter.
