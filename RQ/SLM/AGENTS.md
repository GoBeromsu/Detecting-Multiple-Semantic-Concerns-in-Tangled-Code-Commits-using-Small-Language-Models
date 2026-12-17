# RQ/SLM: two independent model paths

This folder holds two separate fine-tuning paths. They share no configs and do not import each other. Most mistakes here come from mixing them, so check which path a file belongs to before you change it.

## Qwen3-14B path (arXiv v1)

- Files: `train.py`, `infer.py`, `convert_to_gguf.py`, configs `configs/{qwen,phi,gpt_oss}.yml`, `sweep.yaml` and `deepspeed.json`.
- This path produced the arXiv v1 results on the Sheffield Stanage cluster (A100 and H100). It stays for reproducibility. Its results are at tag `arxiv-v1-results`.
- Keep `train.py`, `infer.py` and `convert_to_gguf.py` byte-identical. `__test__/fixtures/slm/protected-files.sha256` checks their hashes and `__test__/test_slm_legacy_contract.py` checks their structure.
- Run the files as scripts, for example `python RQ/SLM/train.py --config RQ/SLM/configs/qwen.yml`.

## Qwen3.6-27B path (current manuscript, `unsloth/`)

- Run the modules with `python -m RQ.SLM.unsloth.{train,infer,memory}`. `unsloth/RUNBOOK.md` gives the host setup and training procedure.
- For the inference that the paper reports, follow "Corrected paper sweep (R2)" in `README.md`, not section 12 of the runbook. The paper uses `--paper` (six conditions). The runbook describes the default sweep of ten conditions, and its retry advice does not apply to the paper runs: each LoRA repeat keeps its 12 rejected outputs in `failures.jsonl`, with no retry.
- `unsloth/configs/qwen3_6_27b.yml` is the only training config. Host facts are in `configs/hosts/blackwell-rtx-pro-6000.yml`.
- Training uses Unsloth. Evaluation uses Transformers with PEFT. The adapter stays unmerged, and there is no GGUF file.
- Training ran on one local NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition GPU. `configs/hosts/blackwell-rtx-pro-6000.yml` records that host, and `preflight.py` checks the hostname recorded in the probe JSON before training. The R2 paper inference ran on an RTX PRO 6000 Blackwell Server Edition GPU, and inference has no hostname check. Do not pool latencies from the two hosts. Stanage cannot run this path.

| Module | Role |
|--------|------|
| `config.py` | Loads and validates the config and host profile. Rejects non-BF16, quantization, `flash_attention_2`, left padding and packing |
| `data.py` | Loads splits, validates rows, renders chats, computes canonical hashes |
| `runtime.py` | Lazy Unsloth and TRL constructors, response-only mask |
| `probe.py` | Captures host facts read-only into the probe JSON that `preflight.py` reads |
| `preflight.py` | Validates host facts read-only before allocation |
| `memory.py`, `_memory_worker.py`, `_memory_types.py` | Per-length memory qualification in a child process |
| `adapter.py` | CPU-only, content-addressed adapter validation |
| `generation.py`, `results.py`, `infer_options.py` | Constrained JSON generation, result schema and finalization, inference CLI options |
| `train.py`, `infer.py` | Training CLI and BF16 PEFT inference and verification CLI |
| `_types.py` | Shared Protocols, TypedDicts and aliases. Import these symbols from here, not from modules that re-export them |

### Invariants

The code enforces these. Do not weaken them, because the reported results depend on them.

- The training set keeps all 1,400 rows. No row exceeds 16,384 tokens under the Qwen3.6-27B tokenizer, so the exclusion list is empty. Any other row count at 16,384 is an error.
- Supervision covers only the response: the JSON object and EOS. The manifest records `objective: response_only_json_eos`.
- The pad token must exist and differ from EOS. Generation fails otherwise. There is no fallback that pads with EOS.
- The base model loads in BF16. LoRA master weights and normalization weights stay in FP32, which is the intended mixed precision of Unsloth and PEFT. The precision checks accept BF16 and FP32 and reject FP16, because FP16 trains without errors and degrades silently.
- Rank 32, alpha 48, dropout 0.05, 12 target modules. `mtp` and `visual` modules are excluded.
- `autocast_adapter_dtype=False`. TRL 0.20 with a real Hugging Face `Dataset` and `SFTConfig(max_length, dataset_text_field, packing=False)`.
- Outlines 1.3.2 API: `from_transformers`, `Generator` and `JsonSchema`. Not `JSONLogitsProcessor`.
- The memory ladder is exactly `(2048, 4096, 8192, 12288, 16384)`. `approved_16384` is recorded only when every length passes and the preflight hashes match.
- `max_seq_length` is 16,384 and comes only from the config. There is no CLI override, and the guard is in `config.py`.

### Status

The CPU parts (config, preflight, data, adapter, results, orchestration) are covered by `__test__/unsloth/`. Training ran on the Max-Q Workstation host, and the R2 paper inference sweep ran on the Server Edition host. The sweep produced three repeated runs each under `results/Qwen3.6-27B/` and `results/Qwen3.6-27B-LoRA/`, aggregated into `avg_result/`. Each LoRA run records `adapter_sha256` and `config_sha256` in `run_identity.json`. Inference uses seed 42 plus the row index.

A full training run uploads its adapter to Hugging Face when it finishes, so ask the author before you start one.

Every new full training run still needs the memory gate. `--smoke` and `--inspect-template` runs skip it. A full run does not start until `memory.py` has recorded `approved_16384` with config, host and measurement hashes that still match the files on disk. On a machine without the GPU, `outputs/unsloth/` holds only empty scaffolding, because the adapters live on the GPU host.

### Keep these choices

- Do not point 27B tooling at the 14B configs, or the reverse.
- Do not add CLI overrides for learning rate, rank, alpha, device index or maximum sequence length. The small CLI is intentional, so that every run uses the recorded config.
