"""Linux-only conformance check. No CUDA, proprietary weights, evaluation items or outputs."""

import os

from .common import REVISION, encode, require
from .generation import mask_for, sample


def check():
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU check requires CUDA disabled"
    )
    from pathlib import Path

    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

    require(not torch.cuda.is_available(), "CUDA exposed")
    require(transformers.__version__ == "5.5.0", "HF runtime")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    t = AutoTokenizer.from_pretrained(
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen3.6-27B/snapshots"
        / REVISION,
        local_files_only=True,
    )
    base = GPT2LMHeadModel(
        GPT2Config(
            n_layer=1,
            n_head=1,
            n_embd=16,
            n_positions=128,
            vocab_size=len(t),
            eos_token_id=t.eos_token_id,
            pad_token_id=t.pad_token_id,
        )
    ).eval()
    x = torch.tensor([[66, 67, 68]])
    checks = []
    for variant in ("base", "peft"):
        dummy = base
        if variant == "peft":
            dummy = get_peft_model(
                base,
                LoraConfig(
                    r=2,
                    target_modules=["c_attn"],
                    task_type="CAUSAL_LM",
                    fan_in_fan_out=True,
                ),
            ).eval()
        mask = mask_for(dummy, t)
        result = sample(dummy, t, x, 5, mask, 42)
        require(result["raw"].lstrip().startswith("{"), "unmasked output")
        repeat = sample(dummy, t, x, 5, mask, 42)
        require(result == repeat, "generation reset")
        stress = sample(dummy, t, x, 4, None, 42, stress=True)
        require(stress["tokens"] == 4, "budget control")
        checks.append(
            {
                "path": variant,
                "processors": result["processors"],
                "deterministic": True,
                "forced": 4,
            }
        )
    require(not torch.cuda.is_initialized(), "CUDA side effect")
    print(encode(checks))


if __name__ == "__main__":
    check()
