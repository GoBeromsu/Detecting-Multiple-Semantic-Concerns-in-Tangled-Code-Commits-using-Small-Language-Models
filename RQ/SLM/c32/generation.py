"""C3.2 sampling, with one precision and decoding path for both arms."""

from __future__ import annotations

import time
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import TypedDict

from .common import REVISION, encode, require
from .contract import SCHEMA, measure, render, tokens


def presence(start):
    LogitsProcessor = import_module("transformers").LogitsProcessor

    class GeneratedPresence(LogitsProcessor):
        def __call__(self, input_ids, scores):
            tail = input_ids[:, start:]
            # All occurrences of one token get the same score, independent of count.
            seen = scores.gather(1, tail)
            return scores.scatter(1, tail, seen - 1.5)

    return GeneratedPresence()


def processors(mask, start):
    from transformers import (
        LogitsProcessorList,
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    return LogitsProcessorList(
        [
            mask,
            presence(start),
            TemperatureLogitsWarper(0.7),
            TopKLogitsWarper(20),
            TopPLogitsWarper(0.8),
        ]
    )


def runtime_config(t, n):
    from transformers import GenerationConfig

    require(
        t.pad_token_id is not None and t.pad_token_id != t.eos_token_id, "invalid pad"
    )
    # Warpers are explicitly part of processors(), never appended again by HF.
    return GenerationConfig(
        max_new_tokens=n,
        pad_token_id=t.pad_token_id,
        eos_token_id=t.eos_token_id,
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        min_p=None,
        repetition_penalty=1.0,
        renormalize_logits=False,
        use_cache=True,
        num_beams=1,
        return_dict_in_generate=False,
    )


def load_model(name, adapter, limit):
    import sys

    require(
        sys.platform.startswith("linux")
        and version("transformers") == "5.5.0"
        and version("outlines") == "1.3.2",
        "engine drift",
    )
    unsloth = import_module("unsloth")
    import torch

    from RQ.SLM.unsloth.generation import (
        _assert_runtime_precision,
        _attach_adapter,
        _name_architecture,
    )

    require(
        name in ("base", "detect", "group") and ((name == "base") == (adapter is None)),
        "model identity",
    )
    require(0 < limit <= 262144, "unqualified model length")
    model, t = unsloth.FastLanguageModel.from_pretrained(
        model_name="Qwen/Qwen3.6-27B",
        revision=REVISION,
        max_seq_length=limit,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        load_in_8bit=False,
        load_in_16bit=True,
        device_map={"": 0},
        attn_implementation="sdpa",
        text_only=True,
    )
    _name_architecture(model)
    if adapter is not None:
        model = _attach_adapter(model, Path(adapter))
        if not isinstance(model, torch.nn.Module):
            raise TypeError("adapter must be a torch module")
        require(
            not any(getattr(m, "merged", False) for m in model.modules()),
            "merged adapter",
        )
    model.eval()
    model.config.use_cache = True
    _assert_runtime_precision(model, (torch.bfloat16, torch.float32))
    require(
        t.pad_token_id is not None and t.pad_token_id != t.eos_token_id, "pad/EOS drift"
    )
    return model, t


def mask_for(model, t):
    outlines = import_module("outlines")

    gen = outlines.Generator(
        outlines.from_transformers(model, t),
        outlines.types.JsonSchema(encode(SCHEMA)),
        backend="outlines_core",
    )
    return gen.logits_processor


class Generation(TypedDict):
    raw: str
    tokens: int
    end: str
    processors: list[str]


def sample(
    model, t, x, n, mask, seed, stress=False, *, prefill: list[float] | None = None
) -> Generation:
    from unittest.mock import patch

    import torch
    from transformers import LogitsProcessorList

    # Limit interception to the single generate() call in this dedicated process.
    # Verify the final HF list after any model defaults and wrappers were applied.
    if stress:

        class ForceBudget:
            def __call__(self, input_ids, scores):
                scores[:, t.eos_token_id] = -float("inf")
                return scores

        pipe = LogitsProcessorList([ForceBudget()])
    else:
        mask.reset()
        pipe = processors(mask, x.shape[-1])
    cfg = runtime_config(t, n)
    expected = tuple(pipe)
    actual = []
    original = LogitsProcessorList.__call__

    def audited(self, input_ids, scores, **kwargs):
        if not actual:
            require(
                len(self) == len(expected)
                and all(a is b for a, b in zip(self, expected)),
                "effective sampling order changed",
            )
            if prefill is not None:
                torch.cuda.synchronize()
                prefill.append(time.monotonic() - started)
            actual.extend(type(p).__name__ for p in self)
        return original(self, input_ids, scores, **kwargs)

    torch.manual_seed(seed)
    started = time.monotonic()
    with torch.inference_mode(), patch.object(LogitsProcessorList, "__call__", audited):
        seq = model.generate(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            generation_config=cfg,
            logits_processor=pipe,
        )
    require(actual, "engine did not apply verified generation path")
    new = seq[0, x.shape[-1] :].tolist()
    require(
        0 < len(new) <= n and (len(new) == n or new[-1] == t.eos_token_id),
        "unexpected generation stop",
    )
    if stress:
        require(len(new) == n and t.eos_token_id not in new, "early EOS in stress")
    eos = new[-1] == t.eos_token_id
    return {
        "raw": t.decode(new[:-1] if eos else new, skip_special_tokens=False),
        "tokens": len(new),
        "end": "forced_budget" if stress else ("eos" if eos else "limit"),
        "processors": actual,
    }


def infer_one(model, t, mask, task, budget, *, prefill: list[float] | None = None):
    import torch

    require(measure(t, task) == budget, "token budget or rendered input drift")
    x = torch.tensor([tokens(t, render(t, task["user"]))], device="cuda:0")
    return sample(model, t, x, budget["O"], mask, task["seed"], prefill=prefill)


def stress_one(model, t, i, o):
    import torch

    marker = tokens(t, " Example")
    require(marker and marker[0] not in t.all_special_ids, "invalid synthetic token")
    x = torch.full((1, i), marker[0], device="cuda:0", dtype=torch.long)
    result = sample(model, t, x, o, None, 42, stress=True)
    return {"I": i, "O": o, "produced": result["tokens"], "end": result["end"]}
