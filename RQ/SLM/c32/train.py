"""Optional grouping adapter. No upload, inherited LoRA or classification checkpoint."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import time
from pathlib import Path

from .common import (
    REPO,
    REVISION,
    IntegrityError,
    checksum,
    encode,
    files_hash,
    load,
    read_rows,
    require,
    save,
    token,
    validate_groups,
)
from .contract import render, training_pair
from .ledger import exclusive

CONFIG = REPO / "RQ/SLM/unsloth/configs/qwen3_6_27b.yml"
LADDER = (2048, 4096, 8192, 12288, 16384)
STEPS = math.ceil(1371 / 8) * 5
REQUIRED = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
}


def check_config(path=CONFIG):
    from RQ.SLM.unsloth.config import load_config

    cfg = load_config(path)
    require(
        cfg.model.revision == REVISION and cfg.model.id == "Qwen/Qwen3.6-27B",
        "base revision",
    )
    lora = cfg.lora
    t = cfg.training
    require(
        (lora.rank, lora.alpha, lora.dropout, len(lora.target_modules))
        == (32, 48, 0.05, 12),
        "adapter settings",
    )
    require(
        (
            t.per_device_train_batch_size,
            t.gradient_accumulation_steps,
            t.num_train_epochs,
            t.seed,
            t.learning_rate,
            t.warmup_ratio,
            t.lr_scheduler_type,
            t.optim,
            t.save_strategy,
            t.max_seq_length,
        )
        == (1, 8, 5, 42, 5e-5, 0.1, "linear", "adamw_torch", "epoch", 16384),
        "training settings",
    )
    require(
        cfg.technical.attn_implementation == "sdpa" and not t.packing, "runtime drift"
    )
    return cfg


def gate(previous, approval, identity, ladder, *, resume=False, checkpoint=None):
    require(
        previous.get("complete")
        and previous.get("optional_training_eligible")
        and previous.get("recovered") == 888
        and previous.get("incomplete") == previous.get("unstarted") == 0
        and previous.get("cells")
        == {m + "-" + a: 148 for m in ("base", "detect") for a in "ABC"},
        "mandatory recovery first",
    )
    require(
        approval.get("stage") == "grouping-training"
        and approval.get("identity") == token(identity)
        and approval.get("recovery") == token(previous)
        and approval.get("approved") is True,
        "separate authorization missing",
    )
    require([x["length"] for x in ladder] == list(LADDER), "memory ladder missing")
    for r in ladder:
        require(
            r.get("stage") == "grouping-training"
            and r.get("identity") == token(identity)
            and r.get("completed_step")
            and r["free_mib"] > 18000
            and r["ram_bytes"] > 9 * 2**30
            and r["swap_growth"] <= 128 * 2**20
            and r["disk_bytes"] > 18 * 2**30
            and r.get("thermal_verified") is True
            and r.get("release_verified") is True,
            "unqualified training",
        )
    if resume:
        verify_checkpoint(checkpoint, identity)


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def verify_checkpoint(folder, identity):
    if folder is None:
        raise IntegrityError("checkpoint missing")
    require(
        folder.is_dir() and not folder.is_symlink(),
        "checkpoint unavailable",
    )
    meta = load(folder / "c32.json")
    require(
        meta["identity"] == token(identity)
        and folder.name == f"checkpoint-{meta['step']}",
        "checkpoint identity drift",
    )
    state = load(folder / "trainer_state.json")
    require(
        state["global_step"] == meta["step"]
        and state["max_steps"] == STEPS
        and meta["step"] in range(STEPS // 5, STEPS + 1, STEPS // 5),
        "checkpoint progress drift",
    )
    require(not any(p.is_symlink() for p in folder.rglob("*")), "checkpoint symlink")
    observed = files_hash(folder)
    observed.pop("c32.json")
    require(
        observed == meta["files"] and REQUIRED <= set(observed),
        "checkpoint digest mismatch",
    )
    require(
        all((folder / name).stat().st_size > 0 for name in REQUIRED),
        "empty checkpoint file",
    )
    return meta


def publish_checkpoint(src, dest, identity, step):
    """Seal a completed epoch, then rename it on the same filesystem."""
    require(
        src.is_dir() and src.stat().st_dev == dest.stat().st_dev,
        "checkpoint filesystem",
    )
    require(not any(p.is_symlink() for p in src.rglob("*")), "unsafe checkpoint")
    files = files_hash(src)
    require(REQUIRED <= set(files) and "c32.json" not in files, "incomplete checkpoint")
    for name in files:
        with (src / name).open("rb") as f:
            os.fsync(f.fileno())
    save(src / "c32.json", {"identity": token(identity), "files": files, "step": step})
    verify_checkpoint(src, identity)
    fsync_dir(src)
    final = dest / src.name
    require(not final.exists(), "checkpoint already exists")
    src.rename(final)
    fsync_dir(dest)
    return final


def render_training(path, t):
    require(
        t.pad_token_id is not None and t.pad_token_id != t.eos_token_id, "pad/EOS drift"
    )
    examples = []
    reference = []
    seen = set()
    for r in read_rows(path):
        user = r["user"]
        require(
            set(user) == {"message", "files", "hunks"} and r["id"] not in seen,
            "hint or duplicate",
        )
        require(not validate_groups(r["response"], user["hunks"]), "invalid target")
        seen.add(r["id"])
        seq, offset = training_pair(t, user, r["response"])
        require(0 < offset < len(seq) <= 16384, "training overflow")
        answer = encode(r["response"]) + t.eos_token
        examples.append({"text": render(t, user) + answer})
        reference.append((seq, offset))
    require(
        len(examples) == 1371
        and sum(len(x["user"]["hunks"]) for x in read_rows(path)) == 18862,
        "train census",
    )
    return examples, reference


def verify_mask(ds, reference):
    require(len(ds) == len(reference), "SFT row loss")
    for item, (ids, offset) in zip(ds, reference):
        require(
            list(item["input_ids"]) == ids
            and list(item["labels"]) == [-100] * offset + ids[offset:],
            "response mask mismatch",
        )


def attach_checkpoint_writer(trainer, output, identity):
    from types import MethodType
    from unittest.mock import patch

    original = trainer._save_checkpoint

    def save_epoch(self, *args, **kwargs):
        step = self.state.global_step
        require(self.state.max_steps == STEPS, "unexpected optimizer schedule")
        staging = Path(tempfile.mkdtemp(prefix=".epoch-", dir=output))
        with patch.object(self, "_get_output_dir", return_value=str(staging)):
            original(*args, **kwargs)
        folder = publish_checkpoint(
            staging / f"checkpoint-{step}", output, identity, step
        )
        save(
            output / "latest.json",
            {
                "path": folder.name,
                "step": step,
                "identity": token(identity),
                "digest": checksum(folder / "c32.json"),
            },
        )

    trainer._save_checkpoint = MethodType(save_epoch, trainer)


def run(root, identity, data, dest, previous, approval, ladder, checkpoint=None):
    """Called only from an isolated worker under active remote supervision."""
    from .infer import pulse

    require(
        os.environ.get("C32_RUN")
        and os.environ.get("HF_HUB_OFFLINE") == "1"
        and os.environ.get("WANDB_MODE") == "disabled",
        "missing isolated supervisor",
    )
    gate(
        previous,
        approval,
        identity,
        ladder,
        resume=checkpoint is not None,
        checkpoint=checkpoint,
    )
    require(
        checksum(data) == identity["training"]
        and checksum(CONFIG) == identity["config"],
        "train identity changed",
    )
    cfg = check_config()
    storage = Path("/media/LOCAL_OWNER/Elements")
    require(
        storage.is_mount()
        and dest.resolve().is_relative_to(storage / "beomsu")
        and shutil.disk_usage(storage).free > 18 * 2**30,
        "training storage unavailable",
    )
    require(root.name == identity["run_id"] and dest.name == root.name, "unknown run")
    with exclusive(root):
        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
        if (dest / "started.json").exists():
            if checkpoint is None:
                raise IntegrityError("prior training requires verified restore")
            latest = load(dest / "latest.json")
            require(
                checkpoint == dest / latest["path"]
                and checksum(checkpoint / "c32.json") == latest["digest"],
                "latest checkpoint mismatch",
            )
        else:
            require(
                checkpoint is None and not list(dest.iterdir()),
                "unrecognized training directory",
            )
            save(dest / "started.json", {"identity": token(identity)})
        pulse(root, "training-load")
        from RQ.SLM.unsloth.runtime import create_runtime, create_trainer

        runtime = create_runtime(cfg, 0)
        from transformers import Trainer, TrainerCallback

        examples, reference = render_training(data, runtime.tokenizer)
        trainer = create_trainer(runtime, examples, cfg, dest, "none", None)
        if not isinstance(trainer, Trainer):
            raise IntegrityError("transformers trainer required")
        require(
            not trainer.args.push_to_hub and not trainer.args.report_to,
            "external logging or upload",
        )
        verify_mask(trainer.train_dataset, reference)
        attach_checkpoint_writer(trainer, dest, identity)

        class Progress(TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                require(state.max_steps == STEPS, "schedule drift")

            def on_step_end(self, args, state, control, **kwargs):
                pulse(root, "training", step=state.global_step, epoch=state.epoch)

            def on_log(self, args, state, control, logs=None, **kwargs):
                latest = (
                    load(dest / "latest.json")
                    if (dest / "latest.json").is_file()
                    else {}
                )
                save(
                    root / "train-progress.json",
                    {
                        "stamp": time.time(),
                        "epoch": state.epoch,
                        "step": state.global_step,
                        "loss": (logs or {}).get("loss"),
                        "learning_rate": (logs or {}).get("learning_rate"),
                        "checkpoint": latest.get("path"),
                    },
                )

        trainer.add_callback(Progress())
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        require(trainer.state.global_step == STEPS, "incomplete training")
        for step in range(STEPS // 5, STEPS + 1, STEPS // 5):
            verify_checkpoint(dest / f"checkpoint-{step}", identity)
        pending = Path(tempfile.mkdtemp(prefix=".adapter-", dir=dest))
        from peft import PeftModel

        if not isinstance(trainer.model, PeftModel):
            raise IntegrityError("grouping adapter required")
        trainer.model.save_pretrained(str(pending), safe_serialization=True)
        require(
            {"adapter_config.json", "adapter_model.safetensors"}
            <= set(files_hash(pending)),
            "final adapter files",
        )
        final = dest / "adapter"
        require(not final.exists(), "existing final adapter")
        pending.rename(final)
        fsync_dir(dest)
        save(
            dest / "receipt.json",
            {"identity": token(identity), "files": files_hash(final), "steps": STEPS},
        )
        return final
