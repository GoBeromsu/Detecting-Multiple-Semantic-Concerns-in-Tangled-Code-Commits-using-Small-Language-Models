import argparse
import hashlib
import math
import os
import sys
import json
import pandas as pd
from typing import List, Optional
from pathlib import Path
from dotenv import load_dotenv
import time
from itertools import product
from datetime import datetime, timezone

sys.path.append(str(Path(__file__).resolve().parents[2]))

from RQ.sweep import (
    BUDGETS,
    ROWS,
    add_options,
    cell,
    compile_plan,
    preview,
    require_staging,
    selected,
)
import utils.prompt as prompt
import utils.llms as llms
import utils.eval as eval_utils
import RQ.main as rq_main
from utils.llms import constant
from datasets import load_dataset

# Load environment variables from .env file
load_dotenv()

MODEL_NAME = "gpt-4.1-2025-04-14"
DATASET_REPO_ID = (
    "Berom0227/Detecting-Semantic-Concerns-in-Tangled-Code-Changes-Using-SLMs"
)
DATASET_REVISION: Optional[str] = None
RESULTS_DIR = "results/gpt"

# Inference constants
CONTEXT_WINDOWS = list(BUDGETS)
SHOT_TYPES = ["Zero-shot"]
MAX_TOKENS = 16384
SEED = 42
TEMPERATURE = 0.3
INCLUDE_MESSAGE = True
LOCAL_TEST = (
    Path(__file__).resolve().parents[2] / "datasets/data/tangled_ccs_dataset_test.csv"
)
START_TIME_STR: str = datetime.now().strftime("%Y%m%d%H%M%S")


def canonical_test() -> pd.DataFrame:
    return pd.read_csv(LOCAL_TEST, keep_default_na=False)


def verify_selected(
    directory: Path, plan: tuple[str, ...], *, seal: bool = False
) -> None:
    """Check before sealing; later verification also detects changes to valid-looking rows."""
    source = canonical_test()
    identity = directory / "run_identity.json"
    meta = json.loads(identity.read_text(encoding="utf-8"))
    sha_order = [json.loads(s) for s in source.shas]
    if (
        len(source) != ROWS
        or meta.get("cells") != list(plan)
        or meta.get("ordered_test_shas") != sha_order
        or meta.get("split_sha256")
        != hashlib.sha256(LOCAL_TEST.read_bytes()).hexdigest()
    ):
        raise ValueError("wrong plan or test split")
    expected = {directory / f"{key}_zs.csv" for key in plan}
    if set(directory.rglob("*.csv")) != expected:
        raise ValueError("result files do not match the requested plan")
    digests = {}
    for path in sorted(expected | {identity}):
        digests[path.relative_to(directory).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        if path == identity:
            continue
        saved = pd.read_csv(path, keep_default_na=False, dtype=str)
        if (
            list(saved.columns) != constant.DEFAULT_DF_COLUMNS
            or len(saved) != ROWS
            or saved.shas.tolist() != list(map(str, sha_order))
            or saved.actual_types.tolist() != source.types.tolist()
            or not saved.context_len.eq(path.stem.removesuffix("_zs")).all()
            or not saved.with_message.eq(str(path.parent.name == "msg1")).all()
        ):
            raise ValueError(f"incomplete or mismatched result at {path}")
        for row in saved.to_dict("records"):
            predicted, actual = (
                json.loads(row["predicted_types"]),
                json.loads(row["actual_types"]),
            )
            elapsed = float(row["inference_time"])
            if (
                not isinstance(predicted, list)
                or not predicted
                or not set(predicted) <= set(constant.COMMIT_TYPES)
                or len(predicted) != len(set(predicted))
                or int(row["concern_count"]) != len(actual)
                or not math.isfinite(elapsed)
                or elapsed < 0
            ):
                raise ValueError(f"invalid prediction or timing at {path}")
            metrics = eval_utils.calculate_metrics(predicted, actual)
            if any(row[k] != str(v) for k, v in metrics.items()):
                raise ValueError(f"inconsistent metrics at {path}")
    receipt = directory / "COMPLETE"
    if seal:
        with receipt.open("x", encoding="utf-8") as handle:
            json.dump(digests, handle, sort_keys=True)
    elif json.loads(receipt.read_text(encoding="utf-8")) != digests:
        raise ValueError("files changed since completion")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        allow_abbrev=False, description="Run GPT inference sweep."
    )
    add_options(parser)
    parser.add_argument(
        "--verify-only",
        type=Path,
        metavar="RUN_DIR",
        help="Check an explicit GPT plan without API calls.",
    )
    parser.add_argument("--model", type=str, default=MODEL_NAME)
    parser.add_argument("--dataset-repo", type=str, default=DATASET_REPO_ID)
    parser.add_argument("--dataset-revision", type=str, default=DATASET_REVISION)
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    args.plan = compile_plan(parser, args.message, args.context_windows, args.plan)
    args.context_windows = CONTEXT_WINDOWS
    if args.verify_only is not None and (args.plan is None or args.dry_run):
        parser.error("--verify-only needs the original selection, without --dry-run")
    if args.plan is not None:
        if args.limit is not None:
            parser.error("explicit selections cannot be combined with --limit")
        if not args.dry_run and args.verify_only is None:
            require_staging(
                parser, Path(__file__).resolve().parents[2] / args.results_dir
            )
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    return args


def measure_performance(
    model_name: str,
    truncated_dataset: pd.DataFrame,
    system_prompt: str,
    csv_path: Path,
    context_len: int,
    with_message: bool,
    *,
    fail_fast: bool = False,
) -> None:
    for row in truncated_dataset.itertuples():
        actual_types: List[str] = json.loads(row.types)
        shas: List[str] = json.loads(row.shas)
        try:
            start_time = time.time()
            predicted_types = llms.openai_api_call(
                api_key=os.getenv("OPENAI_API_KEY"),
                commit=row.truncated_commit,
                system_prompt=system_prompt,
                model=model_name,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                seed=SEED,
            )
            end_time = time.time()
            inference_time = end_time - start_time
        except Exception as e:
            if fail_fast:
                raise
            print(f"[{row.Index}] Error: {e}")
            predicted_types = []
            inference_time = 0.0
        metrics = eval_utils.calculate_metrics(predicted_types, actual_types)

        result_df = pd.DataFrame(
            [
                {
                    "predicted_types": json.dumps(predicted_types),
                    "actual_types": row.types,
                    "inference_time": inference_time,
                    "shas": shas,
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "exact_match": metrics["exact_match"],
                    "hamming_loss": metrics["hamming_loss"],
                    "context_len": context_len,
                    "with_message": with_message,
                    "concern_count": len(actual_types),
                }
            ],
            columns=constant.DEFAULT_DF_COLUMNS,
        )

        result_df.to_csv(csv_path, mode="a", header=False, index=False)
        if row.Index % 10 == 0:
            print(f"[{row.Index}] appended to {csv_path}")


def main() -> None:
    args = parse_args()

    if args.verify_only is not None:
        verify_selected(args.verify_only, args.plan)
        return
    if args.dry_run:
        preview(
            [
                cell(m, n)
                for n in args.context_windows
                for m in (True, False)
                if selected(args.plan, n, m)
            ],
            min(ROWS, args.limit or ROWS),
        )
        return
    repo_root: Path = Path(__file__).resolve().parents[2]
    root = repo_root / args.results_dir
    if args.plan is not None:
        root.mkdir(parents=True, exist_ok=False)
    base_model_dir: Path = root / START_TIME_STR
    print(f"Creating base results directory: {base_model_dir}")
    base_model_dir.mkdir(parents=True, exist_ok=False)

    started_at: str = datetime.now(timezone.utc).isoformat()

    load_kwargs = {"split": "test"}
    if args.dataset_revision:
        load_kwargs["revision"] = args.dataset_revision
    tangled_df: pd.DataFrame = load_dataset(
        args.dataset_repo, **load_kwargs
    ).to_pandas()

    if args.limit is not None:
        tangled_df = tangled_df.head(args.limit).reset_index(drop=True)

    if args.plan is not None:
        source = canonical_test()
        if len(tangled_df) != ROWS or not tangled_df.reset_index(drop=True)[
            source.columns
        ].equals(source):
            raise ValueError(
                "selected plan requires the matching repository test split before API calls"
            )
    run_identity = {
        "model": args.model,
        "dataset_repo": args.dataset_repo,
        "dataset_revision": args.dataset_revision,
        "context_windows": args.context_windows,
        "shot_types": SHOT_TYPES,
        "seed": SEED,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "row_count": len(tangled_df),
        "limit": args.limit,
        "started_at": started_at,
    }
    if args.plan is not None:
        run_identity.update(
            cells=args.plan,
            split_sha256=hashlib.sha256(LOCAL_TEST.read_bytes()).hexdigest(),
            ordered_test_shas=[json.loads(s) for s in tangled_df.shas],
            commit_renderer_sha256=hashlib.sha256(
                (repo_root / "RQ/main.py").read_bytes()
            ).hexdigest(),
        )
    with open(base_model_dir / "run_identity.json", "w") as f:
        json.dump(run_identity, f, indent=2)

    shot_abbrev_map = {"Zero-shot": "zs", "One-shot": "os", "Two-shot": "ts"}

    for shot_type, cw, include_message in product(
        SHOT_TYPES, args.context_windows, (True, False)
    ):
        if not selected(args.plan, cw, include_message):
            continue
        system_prompt: str = prompt.get_prompt_by_type(
            shot_type=shot_type, include_message=include_message
        )

        shot_abbrev: str = shot_abbrev_map.get(shot_type, "custom")
        msg_flag: str = "msg1" if include_message else "msg0"

        msg_dir: Path = base_model_dir / msg_flag
        msg_dir.mkdir(parents=True, exist_ok=True)

        file_name: str = f"{cw}_{shot_abbrev}.csv"
        csv_path: Path = msg_dir / file_name

        if not csv_path.exists():
            df = pd.DataFrame(columns=constant.DEFAULT_DF_COLUMNS)
            df.to_csv(csv_path, index=False)

        truncated_dataset: pd.DataFrame = rq_main.add_truncated_commits(
            tangled_df=tangled_df,
            context_window=cw,
            include_message=include_message,
        )

        if args.plan is not None and not truncated_dataset[["shas", "types"]].equals(
            tangled_df[["shas", "types"]]
        ):
            raise ValueError(f"rendering changed test rows at {csv_path}")
        measure_performance(
            model_name=args.model,
            truncated_dataset=truncated_dataset,
            system_prompt=system_prompt,
            csv_path=csv_path,
            context_len=cw,
            with_message=include_message,
            fail_fast=args.plan is not None,
        )

    if args.plan is not None:
        verify_selected(base_model_dir, args.plan, seal=True)


if __name__ == "__main__":
    main()
