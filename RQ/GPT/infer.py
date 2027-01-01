import argparse
import hashlib
import os
import sys
import json
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
import time
from datetime import datetime, timezone

sys.path.append(str(Path(__file__).resolve().parents[2]))

import utils.prompt as prompt
import utils.llms as llms
import utils.eval as eval_utils
import RQ.main as rq_main
from RQ.conditions import CONTEXT_SWEEP, FULL, PAPER, SweepArguments, add_sweep_arguments, show_plan
from utils.llms import constant
from datasets import load_dataset

MODEL_NAME = constant.DEFAULT_OPENAI_MODEL
DATASET_REPO_ID = (
    "Berom0227/Detecting-Semantic-Concerns-in-Tangled-Code-Changes-Using-SLMs"
)
DATASET_REVISION: str | None = None
RESULTS_DIR = "results/gpt"

# Inference constants
CONTEXT_WINDOWS = CONTEXT_SWEEP
SHOT_TYPES = ["Zero-shot"]
MAX_TOKENS = constant.DEFAULT_MAX_TOKENS
TEMPERATURE = constant.DEFAULT_TEMPERATURE


def renderer_sha256() -> str:
    """Hash of the shared commit renderer, matching the SLM run identity."""
    return hashlib.sha256(Path(rq_main.__file__).read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GPT inference sweep.")
    parser.add_argument("--model", type=str, default=MODEL_NAME)
    parser.add_argument("--dataset-repo", type=str, default=DATASET_REPO_ID)
    parser.add_argument("--dataset-revision", type=str, default=DATASET_REVISION)
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    add_sweep_arguments(parser)
    parser.add_argument("--context-windows", type=int, nargs="+", help="Legacy sweep of both message settings")
    args = parser.parse_args(namespace=SweepArguments())
    selected = args.select(parser)
    if args.context_windows is not None:
        if args.paper or args.with_message or args.without_message:
            parser.error("--context-windows cannot be combined with another condition selection")
        args.conditions = tuple((msg, size) for size in args.context_windows for msg in (False, True))
    else:
        # GPT has always visited both message settings before moving to the next budget.
        args.conditions = tuple(sorted(selected, key=lambda pair: -pair[1]))
        args.context_windows = list(dict.fromkeys(size for _, size in args.conditions))
        args.paper = selected == PAPER
    return args


def measure_performance(
    model_name: str,
    truncated_dataset: pd.DataFrame,
    system_prompt: str,
    csv_path: Path,
    context_len: int,
    with_message: bool,
    seed: int,
) -> None:
    for row_index, row in enumerate(truncated_dataset.itertuples()):
        actual_types: list[str] = json.loads(row.types)
        shas: list[str] = json.loads(row.shas)
        try:
            start_time = time.perf_counter()
            predicted_types = llms.openai_api_call(
                api_key=os.getenv("OPENAI_API_KEY"),
                commit=row.truncated_commit,
                system_prompt=system_prompt,
                model=model_name,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                seed=seed + row_index,
            )
            inference_time = time.perf_counter() - start_time
        except Exception as error:
            raise RuntimeError(
                f"GPT request failed at row {row_index} ({type(error).__name__})"
            ) from None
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

    if args.dry_run:
        show_plan(args.model, args.seed, args.conditions, args.limit)
        return

    load_dotenv()
    repo_root: Path = Path(__file__).resolve().parents[2]
    run = f"seed_{args.seed}" if args.paper else datetime.now().strftime("%Y%m%d%H%M%S")
    base_model_dir = repo_root / args.results_dir / run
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

    run_identity = {
        **({"paper": True} if args.paper else {}),
        "model": args.model,
        "dataset_repo": args.dataset_repo,
        "dataset_revision": args.dataset_revision,
        "commit_renderer_sha256": renderer_sha256(),
        "context_windows": args.context_windows,
        "shot_types": SHOT_TYPES,
        "seed": args.seed,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "row_count": len(tangled_df),
        "limit": args.limit,
        "started_at": started_at,
    }
    if (args.with_message or args.without_message) and not args.paper and len(args.conditions) != len(FULL):
        run_identity["conditions"] = args.conditions
    with open(base_model_dir / "run_identity.json", "w") as f:
        json.dump(run_identity, f, indent=2)

    for include_message, cw in args.conditions:
        system_prompt = prompt.get_prompt_by_type(shot_type=SHOT_TYPES[0], include_message=include_message)
        csv_path = base_model_dir / f"msg{int(include_message)}" / f"{cw}_zs.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=constant.DEFAULT_DF_COLUMNS).to_csv(csv_path, index=False)

        truncated_dataset: pd.DataFrame = rq_main.add_truncated_commits(
            tangled_df=tangled_df,
            context_window=cw,
            include_message=include_message,
        )

        measure_performance(
            model_name=args.model,
            truncated_dataset=truncated_dataset,
            system_prompt=system_prompt,
            csv_path=csv_path,
            context_len=cw,
            with_message=include_message,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
