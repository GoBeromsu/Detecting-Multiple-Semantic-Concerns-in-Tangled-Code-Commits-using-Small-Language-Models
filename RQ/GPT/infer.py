import argparse
import hashlib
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
CONTEXT_WINDOWS = [12288, 8192, 4096, 2048, 1024]
SHOT_TYPES = ["Zero-shot"]
MAX_TOKENS = 16384
TEMPERATURE = 0.3


def renderer_sha256() -> str:
    """Hash of the shared commit renderer, matching the SLM run identity."""
    return hashlib.sha256(Path(rq_main.__file__).read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GPT inference sweep.")
    parser.add_argument("--model", type=str, default=MODEL_NAME)
    parser.add_argument("--dataset-repo", type=str, default=DATASET_REPO_ID)
    parser.add_argument("--dataset-revision", type=str, default=DATASET_REVISION)
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--seed", type=int, default=42, help="Base seed added to the zero-based test row index")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--paper", action="store_true", help="Run all message-on budgets and only 12288 without a message")
    selection.add_argument(
        "--context-windows",
        type=int,
        nargs="+",
        default=CONTEXT_WINDOWS,
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be between 0 and 2**63 - 1")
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
        actual_types: List[str] = json.loads(row.types)
        shas: List[str] = json.loads(row.shas)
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
    with open(base_model_dir / "run_identity.json", "w") as f:
        json.dump(run_identity, f, indent=2)

    shot_abbrev_map = {"Zero-shot": "zs", "One-shot": "os", "Two-shot": "ts"}

    for shot_type, cw, include_message in product(
        SHOT_TYPES, args.context_windows, (False, True)
    ):
        if args.paper and not include_message and cw != 12288:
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
