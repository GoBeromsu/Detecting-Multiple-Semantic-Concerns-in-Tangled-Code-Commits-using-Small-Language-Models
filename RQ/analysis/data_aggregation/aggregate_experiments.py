#!/usr/bin/env python3
"""Concatenate scored rows in budget and run order, keeping each run's seed."""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"


def run_folders(model: Path) -> list[Path]:
    folders = [p for p in model.iterdir() if p.is_dir() and p.name != "avg_result"]
    seeded = [p for p in folders if p.name.startswith("seed_")]
    # Historical sweeps have timestamp folders. Never pool them with named seeds.
    return sorted(seeded, key=lambda p: int(p.name.removeprefix("seed_"))) if seeded else sorted(folders)


def read_run(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    run = path.parents[1].name
    if run.startswith("seed_"):
        data["seed"] = int(run.removeprefix("seed_"))
    return data


def process_model(model_name: str, aggregated_basename: str | None = None) -> None:
    model = RESULTS_DIR / model_name
    runs = run_folders(model)
    prefix = model_name.split("-")[0].split(" ")[0].lower()
    basename = aggregated_basename or f"{prefix}_aggregated"

    for message in ("msg0", "msg1"):
        files = defaultdict(list)
        for run in runs:
            for path in (run / message).glob("*_*.csv"):
                budget = path.name.partition("_")[0]
                if budget.isdigit() and int(budget) > 0:
                    files[int(budget)].append(path)
        if not files:
            print(f"No CSV files found for {model_name}/{message}")
            continue

        out = model / "avg_result" / message
        out.mkdir(parents=True, exist_ok=True)
        tables = []
        for budget, paths in sorted(files.items()):
            rows = pd.concat([read_run(p) for p in paths], ignore_index=True)
            rows.to_csv(out / f"{budget}_zs.csv", index=False)
            tables.append(rows)
            print(f"{model_name}/{message}/{budget} · {len(rows)} rows from {len(paths)} files")
        pd.concat(tables, ignore_index=True).to_csv(out / f"{basename}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="all", help="Folder under results/ (default: all models)")
    parser.add_argument("--aggregated-basename", help="Override the combined CSV basename")
    args = parser.parse_args()
    models = [args.model]
    if args.model == "all":
        models = sorted(
            d.name for d in RESULTS_DIR.iterdir()
            if d.is_dir() and d.name != "analysis" and not d.name.startswith(".")
        )
    for model in models:
        try:
            process_model(model, args.aggregated_basename)
        except Exception as error:
            print(f"Error processing {model}: {error}")


if __name__ == "__main__":
    main()
