#!/usr/bin/env python3
"""Run selected analyses or figures from saved predictions."""

import argparse
import subprocess
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from RQ.analysis import CONFIG, PROJECT_ROOT, STAGES, csv_path


def efficiency_inputs(script: str) -> list[str]:
    if script == "efficiency_commit_message":
        return [str(csv_path("QwenFT", msg)) for msg in (0, 1)]
    if script == "efficiency_concern_count":
        return [str(csv_path("QwenFT"))]
    model = CONFIG["models"]["QwenFT"]
    return [str(Path(model["base_path"]) / model["aggregated_csv"])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Run all four research questions")
    parser.add_argument("--rq", nargs="+", type=int, choices=range(1, 5))
    parser.add_argument("--stage", choices=STAGES, default="both")
    parser.add_argument("--only", metavar="MODULE", help="Run a single name from --list")
    parser.add_argument("--list", action="store_true", help="List the selected modules without running them")
    args = parser.parse_args()
    if not (args.all or args.rq or args.only or args.list):
        parser.error("specify --all, --rq, --only or --list")

    count = 0
    failed = False
    questions = range(1, 5) if args.all or not args.rq else args.rq
    for number in questions:
        rq = CONFIG[f"rq{number}"]
        for name, stage in rq["scripts"].items():
            if args.only and args.only != name:
                continue
            if args.stage != "both" and stage not in ("both", args.stage):
                continue
            count += 1
            print(f"RQ{number} · {rq['name']} · {name} ({stage})", flush=True)
            if args.list:
                continue
            cmd = [sys.executable, "-m", f"RQ.analysis.RQ{number}.{name}"]
            if number == 4:
                cmd.extend(efficiency_inputs(name))
            if stage == "both":
                cmd.extend(["--stage", args.stage])
            result = subprocess.run(cmd, cwd=PROJECT_ROOT)
            print(f"  [{'FAILED' if result.returncode else 'SUCCESS'}] {name}", flush=True)
            failed |= result.returncode != 0
    if not count:
        parser.error("no matching module for these options (see --list)")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
