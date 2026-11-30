from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

LIBERO_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def split(args: argparse.Namespace) -> None:
    if not 1 <= args.task_count <= 10 or not (
        args.train_trials > 0 and args.eval_trials > 0 and args.train_trials + args.eval_trials <= 50
    ):
        raise ValueError("LIBERO has 10 tasks per suite and 50 initial states per task; both splits must be nonempty")
    args.output.mkdir(parents=True, exist_ok=False)
    for name, trials in (
        ("collect", range(args.train_trials)),
        ("heldout", range(args.train_trials, args.train_trials + args.eval_trials)),
    ):
        payload = {
            "env_class": "pear.envs.libero.env.LiberoEnv",
            "data_source": "suite",
            "env": {"suite": args.suites, "task_id": list(range(args.task_count)), "trial_id": list(trials)},
        }
        path = args.output / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"{path} ({len(args.suites) * args.task_count * len(trials)} initial states)")


def evaluation_rows(path: Path) -> dict[tuple[str, int, int], dict]:
    rows = {}
    with path.open() as file:
        for line in file:
            row = json.loads(line)["extra_fields"]["episode"]
            env = row["env"]
            key = (env["suite"], env["task_id"], env["trial_id"])
            if key in rows:
                raise ValueError(f"{path}: duplicate initial state {key}. Use N=1 for paired evaluation.")
            rows[key] = row
    if not rows:
        raise ValueError(f"{path}: no evaluated episodes")
    return rows


def compare(args: argparse.Namespace) -> None:
    baseline, trained = evaluation_rows(args.baseline), evaluation_rows(args.trained)
    if baseline.keys() != trained.keys():
        raise ValueError("Baseline and SFT evaluations must contain the same initial states")
    suites = sorted({key[0] for key in baseline})
    report = {}
    for suite in ["overall", *suites]:
        keys = [key for key in baseline if suite == "overall" or key[0] == suite]
        base_wins = sum(baseline[key]["success"] for key in keys)
        sft_wins = sum(trained[key]["success"] for key in keys)
        report[suite] = {
            "episodes": len(keys),
            "baseline_successes": base_wins,
            "sft_successes": sft_wins,
            "delta_percentage_points": round(100 * (sft_wins - base_wins) / len(keys), 2),
            "fail_to_success": sum(not baseline[key]["success"] and trained[key]["success"] for key in keys),
            "success_to_fail": sum(baseline[key]["success"] and not trained[key]["success"] for key in keys),
            "baseline_failure_reasons": dict(
                Counter(baseline[key].get("end_reason", "unknown") for key in keys if not baseline[key]["success"])
            ),
            "sft_failure_reasons": dict(
                Counter(trained[key].get("end_reason", "unknown") for key in keys if not trained[key]["success"])
            ),
        }
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and compare a held-out LIBERO SFT pilot.")
    commands = parser.add_subparsers(required=True)
    split_parser = commands.add_parser("split")
    split_parser.add_argument("--output", type=Path, required=True)
    split_parser.add_argument("--suites", nargs="+", choices=LIBERO_SUITES, default=list(LIBERO_SUITES[:2]))
    split_parser.add_argument("--task-count", type=int, default=2)
    split_parser.add_argument("--train-trials", type=int, default=4)
    split_parser.add_argument("--eval-trials", type=int, default=3)
    split_parser.set_defaults(run=split)
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("--baseline", type=Path, required=True)
    compare_parser.add_argument("--trained", type=Path, required=True)
    compare_parser.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
