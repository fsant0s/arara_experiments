"""Write offline outcome diagnostics for one completed paired campaign."""

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from experiment import load_episode, load_run
from experiment.tuning import (
    load_verified_parent_episodes,
    load_verified_run_inventory,
)
from metrics.development_diagnostics import calculate_development_diagnostics


def _runs_by_policy(runs_dir):
    if not Path(runs_dir).is_dir():
        raise ValueError("output directory contains no policy run directories")
    runs = {
        policy_dir.name: [load_run(path) for path in sorted(policy_dir.glob("*.json"))]
        for policy_dir in sorted(Path(runs_dir).iterdir())
        if policy_dir.is_dir()
    }
    if not runs:
        raise ValueError("output directory contains no policy run directories")
    return runs


def load_campaign(output_dir, tuning_parent_dir=None):
    output_dir = Path(output_dir)
    status_path = output_dir / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    tuning_context = status.get("tuning")
    if tuning_context is not None:
        parent_dir = (
            Path(tuning_parent_dir)
            if tuning_parent_dir is not None
            else Path(tuning_context["parent_output_dir"])
        )
        parent = load_verified_parent_episodes(
            parent_dir, tuning_context=tuning_context
        )
        child_inventory = load_verified_run_inventory(
            output_dir, label="cycle", tuning_context=tuning_context
        )
        tuning_runs = _runs_by_policy(output_dir / "runs")
        if set(tuning_runs) != {"LLM_ADVISOR_POLICY"}:
            raise ValueError("Advisor-only tuning output must contain only LLM_ADVISOR_POLICY")
        if set(run["condition"] for run in child_inventory["runs"].values()) != {
            "LLM_ADVISOR_POLICY"
        }:
            raise ValueError("Advisor-only tuning inventory contains a non-LLM run")
        load_verified_run_inventory(parent_dir, label="parent")
        parent_runs = _runs_by_policy(Path(parent_dir) / "runs")
        parent_runs["LLM_ADVISOR_POLICY"] = tuning_runs["LLM_ADVISOR_POLICY"]
        return calculate_development_diagnostics(parent_runs, parent["episodes"])
    if tuning_parent_dir is not None:
        raise ValueError("--tuning-parent-dir requires an Advisor-only tuning output")
    episodes_dir = Path(output_dir) / "episodes"
    runs_dir = Path(output_dir) / "runs"
    episodes = {
        episode["episode_id"]: episode
        for path in sorted(episodes_dir.glob("*.json"))
        for episode in [load_episode(path)]
    }
    if not episodes:
        raise ValueError("output directory contains no serialized episodes")
    runs_by_policy = _runs_by_policy(runs_dir)
    return calculate_development_diagnostics(runs_by_policy, episodes)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--tuning-parent-dir",
        type=Path,
        help="Optional explicit parent for an Advisor-only tuning output.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = load_campaign(args.output_dir, args.tuning_parent_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
