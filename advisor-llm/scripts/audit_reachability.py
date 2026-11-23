"""Produce an offline reachability report from frozen episodes and runs."""

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from experiment import load_episode, load_run
from metrics import calculate_reachability_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes-dir", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    episodes = {
        episode["episode_id"]: episode
        for path in sorted(args.episodes_dir.glob("*.json"))
        for episode in [load_episode(path)]
    }
    if not episodes:
        raise ValueError("--episodes-dir contains no serialized episodes")

    reports = {}
    for policy_dir in sorted(path for path in args.runs_dir.iterdir() if path.is_dir()):
        runs = [load_run(path) for path in sorted(policy_dir.glob("*.json"))]
        reports[policy_dir.name] = calculate_reachability_metrics(runs, episodes)
    if not reports:
        raise ValueError("--runs-dir contains no policy directories")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(reports, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
