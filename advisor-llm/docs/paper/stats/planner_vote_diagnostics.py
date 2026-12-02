"""Count VERA planner votes in the recorded test runs, without provider calls.

    uv run python docs/paper/stats/planner_vote_diagnostics.py
"""

import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RUN_DIRS = {
    "Goodreads": "results/test_goodreads_d/runs/LLM_ADVISOR_POLICY",
    "LibraryThing": "results/test_final/librarything/runs/LLM_ADVISOR_POLICY",
    "r/suggestmeabook": "results/test_final/suggestmeabook/runs/LLM_ADVISOR_POLICY",
}


def count_votes(directory):
    paths = sorted((ROOT / directory).glob("*.json"))
    if len(paths) != 90:
        raise ValueError(f"Expected 90 test runs in {directory}; found {len(paths)}")
    counts = Counter()
    for path in paths:
        run = json.loads(path.read_text(encoding="utf-8"))
        for event in run["events"]:
            if event["type"] != "ADVISOR_ACTION_SELECTED":
                continue
            vote = event["data"]["selection"]["planner_vote"]
            counts["decisions"] += 1
            counts["third"] += vote["sample_count"] == 3
            counts["invalid"] += vote["valid_sample_count"] < vote["sample_count"]
            first = next(
                (row for row in vote["selections"] if 1 in row["sample_numbers"]),
                None,
            )
            if first is not None:
                initial_choice = (first["action"], first["feature_id"], first["book_id"])
                final_choice = (
                    vote["winning_action"], vote["winning_feature_id"],
                    vote["winning_book_id"],
                )
                counts["changed_from_first"] += initial_choice != final_choice
    counts["agreement"] = counts["decisions"] - counts["third"]
    return counts


def main():
    pooled = Counter()
    for source, directory in RUN_DIRS.items():
        counts = count_votes(directory)
        pooled.update(counts)
        print(f"{source}: {dict(counts)}")
    print(f"Pooled: {dict(pooled)}")


if __name__ == "__main__":
    main()
