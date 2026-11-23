"""Exploratory decomposition of VERA - Fixed by history availability and first-candidate class (offline).

A session is "first correct" when the first active book in the initial queue is correct for that Reader
realization, "correct later" when only a later book is correct, and "infeasible" otherwise. Counts are
descriptive; no test is run (Discussion, cross-community variation).

    uv run python docs/paper/stats/community_decomposition.py
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from recommender_identity import exposure_order  # noqa: E402

EPISODES = {"goodreads": "results/test_final/goodreads/episodes",
            "librarything": "results/test_final/librarything/episodes",
            "suggestmeabook": "results/test_final/suggestmeabook/episodes"}


def session_classes():
    classes = {}
    for source, directory in EPISODES.items():
        for path in sorted((ROOT / directory).glob("*.json")):
            episode = json.loads(path.read_text(encoding="utf-8"))
            user = episode["user"]
            taste, k = user["latent_preferences"], user["choice_acceptance_k"]

            def correct(book):
                return sum((book.get("features") or {}).get(f) == v for f, v in taste.items()) > k

            books = sorted((b for b in episode["initial_environment"]["books"]
                            if not b.get("advisor_constraint_violations")),
                           key=lambda b: min(exposure_order(x) for x in b["exposures"]))
            first = ("infeasible" if not any(map(correct, books))
                     else "first correct" if correct(books[0]) else "correct later")
            seed = path.name.split("_seed")[1].split("_")[0]
            classes[(source, episode["source"]["record_id"], seed)] = {
                "first candidate": first,
                "history": "with history" if user.get("eligible_prior_history") else "without history",
            }
    return classes


def main():
    rows = [r for r in csv.DictReader((Path(__file__).parent / "sessions.csv").open(encoding="utf-8"))
            if r["split"] == "test"]
    robust = {(r["source"], r["request"], r["seed"], r["advisor"]): int(r["robust_correct"]) for r in rows}
    classes = session_classes()
    for dimension in ("history", "first candidate"):
        print(f"\nVERA - Fixed by {dimension}:")
        for source in EPISODES:
            cells = defaultdict(lambda: [0, 0, 0])
            for (s, request, seed), labels in classes.items():
                if s == source:
                    cell = cells[labels[dimension]]
                    cell[0] += 1
                    cell[1] += robust[(s, request, seed, "VERA")]
                    cell[2] += robust[(s, request, seed, "Fixed")]
            print(f"  {source}:", "; ".join(f"{group} n={n} VERA {v} Fixed {f} ({v - f:+d})"
                                         for group, (n, v, f) in sorted(cells.items())))


if __name__ == "__main__":
    main()
