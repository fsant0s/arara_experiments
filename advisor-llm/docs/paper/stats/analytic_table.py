"""One row per recorded session (split, source, request, replica, advisor), offline and without provider calls.

Writes docs/paper/stats/sessions.csv and checks the invariants of the frozen analysis plan:
sessions per source and advisor, three replicas per request, and the robust correct totals
reported in the article.

    uv run python docs/paper/stats/analytic_table.py
"""

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from metrics.experiment_metrics import calculate_run_metrics  # noqa: E402

CAMPAIGNS = {
    ("test", "goodreads"): ("results/test_final/goodreads/episodes", "results/test_goodreads_d/runs"),
    ("test", "librarything"): ("results/test_final/librarything/episodes", "results/test_final/librarything/runs"),
    ("test", "suggestmeabook"): ("results/test_final/suggestmeabook/episodes", "results/test_final/suggestmeabook/runs"),
    ("development", "goodreads"): ("results/development_one_shot_f6f15508b/goodreads/episodes",
                                   "results/development_goodreads_d/runs"),
    ("development", "librarything"): ("results/development_one_shot_f6f15508b/librarything/episodes",
                                      "results/development_librarything_d/runs"),
    ("development", "suggestmeabook"): ("results/development_one_shot_f6f15508b/suggestmeabook/episodes",
                                        "results/development_suggestmeabook_d/runs"),
}
ADVISORS = {"LLM_ADVISOR_POLICY": "VERA", "FIXED_PRIORITY_POLICY": "Fixed", "UNIFORM_ACTION_POLICY": "Uniform",
            "ALWAYS_SILENT": "Silent", "HEURISTIC_ACTION_POLICY": "Heuristic"}
EXPECTED_TEST_ROBUST = {
    "goodreads": {"VERA": 39, "Fixed": 28, "Uniform": 18, "Silent": 14, "Heuristic": 3},
    "librarything": {"VERA": 42, "Fixed": 37, "Uniform": 23, "Silent": 18, "Heuristic": 2},
    "suggestmeabook": {"VERA": 47, "Fixed": 35, "Uniform": 32, "Silent": 21, "Heuristic": 0},
}
SEED = re.compile(r"_seed(\d+)_")
OUTPUT = Path(__file__).resolve().parent / "sessions.csv"


def episode_fields(episode):
    user = episode["user"]
    taste, k = user["latent_preferences"], user["choice_acceptance_k"]
    feasible = any(
        not book.get("advisor_constraint_violations")
        and sum((book.get("features") or {}).get(f) == v for f, v in taste.items()) > k
        for book in episode["initial_environment"]["books"])
    return {"request": episode["source"]["record_id"], "stratum": user["attention_stratum"],
            "attention_capacity": user["attention_budget"], "acceptance_reserve": k, "feasible": int(feasible)}


def run_fields(run):
    metrics = calculate_run_metrics(run)
    outcomes = metrics["model1_outcomes"]
    end = next(e["data"] for e in run["events"] if e["type"] == "SESSION_ENDED")
    actions = Counter(e["data"]["action"] for e in run["events"] if e["type"] == "ADVISOR_ACTION_SELECTED")
    return {
        "robust_correct": int(bool(outcomes["correct_completion_robust_only"])),
        "correct_total": int(bool(outcomes["correct_completion_total"])),
        "status": end["status"],
        "end_reason": end.get("abandonment_reason") or "",
        "selection_count": outcomes["selection_count"],
        "forced_selection_count": outcomes["forced_selection_count"],
        "first_selection_step": metrics["first_selection_step"],
        "time_to_choice_steps": metrics["time_to_choice_steps"],
        "reader_steps": metrics["user_decision_steps"],
        "total_attention": run["final_state"]["cognitive_units"],
        "intervention_attention": metrics["advisor_interaction_effort_units"],
        "decision_points": metrics["advisor_selection_count"],
        "elicitations": actions["PREFERENCE_ELICITATION"],
        "guided_reviews": actions["GUIDED_REVIEW"],
        "endorsements": actions["ENDORSE_BOOK"],
        "non_interventions": actions["STAY_SILENT"],
        "questions": metrics["preference_question_count"],
        "books_read": metrics["semantic_books_processed"],
    }


def main():
    rows = []
    for (split, source), (episodes_dir, runs_dir) in CAMPAIGNS.items():
        for path in sorted((ROOT / episodes_dir).glob("*.json")):
            base = {"split": split, "source": source, "seed": int(SEED.search(path.name).group(1)),
                    **episode_fields(json.loads(path.read_text(encoding="utf-8")))}
            for code, name in ADVISORS.items():
                run = json.loads((ROOT / runs_dir / code / path.name).read_text(encoding="utf-8"))
                rows.append({**base, "advisor": name, **run_fields(run)})
    problems = []
    cells = Counter((r["split"], r["source"], r["advisor"]) for r in rows)
    for (split, source, advisor), n in cells.items():
        if n != (90 if split == "test" else 30):
            problems.append(f"{split} {source} {advisor}: {n} sessions")
    replicas = Counter((r["split"], r["source"], r["advisor"], r["request"]) for r in rows)
    problems += [f"{key}: {n} replicas" for key, n in replicas.items() if n != 3]
    for source, expected in EXPECTED_TEST_ROBUST.items():
        for advisor, total in expected.items():
            got = sum(r["robust_correct"] for r in rows
                      if r["split"] == "test" and r["source"] == source and r["advisor"] == advisor)
            if got != total:
                problems.append(f"test {source} {advisor}: robust correct {got}, expected {total}")
    if problems:
        raise ValueError("analytic-table invariants failed: " + "; ".join(problems))
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"invariants OK; {len(rows)} sessions written to {OUTPUT.relative_to(ROOT)}")
    mismatched = sum(r["intervention_attention"] != r["elicitations"] + r["guided_reviews"] + r["endorsements"]
                     for r in rows)
    print("sessions whose intervention attention differs from the number of interventions:", mismatched)

    ends = defaultdict(Counter)
    for r in rows:
        if r["split"] == "test":
            ends[r["advisor"]][(r["status"], r["end_reason"], r["robust_correct"], r["selection_count"] > 0,
                                r["forced_selection_count"] > 0)] += 1
    print("\ntest endings (status, reason, robust correct, chose, forced) per advisor:")
    for advisor, counter in ends.items():
        print(" ", advisor, dict(counter.most_common()))
    successes = [r for r in rows if r["robust_correct"]]
    print("\nsuccessful sessions with a missing first selection step:",
          sum(r["first_selection_step"] is None for r in successes),
          "| max first selection step:", max(r["first_selection_step"] for r in successes),
          "| first step == time to choice:",
          sum(r["first_selection_step"] == r["time_to_choice_steps"] for r in successes), "of", len(successes))


if __name__ == "__main__":
    main()
