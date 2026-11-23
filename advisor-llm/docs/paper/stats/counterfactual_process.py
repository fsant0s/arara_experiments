"""Request-level inference for ablation, sensitivity and process measures (offline, no provider calls).

Reads the simulation outputs in results/offline_replay and docs/paper/stats/sessions.csv, and writes
docs/paper/stats/results_numbers.json with the numbers behind Tables 1-2 and Figures 1-4.
Counterfactual p-values are exploratory and unadjusted (Section 4.7).

    uv run python docs/paper/stats/counterfactual_process.py
"""

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from clustered_tests import boot_ci, perm_p

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SOURCES = ("goodreads", "librarything", "suggestmeabook")
ADVISORS = {"LLM_ADVISOR_POLICY": "VERA", "FIXED_PRIORITY_POLICY": "Fixed", "UNIFORM_ACTION_POLICY": "Uniform",
            "ALWAYS_SILENT": "Silent", "HEURISTIC_ACTION_POLICY": "Heuristic"}
ORDER = ("VERA", "Fixed", "Uniform", "Silent", "Heuristic")
VARIANTS = ("without PREFERENCE_ELICITATION", "without GUIDED_REVIEW", "without ENDORSE_BOOK",
            "only PREFERENCE_ELICITATION", "only GUIDED_REVIEW", "only ENDORSE_BOOK")
A_ROW = ("3|3", "4|3", "5|3", "6|3", "8|3", "None|3")
B_ROW = ("6|2", "6|3", "6|4", "6|5", "6|None")
BASE = "6|3"
MEASURES = ("reader_steps", "total_attention", "intervention_attention", "questions", "books_read")
REQUEST = re.compile(r"^episode_(?P<request>[0-9a-f]+)_seed")
HORIZON = 45


def replay(source, kind):
    """Per setting and advisor: {request: [robust per replica]}, plus VERA sessions off the recording."""
    data = json.loads((ROOT / "results/offline_replay" / f"{source}_test_{kind}.json").read_text(encoding="utf-8"))
    robust = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    off = Counter()
    ends = defaultdict(Counter)
    for job in data["results"]:
        request = REQUEST.match(Path(job["episode"]).name)["request"]
        advisor = ADVISORS[job["arm"]]
        robust[job["label"]][advisor][request].append(int(job["robust"]))
        if advisor == "VERA" and job["rubric_decisions"]:
            off[job["label"]] += 1
        ends[(job["label"], advisor)][job["end"]] += 1
    return robust, off, ends


def contrast(first, second):
    """Request-level differences first - second, with total, 95% CI and exploratory p."""
    if set(first) != set(second):
        raise ValueError(f"unpaired requests: {sorted(set(first) ^ set(second))}")
    if any(len(first[r]) != 3 or len(second[r]) != 3 for r in first):
        raise ValueError("expected three replicas per request in both conditions")
    diffs = [sum(first[r]) - sum(second[r]) for r in sorted(first)]
    lo, hi = boot_ci(diffs)
    return {"difference": sum(diffs), "ci95": [lo, hi], "p_exploratory": perm_p(diffs), "requests": len(diffs)}


def mean_ci(values, reps=20000, seed=42):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return [means[int(0.025 * reps)], means[int(0.975 * reps) - 1]]


def process(rows):
    """Per-request means of each measure, their mean over requests, and VERA - Fixed paired differences."""
    per_request = defaultdict(list)
    for row in rows:
        per_request[(row["advisor"], row["source"], row["request"])].append(row)
    requests = sorted({(row["source"], row["request"]) for row in rows})
    if any(len(per_request[(a, *q)]) != 3 for a in ORDER for q in requests):
        raise ValueError("expected three replicas per advisor and request")
    out = {}
    for measure in MEASURES:
        means = {a: [sum(float(r[measure]) for r in per_request[(a, *q)]) / 3 for q in requests] for a in ORDER}
        diffs = [v - f for v, f in zip(means["VERA"], means["Fixed"])]
        out[measure] = {"mean": {a: sum(m) / len(m) for a, m in means.items()},
                        "vera_minus_fixed": sum(diffs) / len(diffs), "ci95": mean_ci(diffs)}
    return out


def cumulative(rows):
    """F_a(t): share of sessions with a robust correct choice whose first selection is at step <= t."""
    curves = {}
    for advisor in ORDER:
        sessions = [r for r in rows if r["advisor"] == advisor]
        steps = [int(r["first_selection_step"]) for r in sessions if r["robust_correct"] == "1"]
        curves[advisor] = [sum(s <= t for s in steps) / len(sessions) for t in range(HORIZON + 1)]
    return curves


def main():
    sessions = list(csv.DictReader((HERE / "sessions.csv").open(encoding="utf-8")))
    test = [r for r in sessions if r["split"] == "test"]
    numbers = {"sources": {}, "pooled": {}}
    pooled_ablation, pooled_sensitivity = defaultdict(dict), defaultdict(dict)
    for source in SOURCES:
        rows = [r for r in test if r["source"] == source]
        ablation, ablation_off, _ = replay(source, "ablation")
        sensitivity, sensitivity_off, ends = replay(source, "sensitivity")
        full = ablation["all actions"]["VERA"]
        result = {
            "robust_by_stratum": {s: {a: sum(int(r["robust_correct"]) for r in rows
                                             if r["advisor"] == a and r["stratum"] == s) for a in ORDER}
                                  for s in ("T1", "T2", "T3")},
            "feasible": sum(int(r["feasible"]) for r in rows if r["advisor"] == "VERA"),
            "correct_total": {a: sum(int(r["correct_total"]) for r in rows if r["advisor"] == a) for a in ORDER},
            "cumulative": cumulative(rows),
            "process": process(rows),
            "ablation": {v: {**contrast(ablation[v]["VERA"], full), "off_recording": ablation_off[v],
                             "robust": sum(map(sum, ablation[v]["VERA"].values()))} for v in VARIANTS},
            "ablation_reference_fixed": contrast(sensitivity[BASE]["Fixed"], sensitivity[BASE]["VERA"]),
            "sensitivity": {s: {**contrast(sensitivity[s]["VERA"], sensitivity[s]["Fixed"]),
                                "off_recording": sensitivity_off[s],
                                "robust": {a: sum(map(sum, sensitivity[s][a].values())) for a in ORDER}}
                            for s in dict.fromkeys(A_ROW + B_ROW)},
            "question_limit_endings": {s: {a: ends[(s, a)]["USER_QUESTION_FATIGUE"] for a in ("VERA", "Fixed")}
                                       for s in ("3|3", "6|3")},
        }
        numbers["sources"][source] = result
        for v in VARIANTS:
            pooled_ablation[v].update({f"{source}:{q}": x for q, x in ablation[v]["VERA"].items()})
        pooled_ablation["all actions"].update({f"{source}:{q}": x for q, x in full.items()})
        for s in dict.fromkeys(A_ROW + B_ROW):
            for a in ("VERA", "Fixed"):
                pooled_sensitivity[(s, a)].update({f"{source}:{q}": x for q, x in sensitivity[s][a].items()})
    numbers["pooled"]["process"] = process(test)
    numbers["pooled"]["ablation"] = {v: contrast(pooled_ablation[v], pooled_ablation["all actions"]) for v in VARIANTS}
    numbers["pooled"]["sensitivity"] = {s: contrast(pooled_sensitivity[(s, "VERA")], pooled_sensitivity[(s, "Fixed")])
                                        for s in dict.fromkeys(A_ROW + B_ROW)}
    (HERE / "results_numbers.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8")

    for source, r in numbers["sources"].items():
        print(f"\n== {source} ==")
        print("ablation (variant - full VERA):",
              {v.replace("PREFERENCE_ELICITATION", "ELICIT").replace("GUIDED_REVIEW", "GUIDE").replace("ENDORSE_BOOK", "ENDORSE"):
               (x["difference"], x["ci95"], round(x["p_exploratory"], 3), x["off_recording"]) for v, x in r["ablation"].items()})
        print("reference Fixed - VERA:", (r["ablation_reference_fixed"]["difference"], r["ablation_reference_fixed"]["ci95"]))
        print("sensitivity VERA - Fixed:", {s: (x["difference"], x["ci95"], round(x["p_exploratory"], 3), x["off_recording"])
                                            for s, x in r["sensitivity"].items()})
        print("process VERA vs Fixed:", {m: (round(x["mean"]["VERA"], 2), round(x["mean"]["Fixed"], 2),
                                             round(x["vera_minus_fixed"], 2), [round(c, 2) for c in x["ci95"]])
                                         for m, x in r["process"].items()})
        print("question-limit endings (VERA, Fixed):", r["question_limit_endings"])
        print("correct incl. forced:", r["correct_total"], "| feasible:", r["feasible"],
              "| curve plateau VERA:", round(r["cumulative"]["VERA"][-1] * 90))
    print("\n== pooled ==")
    print("ablation:", {v: (x["difference"], x["ci95"]) for v, x in numbers["pooled"]["ablation"].items()})
    print("sensitivity:", {s: (x["difference"], x["ci95"], round(x["p_exploratory"], 4))
                           for s, x in numbers["pooled"]["sensitivity"].items()})
    print("process:", {m: (round(x["mean"]["VERA"], 2), round(x["mean"]["Fixed"], 2), round(x["vera_minus_fixed"], 2),
                           [round(c, 2) for c in x["ci95"]]) for m, x in numbers["pooled"]["process"].items()})


if __name__ == "__main__":
    main()
