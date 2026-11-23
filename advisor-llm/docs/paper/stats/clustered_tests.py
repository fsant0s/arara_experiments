"""Request-level paired comparisons of VERA against each comparison advisor (offline, no provider calls).

For every request, the difference is the number of its replicas in which VERA reaches a robust
correct choice minus the number in which the comparison advisor does. Tests and intervals:
- exact two-sided paired permutation test: sign flips of the per-request differences, sum statistic;
- Holm adjustment over the four pooled comparisons, as a separate family in each panel;
- 95% percentile intervals from 20,000 request-level bootstrap resamples, seed 42.
Inference is computed for test only; development is descriptive (totals and differences).
Panels: full (confirmatory) and agreement (requests whose request-derived context was valid and
approved by the human reviewer). An episode is feasible when its active candidate list contains a
book that violates no explicit constraint and matches the latent taste on more than K features.

    uv run python docs/paper/stats/clustered_tests.py
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from metrics.experiment_metrics import calculate_run_metrics  # noqa: E402

CAMPAIGNS = {
    ("goodreads", "test"): ("results/test_final/goodreads/episodes", "results/test_goodreads_d/runs"),
    ("librarything", "test"): ("results/test_final/librarything/episodes", "results/test_final/librarything/runs"),
    ("suggestmeabook", "test"): ("results/test_final/suggestmeabook/episodes", "results/test_final/suggestmeabook/runs"),
    ("goodreads", "development"): ("results/development_one_shot_f6f15508b/goodreads/episodes",
                                   "results/development_goodreads_d/runs"),
    ("librarything", "development"): ("results/development_one_shot_f6f15508b/librarything/episodes",
                                      "results/development_librarything_d/runs"),
    ("suggestmeabook", "development"): ("results/development_one_shot_f6f15508b/suggestmeabook/episodes",
                                        "results/development_suggestmeabook_d/runs"),
}
SOURCES = ("goodreads", "librarything", "suggestmeabook")
VERA = "LLM_ADVISOR_POLICY"
OTHERS = ("FIXED_PRIORITY_POLICY", "UNIFORM_ACTION_POLICY", "ALWAYS_SILENT", "HEURISTIC_ACTION_POLICY")
NAMES = {VERA: "VERA", "FIXED_PRIORITY_POLICY": "Fixed", "UNIFORM_ACTION_POLICY": "Uniform",
         "ALWAYS_SILENT": "Silent", "HEURISTIC_ACTION_POLICY": "Heuristic"}


def perm_p(diffs):
    """Exact two-sided p for the sum of per-request differences under random sign flips."""
    mags = [abs(d) for d in diffs if d]
    dist = {0: 1}
    for m in mags:
        nxt = defaultdict(int)
        for s, c in dist.items():
            nxt[s + m] += c
            nxt[s - m] += c
        dist = nxt
    observed = abs(sum(diffs))
    return sum(c for s, c in dist.items() if abs(s) >= observed) / 2 ** len(mags)


def holm(pvalues):
    """Holm step-down adjusted p-values for one family of tests."""
    adjusted, running = {}, 0.0
    order = sorted(pvalues, key=pvalues.get)
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def boot_ci(diffs, reps=20000, seed=42):
    """95% percentile interval of the summed difference, resampling requests."""
    rng = random.Random(seed)
    n = len(diffs)
    stats = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(reps))
    return stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]


def load(episodes_dir, runs_dir):
    """One row per session: request, feasibility and robust correct choice of every advisor."""
    rows = []
    for path in sorted((ROOT / episodes_dir).glob("*.json")):
        episode = json.loads(path.read_text(encoding="utf-8"))
        taste, k = episode["user"]["latent_preferences"], episode["user"]["choice_acceptance_k"]
        feasible = any(
            not book.get("advisor_constraint_violations")
            and sum((book.get("features") or {}).get(f) == v for f, v in taste.items()) > k
            for book in episode["initial_environment"]["books"])
        robust = {}
        for arm in (VERA, *OTHERS):
            run = json.loads((ROOT / runs_dir / arm / path.name).read_text(encoding="utf-8"))
            robust[arm] = int(calculate_run_metrics(run)["model1_outcomes"]["correct_completion_robust_only"])
        rows.append({"request": episode["source"]["record_id"], "feasible": feasible, "robust": robust})
    summary = json.loads(((ROOT / episodes_dir).parent / "summary.json").read_text(encoding="utf-8"))
    return rows, set(summary["reporting_panels"]["human_agreement"]["record_ids"])


def differences(rows, arm):
    by_request = defaultdict(int)
    for row in rows:
        by_request[row["request"]] += row["robust"][VERA] - row["robust"][arm]
    return list(by_request.values())


def main():
    data = {key: load(*paths) for key, paths in CAMPAIGNS.items()}
    for split in ("test", "development"):
        inferential = split == "test"
        for panel in ("full", "agreement"):
            print(f"\n== {split}, {panel} panel{'' if inferential else ', descriptive'} ==")
            pooled = {arm: [] for arm in OTHERS}
            for source in SOURCES:
                rows, agreement = data[(source, split)]
                if panel == "agreement":
                    rows = [row for row in rows if row["request"] in agreement]
                totals = ", ".join(f"{NAMES[arm]} {sum(r['robust'][arm] for r in rows)}" for arm in (VERA, *OTHERS))
                print(f"{source}: {len({r['request'] for r in rows})} requests, {len(rows)} sessions, "
                      f"{sum(r['feasible'] for r in rows)} feasible | robust correct: {totals}")
                for arm in OTHERS:
                    diffs = differences(rows, arm)
                    pooled[arm] += diffs
                    line = f"  VERA vs {NAMES[arm]:9s} diff {sum(diffs):+4d}"
                    if inferential:
                        lo, hi = boot_ci(diffs)
                        line += f" | p {perm_p(diffs):.4f} (unadjusted) | 95% CI [{lo:+d}, {hi:+d}]"
                    print(line)
            raw = {arm: perm_p(diffs) for arm, diffs in pooled.items()} if inferential else {}
            adjusted = holm(raw) if inferential else {}
            for arm, diffs in pooled.items():
                line = f"POOLED VERA vs {NAMES[arm]:9s} diff {sum(diffs):+4d} over {len(diffs)} requests"
                if inferential:
                    lo, hi = boot_ci(diffs)
                    line += f" | p {raw[arm]:.5f} | Holm p {adjusted[arm]:.5f} | 95% CI [{lo:+d}, {hi:+d}]"
                print(line)


if __name__ == "__main__":
    main()
