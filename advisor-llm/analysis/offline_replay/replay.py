"""Offline replay of a recorded campaign: validation, action ablation and A/B sensitivity.

No provider is called. The environment and the four baselines are re-executed
with the current code. For LLM_ADVISOR_POLICY the recorded decision is repeated
while the public decision state matches the recording and the recorded action is
still available. From the first divergence on, the public decision rubric of the
Planner prompt decides, implemented in code; Guide uses the environment order and
the feature rule of the Guide specialist prompt.

Each command reads one split of one source: the frozen episodes and the runs of
the campaign (one subdirectory per arm).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import comb
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

ARMS = (
    "LLM_ADVISOR_POLICY",
    "FIXED_PRIORITY_POLICY",
    "UNIFORM_ACTION_POLICY",
    "ALWAYS_SILENT",
    "HEURISTIC_ACTION_POLICY",
)
BASELINES = ARMS[1:]
ABLATIONS = {
    "all actions": (),
    "without PREFERENCE_ELICITATION": ("PREFERENCE_ELICITATION",),
    "without GUIDED_REVIEW": ("GUIDED_REVIEW",),
    "without ENDORSE_BOOK": ("ENDORSE_BOOK",),
    "only PREFERENCE_ELICITATION": ("GUIDED_REVIEW", "ENDORSE_BOOK"),
    "only GUIDED_REVIEW": ("PREFERENCE_ELICITATION", "ENDORSE_BOOK"),
    "only ENDORSE_BOOK": ("PREFERENCE_ELICITATION", "GUIDED_REVIEW"),
}
# Around the base scenario (A=6, B=3): smaller values, the earlier scenario
# (A=8, B=5) and no limit (None).
A_VALUES = (3, 4, 5, 6, 8, None)
B_VALUES = (2, 3, 4, 5, None)


def _blocked_llm_client(*args, **kwargs):
    raise RuntimeError("offline replay must not call a provider")


def _block_live_calls():
    """Replace create_llm_client in every loaded module; later imports bind the blocked one."""
    import llm_client
    import experiment.runner  # noqa: F401  (loads every module that may call a provider)

    original = llm_client.create_llm_client
    if original is _blocked_llm_client:
        return
    for module in list(sys.modules.values()):
        if getattr(module, "create_llm_client", None) is original:
            module.create_llm_client = _blocked_llm_client


def _allowed(context, action, parameter):
    card = next((c for c in context.get("action_cards", []) if c.get("action") == action), None)
    values = (card or {}).get("parameters", {}).get(parameter, {})
    return list(values.get("allowed_values", [])) if isinstance(values, dict) else []


def _selection(action, feature_id="", book_id=""):
    selection = {"action": action, "feature_id": feature_id, "guide_order": [], "guide_feature_ids": {}}
    if book_id:
        selection["book_id"] = book_id
    return selection


def _guide_selection(context, trigger_type, request_reason):
    from advisor.advisor_context import build_guide_specialist_context
    from advisor.policy.guide_specialist import (
        _domains,
        _guide_order,
        _is_confirmatory_disclosure,
        _public_claim_values,
        structural_guide_selection,
    )
    from advisor.policy.public_projections import with_guide_public_projection

    guide_context = with_guide_public_projection(build_guide_specialist_context(
        context, trigger_type=trigger_type, request_reason=request_reason, planner_intent=None))
    structural = structural_guide_selection(guide_context)
    if structural is not None:
        return {"action": "GUIDED_REVIEW", "feature_id": "", "guide_order": list(structural["guide_order"]),
                "guide_feature_ids": dict(structural["guide_feature_ids"])}
    book_ids, domains = _domains(guide_context)
    rows = {r["book_id"]: r for r in guide_context["public_book_projection"]["books"]}
    books = {b["book_id"]: b for b in guide_context["eligible_books"]}
    feature_ids = {}
    for book_id in book_ids:
        domain = domains[book_id]
        if not domain:
            continue
        book = books[book_id]
        canonical = book.get("canonical_features", {})
        matching = [f for f in rows[book_id]["matching_revealed_feature_ids"]
                    if f in domain and not _is_confirmatory_disclosure(book, f)]
        correcting = [f for f in domain if any(v != canonical.get(f) for v in _public_claim_values(book, f))]
        new = [f for f in domain if not _is_confirmatory_disclosure(book, f)]
        feature_ids[book_id] = (matching or correcting or new or domain)[0]
    return {"action": "GUIDED_REVIEW", "feature_id": "", "guide_order": _guide_order(guide_context, book_ids),
            "guide_feature_ids": feature_ids}


def _rubric(valid_actions, context, trigger_type, request_reason, guided):
    """Public decision rubric of the Planner prompt, in its order: ask, endorse, guide, silence."""
    from advisor.advisor_context import build_planner_context
    from advisor.policy.llm_selector import _guide_changes_next_book
    from advisor.policy.public_projections import with_planner_public_projection

    planner_context = with_planner_public_projection(build_planner_context(context))
    projection = planner_context["public_book_projection"]
    rows = {r["book_id"]: r for r in projection["books"]}

    if "PREFERENCE_ELICITATION" in valid_actions:
        tie = len(projection["leader_book_ids"]) > 1
        feature_id = projection.get("leader_split_feature_id")
        if ((tie or projection.get("weak_leader")) and feature_id is not None
                and feature_id in _allowed(context, "PREFERENCE_ELICITATION", "feature_id")):
            return _selection("PREFERENCE_ELICITATION", feature_id=feature_id)
    if "ENDORSE_BOOK" in valid_actions:
        endorsable = _allowed(context, "ENDORSE_BOOK", "book_id")
        if endorsable:
            book_id = max(endorsable, key=lambda b: (
                rows.get(b, {}).get("matching_revealed_preference_count", 0), -endorsable.index(b)))
            return _selection("ENDORSE_BOOK", book_id=book_id)
    if "GUIDED_REVIEW" in valid_actions and (not guided or _guide_changes_next_book(planner_context, valid_actions)):
        return _guide_selection(context, trigger_type, request_reason)
    return _selection("STAY_SILENT" if "STAY_SILENT" in valid_actions else valid_actions[0])


def _signature(context, trigger_type, request_reason):
    session = context.get("session", {})
    cards = {c.get("action"): c.get("parameters") for c in context.get("action_cards", [])}
    return json.dumps([trigger_type, request_reason, session.get("revealed_preferences"),
                       session.get("current_process_queue"), session.get("guide_order_domain"), cards],
                      sort_keys=True, default=str)


def _recorded_decisions(run):
    decisions = []
    for event in run["events"]:
        if event["type"] != "ADVISOR_ACTION_SELECTED":
            continue
        data = event["data"]
        trigger = data["advisor_trigger"]
        selection = _selection(data["action"], data.get("feature_id") or "",
                               (data.get("final_selection") or {}).get("book_id") or ""
                               if data["action"] == "ENDORSE_BOOK" else "")
        selection["guide_order"] = list(data.get("guide_order") or [])
        selection["guide_feature_ids"] = dict(data.get("guide_feature_ids") or {})
        decisions.append({
            "selection": selection,
            "signature": _signature(data["policy_decision_context"]["advisor_context"],
                                    trigger.get("trigger_type"), trigger.get("request_reason")),
        })
    return decisions


def _replay_policy(recorded, dropped):
    state = {"index": 0, "diverged": False, "guided": False, "rubric_decisions": 0}

    def policy(*, valid_actions, advisor_context=None, trigger_type=None, request_reason=None, **kwargs):
        valid = [a for a in valid_actions if a not in dropped] or list(valid_actions)
        index = state["index"]
        state["index"] += 1
        selection = None
        if not state["diverged"] and index < len(recorded):
            record = recorded[index]
            if (record["selection"]["action"] in valid
                    and record["signature"] == _signature(advisor_context, trigger_type, request_reason)):
                selection = dict(record["selection"])
        if selection is None:
            state["diverged"] = True
            state["rubric_decisions"] += 1
            selection = _rubric(valid, advisor_context, trigger_type, request_reason, state["guided"])
        if selection["action"] == "GUIDED_REVIEW":
            state["guided"] = True
        return selection

    return policy, state


def _simulate(job):
    _block_live_calls()
    from config import USER_BEHAVIOR_PARAMETERS
    from experiment import load_episode
    from experiment.runner import execute_condition
    from metrics.experiment_metrics import calculate_run_metrics

    episode = load_episode(Path(job["episode"]))
    behavior = {**USER_BEHAVIOR_PARAMETERS, **job["behavior"]}
    state = None
    if job["arm"] == "LLM_ADVISOR_POLICY":
        recorded = _recorded_decisions(json.loads(Path(job["run"]).read_text(encoding="utf-8")))
        policy, state = _replay_policy(recorded, set(job["dropped"]))
        run = execute_condition(episode, job["arm"], advisor_policy=policy, user_behavior_override=behavior)
    else:
        run = execute_condition(episode, job["arm"], user_behavior_override=behavior)
    return {**job, **_outcome(run, calculate_run_metrics), "rubric_decisions": state["rubric_decisions"] if state else 0}


def _outcome(run, calculate_run_metrics):
    end = next(e["data"] for e in run["events"] if e["type"] == "SESSION_ENDED")
    return {
        "robust": bool(calculate_run_metrics(run)["model1_outcomes"]["correct_completion_robust_only"]),
        "actions": [e["data"]["action"] for e in run["events"] if e["type"] == "ADVISOR_ACTION_SELECTED"],
        "end": end["abandonment_reason"] or end["status"],
    }


def _sign_test(wins, losses):
    """Two-sided exact binomial test on the discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n)


def _episodes(episodes_dir):
    paths = sorted(Path(episodes_dir).glob("*.json"))
    if not paths:
        raise SystemExit(f"no episodes in {episodes_dir}")
    return paths


def _strata(episode_paths):
    return {p.name: json.loads(p.read_text(encoding="utf-8"))["user"]["attention_stratum"] for p in episode_paths}


def _job(episode, runs_dir, arm, behavior=None, dropped=(), label=""):
    return {"episode": str(episode), "run": str(Path(runs_dir) / arm / episode.name), "arm": arm,
            "behavior": dict(behavior or {}), "dropped": list(dropped), "label": label}


def _run_jobs(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(_simulate, jobs, chunksize=max(1, len(jobs) // (4 * workers))))


def _comparison(llm, baselines):
    """LLM against the strongest baseline: robust counts, wins, losses and sign test."""
    best = max(baselines, key=lambda arm: sum(baselines[arm].values()))
    wins = sum(llm[e] and not baselines[best][e] for e in llm)
    losses = sum(baselines[best][e] and not llm[e] for e in llm)
    return {"best_baseline": best, "wins": wins, "losses": losses, "p": _sign_test(wins, losses)}


def _by_stratum(robust, strata):
    return {t: sum(robust[e] for e in robust if strata[e] == t) for t in sorted(set(strata.values()))}


def _recorded_robust(runs_dir, arm, episode_paths):
    from metrics.experiment_metrics import calculate_run_metrics

    return {p.name: _outcome(json.loads((Path(runs_dir) / arm / p.name).read_text(encoding="utf-8")),
                             calculate_run_metrics)["robust"] for p in episode_paths}


def validate(args):
    episodes = _episodes(args.episodes)
    jobs = [_job(e, args.runs, arm) for arm in ARMS for e in episodes]
    results = _run_jobs(jobs, args.workers)
    from metrics.experiment_metrics import calculate_run_metrics

    different = []
    for result in results:
        real = _outcome(json.loads(Path(result["run"]).read_text(encoding="utf-8")), calculate_run_metrics)
        if (real["robust"], real["actions"]) != (result["robust"], result["actions"]) or result["rubric_decisions"]:
            different.append((result["arm"], Path(result["episode"]).name))
    print(f"sessions {len(results)} | equal to the recorded run {len(results) - len(different)} | different {len(different)}")
    for arm, name in different[:20]:
        print(f"  {arm} {name}")
    _write(args.output, {"command": "validate", "episodes": args.episodes, "runs": args.runs,
                         "different": different, "results": results})
    return 1 if different else 0


def ablation(args):
    episodes = _episodes(args.episodes)
    strata = _strata(episodes)
    baselines = {arm: _recorded_robust(args.runs, arm, episodes) for arm in BASELINES}
    jobs = [_job(e, args.runs, "LLM_ADVISOR_POLICY", dropped=dropped, label=label)
            for label, dropped in ABLATIONS.items() for e in episodes]
    results = _run_jobs(jobs, args.workers)
    rows = []
    for label in ABLATIONS:
        mine = [r for r in results if r["label"] == label]
        robust = {Path(r["episode"]).name: r["robust"] for r in mine}
        rows.append({"label": label, "robust": sum(robust.values()), "by_stratum": _by_stratum(robust, strata),
                     "sessions_off_recording": sum(r["rubric_decisions"] > 0 for r in mine),
                     **_comparison(robust, baselines)})
    print("baselines (recorded): " + " | ".join(f"{arm} {sum(baselines[arm].values())}" for arm in BASELINES))
    print(f"{'LLM actions':34s} | robust | by stratum      | vs best baseline   | sessions off recording")
    for row in rows:
        strata_text = "/".join(str(v) for v in row["by_stratum"].values())
        print(f"{row['label']:34s} | {row['robust']:6d} | {strata_text:15s} | "
              f"{row['wins']:2d}/{row['losses']:<2d} p={row['p']:.3f} | {row['sessions_off_recording']}")
    _write(args.output, {"command": "ablation", "episodes": args.episodes, "runs": args.runs,
                         "baselines": {arm: sum(v.values()) for arm, v in baselines.items()},
                         "rows": rows, "results": results})
    return 0


def sensitivity(args):
    episodes = _episodes(args.episodes)
    strata = _strata(episodes)
    grid = [(a, b) for a in A_VALUES for b in B_VALUES]
    jobs = [_job(e, args.runs, arm, behavior={"max_consecutive_preference_questions": a,
                                               "max_consecutive_unproductive_books": b}, label=f"{a}|{b}")
            for a, b in grid for arm in ARMS for e in episodes]
    results = _run_jobs(jobs, args.workers)
    rows = []
    for a, b in grid:
        mine = [r for r in results if r["label"] == f"{a}|{b}"]
        robust = {arm: {Path(r["episode"]).name: r["robust"] for r in mine if r["arm"] == arm} for arm in ARMS}
        llm = robust["LLM_ADVISOR_POLICY"]
        rows.append({"A": a, "B": b, "robust": {arm: sum(v.values()) for arm, v in robust.items()},
                     "llm_by_stratum": _by_stratum(llm, strata),
                     "llm_sessions_off_recording": sum(r["rubric_decisions"] > 0 for r in mine
                                                       if r["arm"] == "LLM_ADVISOR_POLICY"),
                     **_comparison(llm, {arm: robust[arm] for arm in BASELINES})})
    print(f"{'A':>4} {'B':>4} | LLM (by stratum) | FIXED UNIFORM SILENT HEURISTIC | vs best baseline | LLM off recording")
    for row in rows:
        r = row["robust"]
        strata_text = "/".join(str(v) for v in row["llm_by_stratum"].values())
        print(f"{str(row['A']):>4} {str(row['B']):>4} | {r['LLM_ADVISOR_POLICY']:3d} ({strata_text:9s}) | "
              f"{r['FIXED_PRIORITY_POLICY']:5d} {r['UNIFORM_ACTION_POLICY']:7d} {r['ALWAYS_SILENT']:6d} "
              f"{r['HEURISTIC_ACTION_POLICY']:9d} | {row['wins']:2d}/{row['losses']:<2d} p={row['p']:.4f} | "
              f"{row['llm_sessions_off_recording']}")
    _write(args.output, {"command": "sensitivity", "episodes": args.episodes, "runs": args.runs,
                         "rows": rows, "results": results})
    return 0


def _write(path, payload):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("validate", "ablation", "sensitivity"))
    parser.add_argument("--episodes", required=True, help="frozen episodes of one split")
    parser.add_argument("--runs", required=True, help="campaign runs directory, one subdirectory per arm")
    parser.add_argument("--output", help="JSON file for the per-session results")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    return {"validate": validate, "ablation": ablation, "sensitivity": sensitivity}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
