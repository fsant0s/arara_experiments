"""Offline, policy-agnostic summaries for a completed development campaign.

The diagnostics in this module use frozen private episode data only after a
campaign has finished.  They must never be exposed to an Advisor, User, or
Recommender during execution.
"""

from collections import defaultdict
from hashlib import sha256
import json

from .experiment_metrics import calculate_run_metrics
from .reachability import audit_episode_reachability


def _unit_key(run):
    episode_id = run.get("episode_id")
    if not isinstance(episode_id, str) or not episode_id:
        raise ValueError("run requires a non-empty episode_id")
    return episode_id


def _outcome_row(run, episode):
    metrics = calculate_run_metrics(run)
    outcome = metrics["model1_outcomes"]
    reachability = audit_episode_reachability(episode, run)
    user = episode.get("user", {})
    return {
        "terminal_outcome": metrics["terminal_outcome"],
        "correct_completion_robust_only": outcome[
            "correct_completion_robust_only"
        ],
        "correct_completion_total": outcome["correct_completion_total"],
        "attention_stratum": user.get("attention_stratum"),
        "choice_acceptance_k": user.get("choice_acceptance_k"),
        # This is evidence observed in this completed campaign, not a proof
        # that another policy could or could not complete the episode.
        "canonical_candidate_observed": reachability[
            "full_evidence_actionable"
        ],
    }


def _rate(rows, field):
    return sum(row[field] for row in rows) / len(rows) if rows else None


def _stratum_k_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["attention_stratum"], row["choice_acceptance_k"])].append(row)
    return [
        {
            "attention_stratum": stratum,
            "choice_acceptance_k": acceptance_k,
            "run_count": len(group),
            "correct_completion_robust_only_count": sum(
                row["correct_completion_robust_only"] for row in group
            ),
            "correct_completion_robust_only_rate": _rate(
                group, "correct_completion_robust_only"
            ),
            "correct_completion_total_count": sum(
                row["correct_completion_total"] for row in group
            ),
            "correct_completion_total_rate": _rate(
                group, "correct_completion_total"
            ),
        }
        for (stratum, acceptance_k), group in sorted(
            groups.items(), key=lambda item: (str(item[0][0]), item[0][1])
        )
    ]


def _first_selection_stability(runs):
    """Measure agreement where recorded first public contexts are identical.

    This is offline diagnostics only.  It does not choose an action, change a
    trace, or inspect any User-private field while an episode is running.
    """
    groups = defaultdict(list)
    missing_trace_count = 0
    for run in runs:
        selected = next(
            (
                event.get("data", {})
                for event in run.get("events", [])
                if (
                    event.get("type") == "ADVISOR_ACTION_SELECTED"
                    and isinstance(event.get("data"), dict)
                )
            ),
            None,
        )
        if selected is None:
            missing_trace_count += 1
            continue
        context = selected.get("policy_decision_context")
        final_selection = selected.get("final_selection")
        if not isinstance(context, dict) or not isinstance(final_selection, dict):
            missing_trace_count += 1
            continue
        context_sha256 = sha256(json.dumps(
            context, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        selection = {
            field: final_selection.get(field)
            for field in (
                "action", "feature_id", "guide_order", "guide_feature_ids",
            )
        }
        selection_key = json.dumps(
            selection, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )
        groups[context_sha256].append((selection_key, selection))

    comparable_groups = [
        (context_sha256, rows)
        for context_sha256, rows in groups.items()
        if len(rows) > 1
    ]
    rendered_groups = []
    for context_sha256, rows in sorted(comparable_groups):
        selections = {}
        for selection_key, selection in rows:
            selections.setdefault(selection_key, {
                "selection": selection,
                "run_count": 0,
            })["run_count"] += 1
        rendered_groups.append({
            "public_context_sha256": context_sha256,
            "run_count": len(rows),
            "distinct_selection_count": len(selections),
            "stable": len(selections) == 1,
            "selections": [
                selections[key] for key in sorted(selections)
            ],
        })
    return {
        "scope": "OFFLINE_EVALUATION_ONLY",
        "definition": (
            "First executable selections grouped by an identical recorded "
            "public policy-decision context."
        ),
        "recorded_first_selection_count": sum(map(len, groups.values())),
        "missing_first_selection_trace_count": missing_trace_count,
        "comparable_context_group_count": len(rendered_groups),
        "comparable_run_count": sum(
            group["run_count"] for group in rendered_groups
        ),
        "stable_context_group_count": sum(
            group["stable"] for group in rendered_groups
        ),
        "unstable_context_group_count": sum(
            not group["stable"] for group in rendered_groups
        ),
        "groups": rendered_groups,
    }


def calculate_development_diagnostics(runs_by_policy, episodes_by_id):
    """Summarize completed paired policies without changing any metric.

    ``observed_policy_oracle`` is the best outcome among policies *that were
    actually run* for an episode.  It is an empirical ceiling for this
    campaign, not a theoretical reachability bound.
    """
    if not isinstance(runs_by_policy, dict) or not runs_by_policy:
        raise ValueError("runs_by_policy must be a non-empty mapping")
    if not isinstance(episodes_by_id, dict) or not episodes_by_id:
        raise ValueError("episodes_by_id must be a non-empty mapping")

    rows_by_policy = {}
    for policy, runs in sorted(runs_by_policy.items()):
        if not isinstance(policy, str) or not policy:
            raise ValueError("policy names must be non-empty strings")
        indexed = {}
        for run in runs:
            key = _unit_key(run)
            if key in indexed:
                raise ValueError(f"duplicate run for {policy}: {key}")
            episode = episodes_by_id.get(key)
            if episode is None:
                raise ValueError(f"Missing frozen episode for run: {key}")
            indexed[key] = _outcome_row(run, episode)
        rows_by_policy[policy] = indexed

    expected_units = set(episodes_by_id)
    for policy, indexed in rows_by_policy.items():
        if set(indexed) != expected_units:
            raise ValueError(
                f"{policy} does not contain exactly the frozen episode set"
            )

    policy_reports = {}
    for policy, indexed in rows_by_policy.items():
        rows = list(indexed.values())
        policy_reports[policy] = {
            "run_count": len(rows),
            "correct_completion_robust_only_count": sum(
                row["correct_completion_robust_only"] for row in rows
            ),
            "correct_completion_robust_only_rate": _rate(
                rows, "correct_completion_robust_only"
            ),
            "correct_completion_total_count": sum(
                row["correct_completion_total"] for row in rows
            ),
            "correct_completion_total_rate": _rate(
                rows, "correct_completion_total"
            ),
            "by_attention_stratum_and_k": _stratum_k_rows(rows),
            "first_selection_stability": _first_selection_stability(runs),
        }

    oracle_rows = []
    for episode_id in sorted(expected_units):
        candidates = [indexed[episode_id] for indexed in rows_by_policy.values()]
        reference = candidates[0]
        oracle_rows.append({
            "attention_stratum": reference["attention_stratum"],
            "choice_acceptance_k": reference["choice_acceptance_k"],
            "correct_completion_robust_only": any(
                row["correct_completion_robust_only"] for row in candidates
            ),
            "correct_completion_total": any(
                row["correct_completion_total"] for row in candidates
            ),
            "canonical_candidate_observed": any(
                row["canonical_candidate_observed"] for row in candidates
            ),
        })

    paired_robust_comparisons = {}
    if "LLM_ADVISOR_POLICY" in rows_by_policy:
        llm_rows = rows_by_policy["LLM_ADVISOR_POLICY"]
        for policy, indexed in rows_by_policy.items():
            if policy == "LLM_ADVISOR_POLICY":
                continue
            pairs = [
                (
                    llm_rows[episode_id]["correct_completion_robust_only"],
                    indexed[episode_id]["correct_completion_robust_only"],
                )
                for episode_id in sorted(expected_units)
            ]
            paired_robust_comparisons[policy] = {
                "unit": "FROZEN_EPISODE",
                "llm_wins": sum(llm and not baseline for llm, baseline in pairs),
                "ties": sum(llm == baseline for llm, baseline in pairs),
                "llm_losses": sum(not llm and baseline for llm, baseline in pairs),
            }

    return {
        "scope": "OFFLINE_EVALUATION_ONLY",
        "unit": "FROZEN_EPISODE",
        "policy_reports": policy_reports,
        "observed_policy_oracle": {
            "description": (
                "Best completed outcome among the supplied policies for each "
                "frozen episode; not a theoretical reachability bound."
            ),
            "episode_count": len(oracle_rows),
            "correct_completion_robust_only_count": sum(
                row["correct_completion_robust_only"] for row in oracle_rows
            ),
            "correct_completion_robust_only_rate": _rate(
                oracle_rows, "correct_completion_robust_only"
            ),
            "correct_completion_total_count": sum(
                row["correct_completion_total"] for row in oracle_rows
            ),
            "correct_completion_total_rate": _rate(
                oracle_rows, "correct_completion_total"
            ),
            "canonical_candidate_observed_count": sum(
                row["canonical_candidate_observed"] for row in oracle_rows
            ),
            "by_attention_stratum_and_k": _stratum_k_rows(oracle_rows),
        },
        "paired_robust_comparisons_against_llm": paired_robust_comparisons,
    }
