from collections import Counter
from copy import deepcopy
import random
from statistics import mean
from book_identity import book_identity_key
from completion import paid_usage as paid_usage_snapshot
from completion import usage_cost_totals, usage_snapshot

from feature_space import FEATURE_DOMAINS
from .reachability import calculate_reachability_metrics


MODEL1_ATTENTION_STRATUM_WEIGHTS = {
    "T1": 0.318,
    "T2": 0.351,
    "T3": 0.331,
}


def _mean_or_none(values):
    return mean(values) if values else None


def _model1_selection_outcomes(
    *,
    terminal_outcome,
    selected_choice_attempts,
    books_by_request,
    latent_preferences,
    observed_acceptance_k,
):
    """Compute offline quality outcomes without feeding them to the Advisor."""
    selections = []
    candidate_utilities = []
    canonical_profile_missing = False
    for records in books_by_request.values():
        for book in records.values():
            utility = _full_profile_utility(
                book.get("features"), latent_preferences
            )
            if utility is None:
                canonical_profile_missing = True
                continue
            if not book.get("advisor_constraint_violations"):
                candidate_utilities.append(utility)

    for position, selection in enumerate(selected_choice_attempts, start=1):
        book = books_by_request.get(selection["request_id"], {}).get(
            selection["book_id"]
        )
        utility = (
            _full_profile_utility(book.get("features"), latent_preferences)
            if book is not None else None
        )
        acceptance_k = selection.get("acceptance_k")
        assessable = (
            utility is not None
            and isinstance(acceptance_k, int)
            and not isinstance(acceptance_k, bool)
        )
        correct = (
            assessable
            and utility > acceptance_k / len(FEATURE_DOMAINS)
            and not book.get("advisor_constraint_violations")
        )
        evidence_status = selection.get("choice_evidence_status", "")
        robust = evidence_status == "ROBUST"
        forced = isinstance(evidence_status, str) and evidence_status.startswith(
            "FORCED_"
        )
        selections.append({
            "position": position,
            "book_id": selection["book_id"],
            "canonical_utility": utility,
            "correct": correct if assessable else None,
            "robust": robust,
            "forced": forced,
            "choice_evidence_status": evidence_status,
        })

    assessable = [item for item in selections if item["correct"] is not None]
    correct = [item for item in assessable if item["correct"]]
    robust_only = bool(selections) and all(
        item["robust"] and item["correct"] is True for item in selections
    )
    total_correct = bool(selections) and len(assessable) == len(selections) and all(
        item["correct"] for item in selections
    )
    best_candidate_utility = max(candidate_utilities, default=None)
    selected_utilities = [
        item["canonical_utility"]
        for item in selections
        if item["canonical_utility"] is not None
    ]
    regret_values = (
        [max(0.0, best_candidate_utility - utility) for utility in selected_utilities]
        if best_candidate_utility is not None else []
    )
    if selections:
        no_choice_classification = "NOT_APPLICABLE"
    elif canonical_profile_missing:
        no_choice_classification = "NO_CHOICE_CANONICAL_UNKNOWN"
    elif observed_acceptance_k is None:
        no_choice_classification = "NO_CHOICE_THRESHOLD_UNOBSERVED"
    else:
        threshold = observed_acceptance_k / len(FEATURE_DOMAINS)
        no_choice_classification = (
            "NO_CHOICE_MISSED_OPPORTUNITY"
            if any(utility > threshold for utility in candidate_utilities)
            else "NO_CHOICE_APPROPRIATE"
        )

    forced = [item for item in selections if item["forced"]]
    max_regret = max(regret_values, default=None)
    return {
        "correct_completion_robust_only": (
            terminal_outcome == "CHOSEN" and robust_only
        ),
        "correct_completion_total": terminal_outcome == "CHOSEN" and total_correct,
        "selection_quality": (
            "NO_CHOICE" if not selections
            else "ALL_CORRECT" if total_correct
            else "ALL_INCORRECT" if assessable and not correct
            else "MIXED"
        ),
        "precision": len(correct) / len(assessable) if assessable else None,
        "best_canonical_candidate_utility": best_candidate_utility,
        "mean_regret": _mean_or_none(regret_values),
        "max_regret": max_regret,
        # Severity is the worst observed per-book regret; it is a magnitude,
        # not an arbitrary bucket or a new decision threshold.
        "regret_severity": max_regret,
        "regret_assessed_selection_count": len(regret_values),
        "first_selection": selections[0] if selections else None,
        "subsequent_selections": selections[1:],
        "forced_selection_count": len(forced),
        "forced_correct_selection_count": sum(item["correct"] is True for item in forced),
        "forced_incorrect_selection_count": sum(item["correct"] is False for item in forced),
        "selection_count": len(selections),
        "no_choice_classification": no_choice_classification,
        "selection_records": selections,
    }


def _frozen_no_choice_classification(outcomes, episode):
    """Classify no-choice from frozen private data only in offline metrics."""
    classification = outcomes["no_choice_classification"]
    if classification != "NO_CHOICE_THRESHOLD_UNOBSERVED":
        return classification
    acceptance_k = (episode or {}).get("user", {}).get("choice_acceptance_k")
    best_utility = outcomes["best_canonical_candidate_utility"]
    if (
        not isinstance(acceptance_k, int)
        or isinstance(acceptance_k, bool)
        or best_utility is None
    ):
        return classification
    return (
        "NO_CHOICE_MISSED_OPPORTUNITY"
        if best_utility > acceptance_k / len(FEATURE_DOMAINS)
        else "NO_CHOICE_APPROPRIATE"
    )


def _aggregate_model1_outcomes(runs, run_metrics, episodes_by_id=None):
    valid_pairs = [
        (run, metrics)
        for run, metrics in zip(runs, run_metrics)
        if metrics["terminal_outcome"] != "ERROR"
    ]
    no_choice = Counter()
    for run, metrics in valid_pairs:
        episode = (episodes_by_id or {}).get(run.get("episode_id"))
        classification = _frozen_no_choice_classification(
            metrics["model1_outcomes"], episode
        )
        if classification != "NOT_APPLICABLE":
            no_choice[classification] += 1
    terminal_counts = Counter(
        metrics["terminal_outcome"] for _, metrics in valid_pairs
    )
    return {
        "primary_outcome": "CORRECT_COMPLETION_ROBUST_ONLY",
        "correct_completion_robust_only_rate": (
            mean(metrics["correct_completion_robust_only"] for _, metrics in valid_pairs)
            if valid_pairs else None
        ),
        "correct_completion_total_rate": (
            mean(metrics["correct_completion_total"] for _, metrics in valid_pairs)
            if valid_pairs else None
        ),
        "selection_quality_counts": dict(sorted(Counter(
            metrics["model1_outcomes"]["selection_quality"]
            for _, metrics in valid_pairs
        ).items())),
        "precision": _mean_or_none([
            metrics["model1_outcomes"]["precision"]
            for _, metrics in valid_pairs
            if metrics["model1_outcomes"]["precision"] is not None
        ]),
        "mean_regret": _mean_or_none([
            metrics["model1_outcomes"]["mean_regret"]
            for _, metrics in valid_pairs
            if metrics["model1_outcomes"]["mean_regret"] is not None
        ]),
        "max_regret": max((
            metrics["model1_outcomes"]["max_regret"]
            for _, metrics in valid_pairs
            if metrics["model1_outcomes"]["max_regret"] is not None
        ), default=None),
        "first_selection_count": sum(
            metrics["model1_outcomes"]["first_selection"] is not None
            for _, metrics in valid_pairs
        ),
        "subsequent_selection_count": sum(
            len(metrics["model1_outcomes"]["subsequent_selections"])
            for _, metrics in valid_pairs
        ),
        "forced_selection_count": sum(
            metrics["model1_outcomes"]["forced_selection_count"]
            for _, metrics in valid_pairs
        ),
        "forced_correct_selection_count": sum(
            metrics["model1_outcomes"]["forced_correct_selection_count"]
            for _, metrics in valid_pairs
        ),
        "forced_incorrect_selection_count": sum(
            metrics["model1_outcomes"]["forced_incorrect_selection_count"]
            for _, metrics in valid_pairs
        ),
        "selected_book_count": sum(
            metrics["model1_outcomes"]["selection_count"]
            for _, metrics in valid_pairs
        ),
        "no_choice_classification_counts": dict(sorted(no_choice.items())),
        "terminal_outcome_counts": dict(sorted(terminal_counts.items())),
        "attention_exhaustion_count": sum(
            metrics["attention_exhausted"] for _, metrics in valid_pairs
        ),
        "disengagement_count": sum(
            metrics["abandonment_reason"] == "USER_DISENGAGED"
            for _, metrics in valid_pairs
        ),
        "horizon_end_count": sum(
            metrics["terminal_outcome"] == "HORIZON_END"
            or metrics["choice_terminal_reason"] == "HORIZON_AFTER_CHOICE"
            for _, metrics in valid_pairs
        ),
        "user_paused_count": sum(
            metrics["user_paused_count"] for _, metrics in valid_pairs
        ),
        "user_stuck_count": sum(
            metrics["user_stuck_count"] for _, metrics in valid_pairs
        ),
        "process_count": sum(
            metrics["cognitive_processing_count"] for _, metrics in valid_pairs
        ),
        "shortlist_process_count": sum(
            metrics["shortlist_process_count"] for _, metrics in valid_pairs
        ),
        "shortlisted_book_count": sum(
            metrics["shortlisted_book_count"] for _, metrics in valid_pairs
        ),
        "advisor_turn_count": sum(
            metrics["advisor_selection_count"] for _, metrics in valid_pairs
        ),
    }


def _poststratified_llm_outcomes(runs, run_metrics, episodes_by_id):
    """Use prespecified geometric masses only for an LLM-only condition."""
    if not runs or {run.get("condition") for run in runs} != {"LLM_ADVISOR_POLICY"}:
        return {"applicable": False, "reason": "NOT_LLM_ONLY_CONDITION"}
    if episodes_by_id is None:
        return {"applicable": False, "reason": "MISSING_FROZEN_EPISODES"}
    by_stratum = {stratum: [] for stratum in MODEL1_ATTENTION_STRATUM_WEIGHTS}
    for run, metrics in zip(runs, run_metrics):
        if metrics["terminal_outcome"] == "ERROR":
            continue
        episode = episodes_by_id.get(run.get("episode_id"))
        stratum = (episode or {}).get("user", {}).get("attention_stratum")
        if stratum in by_stratum:
            by_stratum[stratum].append(metrics)
    missing = [stratum for stratum, values in by_stratum.items() if not values]
    rates = {
        stratum: (
            mean(item["correct_completion_robust_only"] for item in values)
            if values else None
        )
        for stratum, values in by_stratum.items()
    }
    total_rates = {
        stratum: (
            mean(item["correct_completion_total"] for item in values)
            if values else None
        )
        for stratum, values in by_stratum.items()
    }
    result = {
        "applicable": not missing,
        "weights": dict(MODEL1_ATTENTION_STRATUM_WEIGHTS),
        "stratum_session_counts": {
            stratum: len(values) for stratum, values in by_stratum.items()
        },
        "correct_completion_robust_only_by_stratum": rates,
        "correct_completion_total_by_stratum": total_rates,
    }
    if missing:
        result["reason"] = "MISSING_ATTENTION_STRATA"
        result["missing_strata"] = missing
        result["correct_completion_robust_only_poststratified"] = None
        result["correct_completion_total_poststratified"] = None
    else:
        result["correct_completion_robust_only_poststratified"] = sum(
            MODEL1_ATTENTION_STRATUM_WEIGHTS[stratum] * rates[stratum]
            for stratum in MODEL1_ATTENTION_STRATUM_WEIGHTS
        )
        result["correct_completion_total_poststratified"] = sum(
            MODEL1_ATTENTION_STRATUM_WEIGHTS[stratum] * total_rates[stratum]
            for stratum in MODEL1_ATTENTION_STRATUM_WEIGHTS
        )
    return result


def _book_key(book):
    return book_identity_key(book)


def _record_books(
    event,
    books_by_request,
    active_request_keys,
    recommended_request_keys,
    violating_request_keys,
    final_request,
):
    data = event["data"]
    request_id = event["request_id"]
    if request_id is not None:
        final_request = request_id
    books = data.get("books", [])
    exposures = data.get("exposures", data.get("new_exposures", []))
    if not isinstance(books, list) or not isinstance(exposures, list):
        return final_request

    records = books_by_request.setdefault(request_id, {})
    for book in books:
        if not isinstance(book, dict) or not isinstance(book.get("book_id"), str):
            continue
        key = _book_key(book)
        if key is not None:
            records[book["book_id"]] = {
                "key": key,
                "features": book.get("features"),
                "advisor_constraint_violations": list(
                    book.get("advisor_constraint_violations", [])
                ),
                "constraint_assessments": deepcopy(
                    book.get("constraint_assessments", [])
                ),
            }
            request_key = (request_id, key)
            recommended_request_keys.add(request_key)
            if book.get("advisor_constraint_violations"):
                violating_request_keys.add(request_key)

    for exposure in exposures:
        if not isinstance(exposure, dict) or not exposure.get("active"):
            continue
        book = records.get(exposure.get("book_id"))
        if book is not None:
            active_request_keys.add((request_id, book["key"]))
    return final_request


def _event_book_ids(event):
    return {
        book.get("book_id")
        for book in (event.get("data") or {}).get("books", [])
        if isinstance(book, dict) and isinstance(book.get("book_id"), str)
    }


def _advisor_action_observations(events):
    """Reconstruct post-action observations without assigning causality."""
    observations = []
    advisor_indexes = [
        index for index, event in enumerate(events)
        if event.get("type") == "ADVISOR_ACTION_COMPLETED"
    ]
    previous_integrated_ids = set()
    integrated_ids_before = {}
    for index, event in enumerate(events):
        integrated_ids_before[index] = set(previous_integrated_ids)
        if event.get("type") == "RECOMMENDER_ROUND_INTEGRATED":
            previous_integrated_ids = _event_book_ids(event)

    for position, index in enumerate(advisor_indexes):
        data = events[index].get("data") or {}
        action = data.get("action")
        next_index = (
            advisor_indexes[position + 1]
            if position + 1 < len(advisor_indexes)
            else len(events)
        )
        following = events[index + 1:next_index]
        user_actions = [
            (event.get("data") or {}).get("action")
            for event in following
            if event.get("type") == "USER_ACTION_COMPLETED"
            and isinstance((event.get("data") or {}).get("action"), str)
        ]
        processed_ids = sorted({
            (event.get("data") or {}).get("book_id")
            for event in following
            if event.get("type") == "EXPOSURE_PROCESSED"
            and isinstance((event.get("data") or {}).get("book_id"), str)
        })
        chosen_ids = sorted({
            attempt.get("book_id")
            for event in following
            if event.get("type") == "CHOICE_ATTEMPTED"
            for attempt in (event.get("data") or {}).get("attempts", [])
            if attempt.get("response") == "YES"
            and isinstance(attempt.get("book_id"), str)
        })
        new_ids = set()
        if action == "QUERY_REFORMULATION":
            before_ids = integrated_ids_before[index]
            for event in following:
                if event.get("type") == "RECOMMENDER_ROUND_INTEGRATED":
                    new_ids.update(_event_book_ids(event) - before_ids)
        next_action = None
        if position + 1 < len(advisor_indexes):
            next_action = (
                events[advisor_indexes[position + 1]].get("data") or {}
            ).get("action")
        terminal_events = [
            event.get("data") or {}
            for event in following
            if event.get("type") == "SESSION_ENDED"
        ]
        preference = data.get("revealed_preference")
        preference_used_later = False
        if isinstance(preference, dict) and preference.get("feature_id"):
            feature_id = preference["feature_id"]
            for later_index in advisor_indexes[position + 1:]:
                later = events[later_index].get("data") or {}
                diagnostic = later.get("guide_first_book_diagnostic") or {}
                public_preferences = diagnostic.get("public_preferences", {})
                query_used_feature = (
                    later.get("action") == "QUERY_REFORMULATION"
                    and later.get("feature_id") == feature_id
                )
                if feature_id in public_preferences or query_used_feature:
                    preference_used_later = True
                    break
        guide_application = any(
            event.get("type") == "GUIDED_REVIEW_ORDER_APPLIED"
            for event in following
        )
        observation = {
            "action": action,
            "trigger": data.get("advisor_trigger"),
            "user_actions_after": user_actions,
            "processed_book_ids_after": processed_ids,
            "chosen_book_ids_after": chosen_ids,
            "next_advisor_action": next_action,
            "terminal_status_after": (
                terminal_events[-1].get("status")
                if terminal_events else None
            ),
            "observed_after_action": True,
            "causal_claim": False,
        }
        if action == "QUERY_REFORMULATION":
            observation.update({
                "new_book_ids_after": sorted(new_ids),
                "new_book_count_after": len(new_ids),
            })
        elif action == "PREFERENCE_ELICITATION":
            observation.update({
                "preference_was_new": bool(
                    isinstance(preference, dict)
                    and preference.get("new")
                ),
                "preference_used_in_later_advisor_decision": (
                    preference_used_later
                ),
            })
        elif action == "GUIDED_REVIEW":
            observation["order_was_applied_after"] = guide_application
            observation["next_book_changed"] = bool(
                (data.get("guide_productivity") or {}).get(
                    "next_book_progress"
                )
            )
        elif action == "STAY_SILENT":
            observation["user_processed_after"] = bool(processed_ids)
            observation["user_attempted_choice_after"] = bool(
                any(action == "ATTEMPT_CHOOSE" for action in user_actions)
            )
            observation["user_consulted_advisor_after"] = bool(next_action)
        observations.append(observation)
    return observations


def _item_detail_observations(events):
    """Summarize item-detail outcomes without exposing private utility values."""
    observations = []
    detail_indexes = [
        index for index, event in enumerate(events)
        if event.get("type") == "USER_ACTION_COMPLETED"
        and (event.get("data") or {}).get("action") == "ITEM_DETAIL_REQUEST"
    ]
    for position, index in enumerate(detail_indexes):
        next_index = (
            detail_indexes[position + 1]
            if position + 1 < len(detail_indexes)
            else len(events)
        )
        following = events[index + 1:next_index]
        response = next(
            (
                event.get("data") or {}
                for event in following
                if event.get("type") == "ITEM_DETAIL_RESPONSE_INTEGRATED"
            ),
            None,
        )
        if not response:
            continue
        observations.append({
            "book_id": response.get("book_id"),
            "phase": response.get("phase"),
            "outcome": response.get("outcome"),
            "status_before": response.get("previous_status"),
            "status_after": response.get("status"),
            "choice_attempts_after": [
                {
                    "book_id": attempt.get("book_id"),
                    "response": attempt.get("response"),
                }
                for event in following
                if event.get("type") == "CHOICE_ATTEMPTED"
                for attempt in (event.get("data") or {}).get("attempts", [])
            ],
            "observed_after_action": True,
            "causal_claim": False,
        })
    return observations


def _full_profile_utility(features, latent_preferences):
    if not isinstance(features, dict):
        return None
    if any(
        features.get(feature) not in values
        or latent_preferences.get(feature) not in values
        for feature, values in FEATURE_DOMAINS.items()
    ):
        return None
    return mean(
        features[feature] == latent_preferences[feature]
        for feature in FEATURE_DOMAINS
    )


def _usage_value(usage, name):
    value = usage.get(name)
    return (
        value
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None
    )


def _usage_breakdown(usage, name):
    value = usage.get(name, {})
    return deepcopy(value) if isinstance(value, dict) else {}


def _rebuild_usage(usage, *, paid=False):
    if not isinstance(usage, dict):
        return {}
    events = usage.get("llm_events")
    if not isinstance(events, list):
        return deepcopy(usage)
    if paid:
        return paid_usage_snapshot(events)
    cache_events = usage.get("cache_events", [])
    return usage_snapshot(
        events,
        cache_events if isinstance(cache_events, list) else [],
    )


def _cost_bucket():
    return {
        "calls": 0,
        "input_cost_usd": 0.0,
        "output_cost_usd": 0.0,
        "total_cost_usd": 0.0,
    }


def _add_selector_attempt_cost(buckets, name, attempt):
    usage = attempt.get("usage", {}) if isinstance(attempt, dict) else {}
    if not isinstance(usage, dict):
        return
    bucket = buckets.setdefault(name, _cost_bucket())
    bucket["calls"] += 1
    for field in ("input_cost_usd", "output_cost_usd"):
        value = usage.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            bucket[field] += value
    total = usage.get("total_cost_usd", usage.get("cost_usd"))
    if isinstance(total, (int, float)) and not isinstance(total, bool):
        bucket["total_cost_usd"] += total


def _add_selector_decision_cost(buckets, name, usage):
    if not isinstance(usage, dict):
        return
    bucket = buckets.setdefault(name, _cost_bucket())
    calls = usage.get("call_count", 0)
    if isinstance(calls, (int, float)) and not isinstance(calls, bool):
        bucket["calls"] += calls
    for field in ("input_cost_usd", "output_cost_usd", "total_cost_usd"):
        value = usage.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            bucket[field] += value


def _sum_cost_buckets(run_metrics, field):
    totals = {}
    for metrics in run_metrics:
        for name, values in metrics.get(field, {}).items():
            if not isinstance(values, dict):
                continue
            target = totals.setdefault(name, _cost_bucket())
            for metric in target:
                value = values.get(metric)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    target[metric] += value
    return dict(sorted(totals.items()))


def _sum_usage_breakdowns(run_metrics, field):
    totals = {}
    for metrics in run_metrics:
        for name, values in metrics.get(field, {}).items():
            if not isinstance(values, dict):
                continue
            target = totals.setdefault(name, {})
            for metric, value in values.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    target[metric] = target.get(metric, 0) + value
    return dict(sorted(totals.items()))


_SELECTOR_TASKS = frozenset({
    "selector",
    "guide_specialist",
    "item_detail",
})


def _cost_layer_from_tasks(task_breakdown, task_names=None):
    """Return a compact cost bucket for a named set of LLM tasks."""
    names = (
        task_breakdown
        if task_names is None
        else (name for name in task_names if name in task_breakdown)
    )
    fields = (
        "calls",
        "input_cost_usd",
        "output_cost_usd",
        "cache_read_cost_usd",
        "cache_write_cost_usd",
        "total_cost_usd",
    )
    total = {field: 0.0 for field in fields}
    total["calls"] = 0
    cost_is_complete = True
    for name in names:
        values = task_breakdown.get(name, {})
        if not isinstance(values, dict):
            continue
        calls = values.get("calls")
        errors = values.get("errors", 0)
        reported = values.get("reported_cost_calls")
        if (
            isinstance(calls, (int, float))
            and not isinstance(calls, bool)
            and isinstance(errors, (int, float))
            and not isinstance(errors, bool)
            and isinstance(reported, (int, float))
            and not isinstance(reported, bool)
            and reported < max(0, calls - errors)
        ):
            cost_is_complete = False
        for field in fields:
            value = values.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                total[field] += value
    if not cost_is_complete:
        for field in fields:
            if field != "calls":
                total[field] = None
    return total


def _cost_layers(
    preparation_by_task,
    execution_by_task,
    paid_preparation_by_task,
    paid_execution_by_task,
    lazy_environment_by_task=None,
    paid_lazy_environment_by_task=None,
):
    """Separate shared preparation, selector and non-selector execution costs."""
    def layers(preparation, lazy_environment, execution):
        selector_initial = _cost_layer_from_tasks(execution, {"selector"})
        selector_total = _cost_layer_from_tasks(execution, _SELECTOR_TASKS)
        environment_execution = _cost_layer_from_tasks(
            execution,
            set(execution) - _SELECTOR_TASKS,
        )
        execution_total = _cost_layer_from_tasks(execution)
        preparation_total = _cost_layer_from_tasks(preparation)
        lazy_environment_total = _cost_layer_from_tasks(lazy_environment)
        experiment_total = {
            field: (
                preparation_total[field]
                + lazy_environment_total[field]
                + execution_total[field]
                if isinstance(preparation_total[field], (int, float))
                and isinstance(lazy_environment_total[field], (int, float))
                and isinstance(execution_total[field], (int, float))
                else None
            )
            for field in preparation_total
        }
        return {
            "shared_preparation": preparation_total,
            "shared_lazy_environment": lazy_environment_total,
            "selector": {
                "planner": selector_initial,
                "guide_specialist": _cost_layer_from_tasks(
                    execution, {"guide_specialist"},
                ),
                "item_detail": _cost_layer_from_tasks(execution, {"item_detail"}),
                "total": selector_total,
            },
            "environment_execution": environment_execution,
            "execution_total": execution_total,
            "experiment_total": experiment_total,
        }

    return {
        "scope": (
            "LLM costs only. shared_lazy_environment is the frozen external "
            "Query unit consumed by this arm; environment_execution is other "
            "condition-execution work outside the three Advisor roles."
        ),
        "modeled": layers(
            preparation_by_task,
            lazy_environment_by_task or {},
            execution_by_task,
        ),
        "paid": layers(
            paid_preparation_by_task,
            paid_lazy_environment_by_task or {},
            paid_execution_by_task,
        ),
    }


def _condition_cost_report(runs, run_metrics):
    preparation = []
    lazy_environment = []
    execution = []
    paid_preparation = []
    paid_lazy_environment = []
    paid_execution = []
    by_terminal_status = {}
    for run, metrics in zip(runs, run_metrics, strict=True):
        usage = run.get("usage", {})
        raw_preparation = usage.get("shared_preparation", {})
        raw_lazy_environment = usage.get("shared_lazy_environment", {})
        raw_execution = usage.get("condition_execution", {})
        modeled_preparation = _rebuild_usage(raw_preparation)
        modeled_lazy_environment = (
            _rebuild_usage(raw_lazy_environment)
            if raw_lazy_environment
            else usage_snapshot([], [])
        )
        modeled_execution = _rebuild_usage(raw_execution)
        current_paid_preparation = _rebuild_usage(raw_preparation, paid=True)
        raw_paid_lazy_environment = usage.get(
            "paid_shared_lazy_environment", {},
        )
        current_paid_lazy_environment = (
            _rebuild_usage(raw_paid_lazy_environment, paid=True)
            if raw_paid_lazy_environment else usage_snapshot([], [])
        )
        raw_paid = usage.get("actually_paid", {})
        raw_paid_execution = usage.get("paid_condition_execution")
        current_paid_execution = _rebuild_usage(
            (
                raw_paid_execution
                if isinstance(raw_paid_execution, dict)
                else raw_paid if isinstance(raw_paid, dict) else raw_execution
            ),
            paid=True,
        )
        preparation.append(modeled_preparation)
        lazy_environment.append(modeled_lazy_environment)
        execution.append(modeled_execution)
        paid_preparation.append(current_paid_preparation)
        paid_lazy_environment.append(current_paid_lazy_environment)
        paid_execution.append(current_paid_execution)

        status = str(run.get("terminal_status", "UNKNOWN"))
        terminal = by_terminal_status.setdefault(status, {
            "session_count": 0,
            "chosen_book_count": 0,
            "modeled_policy_cost": [],
            "episode_modeled_cost": [],
        })
        terminal["session_count"] += 1
        terminal["chosen_book_count"] += metrics["selected_book_count"]
        terminal["modeled_policy_cost"].append(modeled_execution)
        terminal["episode_modeled_cost"].extend([
            modeled_preparation,
            modeled_lazy_environment,
            modeled_execution,
        ])

    for terminal in by_terminal_status.values():
        terminal["modeled_policy_cost"] = usage_cost_totals(
            terminal["modeled_policy_cost"],
        )
        terminal["episode_modeled_cost"] = usage_cost_totals(
            terminal["episode_modeled_cost"],
        )
    modeled = {
        "preparation": usage_cost_totals(preparation),
        "shared_lazy_environment": usage_cost_totals(lazy_environment),
        "execution": usage_cost_totals(execution),
        "experiment": usage_cost_totals(
            preparation + lazy_environment + execution,
        ),
    }
    paid = {
        "preparation": usage_cost_totals(paid_preparation),
        "shared_lazy_environment": usage_cost_totals(paid_lazy_environment),
        "execution": usage_cost_totals(paid_execution),
        "experiment": usage_cost_totals(
            paid_preparation + paid_lazy_environment + paid_execution,
        ),
    }
    chosen_book_count = sum(
        metrics["selected_book_count"] for metrics in run_metrics
    )
    return {
        "modeled": modeled,
        "paid": paid,
        "by_terminal_status": dict(sorted(by_terminal_status.items())),
        "chosen_book_count": chosen_book_count,
        "modeled_policy_cost_per_chosen_book": (
            modeled["execution"]["total_cost_usd"] / chosen_book_count
            if chosen_book_count
            and modeled["execution"]["total_cost_usd"] is not None
            else None
        ),
        "episode_modeled_cost_per_chosen_book": (
            modeled["experiment"]["total_cost_usd"] / chosen_book_count
            if chosen_book_count
            and modeled["experiment"]["total_cost_usd"] is not None
            else None
        ),
    }


def calculate_run_metrics(run):
    """Calculate deterministic session metrics from one serialized run."""
    events = run["events"]
    books_by_request = {}
    active_request_keys = set()
    recommended_request_keys = set()
    violating_request_keys = set()
    filtered_request_keys = set()
    processed_keys = set()
    processed_exposure_count = 0
    duplicate_exposure_count = 0
    cognitive_processing_count = 0
    cumulative_cognitive_units = 0
    selected = []
    selected_choice_attempts = []
    choice_deferrals = 0
    preference_question_count = 0
    item_detail_request_count = 0
    reformulation_count = 0
    constraint_filter_application_count = 0
    advisor_selection_count = 0
    forced_advisor_selection_count = 0
    discretionary_advisor_selection_count = 0
    deliberate_stay_silent_count = 0
    invalid_planner_fallback_count = 0
    invalid_guide_specialist_fallback_count = 0
    selector_validation_attempt_count = 0
    selector_invalid_attempt_count = 0
    selector_truncated_attempt_count = 0
    selector_validation_reason_counts = Counter()
    invalidity_by_role_and_trigger = Counter()
    content_refusal_by_origin = Counter()
    content_refusal_by_origin_and_trigger = Counter()
    advisor_k2_refusal_by_origin_and_trigger = Counter()
    planned_vs_executed_action_counts = Counter()
    guide_intent_audit_counts = Counter()
    guide_avoidable_confirmation_count = 0
    guide_avoidable_confirmation_decision_count = 0
    forced_unanswered_count = 0
    selector_cost_by_attempt_stage = {}
    selector_cost_by_outcome = {}
    selector_cost_by_applied_action = {}
    selector_cost_by_selection_origin = {}
    decision_cost_by_applied_action = {}
    decision_cost_by_selection_origin = {}
    forced_parameter_selection_count = 0
    discretionary_parameter_selection_count = 0
    guided_review_order_creation_count = 0
    empty_guided_review_count = 0
    guided_review_order_application_count = 0
    guided_review_application_after_action_counts = Counter()
    guided_review_applied_evidence_count = 0
    guided_review_disclosed_feature_count = 0
    guided_review_evidence_progress_count = 0
    guided_review_queue_progress_count = 0
    guided_review_next_book_progress_count = 0
    guided_review_disclosure_only_count = 0
    guided_review_status_progress_count = 0
    guided_review_first_orientation_count = 0
    guided_review_cosmetic_count = 0
    guided_review_evidence_redundant_count = 0
    guided_review_queue_redundant_count = 0
    guided_review_first_book_diagnostics = []
    advisor_redundant_action_count = 0
    advisor_productive_action_count = 0
    advisor_interaction_effort_units = 0
    advisor_selection_origin_counts = Counter()
    advisor_trigger_counts = Counter()
    advisor_productivity_dimension_counts = Counter()
    book_status_transition_counts = Counter()
    query_new_count = 0
    query_redundant_count = 0
    reformulation_continuity = []
    advisor_selection_counts = {}
    action_counts = {"USER": Counter(), "ADVISOR": Counter(), "ENVIRONMENT": Counter()}
    action_menu_counts = Counter()
    canonical_profile_access_counts = Counter()
    visible_message_count = 0
    visible_word_count = 0
    user_visible_word_count = 0
    interaction_counts = {}
    latent_preferences = {}
    final_request = None
    abandonment_reason = None
    completion_step = None
    first_choice_attempt_step = None
    choice_terminal_reason = None
    robust_accept_count = 0
    forced_accept_count = 0
    selected_perceived_utilities = []
    observed_acceptance_k_values = set()
    user_paused_count = 0
    user_stuck_count = 0
    shortlist_process_count = 0
    shortlisted_book_ids = set()
    advisor_action_observations = _advisor_action_observations(events)
    item_detail_observations = _item_detail_observations(events)

    for event in events:
        event_type = event["type"]
        data = event["data"]
        if event_type == "SESSION_STARTED":
            latent_preferences = dict(data.get("latent_preferences", {}))
        elif event_type == "VISIBLE_MESSAGE":
            visible_message_count += 1
            visible_word_count += data.get("word_count", 0)
            if data.get("sender") == "USER" or data.get("recipient") == "USER":
                user_visible_word_count += data.get("word_count", 0)
            message_type = data.get("message_type")
            if isinstance(message_type, str):
                interaction_counts[message_type] = (
                    interaction_counts.get(message_type, 0) + 1
                )
        elif event_type == "RECOMMENDER_ROUND_INTEGRATED":
            final_request = _record_books(
                event,
                books_by_request,
                active_request_keys,
                recommended_request_keys,
                violating_request_keys,
                final_request,
            )
        elif event_type == "EXPOSURE_PROCESSED":
            processed_exposure_count += 1
            cognitive_processing_count += bool(data.get("cognitive_processing"))
            cognitive_units = data.get("cognitive_units", 0)
            if isinstance(cognitive_units, int) and not isinstance(
                cognitive_units, bool,
            ) and cognitive_units >= 0:
                cumulative_cognitive_units += cognitive_units
            book_id = data.get("book_id")
            book = books_by_request.get(event["request_id"], {}).get(book_id)
            key = book["key"] if book is not None else _book_key(data)
            if data.get("first_book_evaluation"):
                if key is not None:
                    processed_keys.add(key)
            else:
                duplicate_exposure_count += 1
            if data.get("status") == "SHORTLISTED":
                shortlist_process_count += 1
                if isinstance(book_id, str):
                    shortlisted_book_ids.add(book_id)
        elif event_type == "CHOICE_ATTEMPTED":
            if first_choice_attempt_step is None:
                first_choice_attempt_step = event["user_step"]
            if not data.get("chosen_book_ids"):
                choice_deferrals += 1
            for attempt in data.get("attempts", []):
                acceptance_k = attempt.get("acceptance_k")
                if isinstance(acceptance_k, int) and not isinstance(
                    acceptance_k, bool
                ):
                    observed_acceptance_k_values.add(acceptance_k)
                if attempt.get("response") == "YES":
                    selected.append((event["request_id"], attempt.get("book_id")))
                    selected_choice_attempts.append({
                        "request_id": event["request_id"],
                        "book_id": attempt.get("book_id"),
                        "acceptance_k": acceptance_k,
                        "choice_evidence_status": attempt.get(
                            "choice_evidence_status", ""
                        ),
                    })
                    evidence_status = attempt.get("choice_evidence_status", "")
                    robust_accept_count += evidence_status == "ROBUST"
                    forced_accept_count += evidence_status.startswith("FORCED_")
                    utility = attempt.get("perceived_utility")
                    if isinstance(utility, (int, float)) and not isinstance(utility, bool):
                        selected_perceived_utilities.append(utility)
                    if completion_step is None:
                        completion_step = event["user_step"]
        elif event_type == "USER_PUBLIC_STATE":
            if data.get("label") == "USER_PAUSED":
                user_paused_count += 1
            elif data.get("label") == "USER_STUCK":
                user_stuck_count += 1
        elif event_type == "USER_ACTION_COMPLETED":
            action = data.get("action")
            if isinstance(action, str):
                action_counts["USER"][action] += 1
            if data.get("action") == "ITEM_DETAIL_REQUEST":
                item_detail_request_count += 1
                canonical_profile_access_counts["ITEM_DETAIL"] += 1
        elif event_type == "ADVISOR_ACTION_COMPLETED":
            action = data.get("action")
            if isinstance(action, str):
                action_counts["ADVISOR"][action] += 1
            origin = data.get("selection_origin")
            if isinstance(origin, str):
                advisor_selection_origin_counts[origin] += 1
            advisor_redundant_action_count += bool(data.get("redundant"))
            advisor_productive_action_count += bool(data.get("productive"))
            advisor_productivity_dimension_counts["productive"] += bool(
                data.get("productive")
            )
            advisor_productivity_dimension_counts["redundant"] += bool(
                data.get("redundant")
            )
            _add_selector_decision_cost(
                decision_cost_by_applied_action,
                str(action or "UNKNOWN"),
                data.get("decision_usage", {}),
            )
            _add_selector_decision_cost(
                decision_cost_by_selection_origin,
                str(origin or "UNKNOWN"),
                data.get("decision_usage", {}),
            )
            effort = data.get("interaction_effort_units")
            if isinstance(effort, (int, float)) and not isinstance(effort, bool):
                advisor_interaction_effort_units += effort
            if action == "PREFERENCE_ELICITATION":
                canonical_profile_access_counts[action] += 1
            result = data.get("result", {})
            trigger = data.get("advisor_trigger", {})
            if not isinstance(trigger, dict):
                trigger = {}
            trigger_name = "/".join([
                str(trigger.get("trigger_type", "UNKNOWN")),
                str(trigger.get("request_reason") or "NONE"),
            ])
            if (
                isinstance(result, dict)
                and result.get("same_state_refusal")
            ):
                advisor_k2_refusal_by_origin_and_trigger[
                    f"{str(origin or 'UNKNOWN')}/{trigger_name}"
                ] += 1
            if action == "PREFERENCE_ELICITATION":
                preference_question_count += 1
            if action == "GUIDED_REVIEW":
                diagnostic = data.get("guide_first_book_diagnostic")
                if isinstance(diagnostic, dict):
                    guided_review_first_book_diagnostics.append(diagnostic)
                guide_productivity = data.get("guide_productivity", {})
                if isinstance(guide_productivity, dict):
                    for dimension, value in guide_productivity.items():
                        advisor_productivity_dimension_counts[
                            f"GUIDED_REVIEW.{dimension}"
                        ] += bool(value)
                    guided_review_evidence_progress_count += bool(
                        guide_productivity.get("evidence_progress")
                    )
                    guided_review_queue_progress_count += bool(
                        guide_productivity.get("queue_progress")
                    )
                    guided_review_next_book_progress_count += bool(
                        guide_productivity.get("next_book_progress")
                    )
                    guided_review_disclosure_only_count += bool(
                        guide_productivity.get("evidence_progress")
                        and not guide_productivity.get("next_book_progress")
                    )
                    guided_review_status_progress_count += bool(
                        guide_productivity.get("status_progress")
                    )
                    guided_review_first_orientation_count += bool(
                        guide_productivity.get("first_orientation")
                    )
                    guided_review_cosmetic_count += bool(
                        guide_productivity.get("cosmetic")
                    )
                    guided_review_evidence_redundant_count += bool(
                        guide_productivity.get("evidence_redundant")
                    )
                    guided_review_queue_redundant_count += bool(
                        guide_productivity.get("queue_redundant")
                    )
                for disclosure in data.get("revealed_book_facts", []):
                    if not isinstance(disclosure, dict):
                        continue
                    facts = disclosure.get("disclosed_features", disclosure.get(
                        "new_visible_evidence",
                        {},
                    ))
                    if isinstance(facts, dict):
                        guided_review_disclosed_feature_count += len(facts)
                for change in data.get("book_status_changes", []):
                    if not isinstance(change, dict):
                        continue
                    before = change.get("before")
                    after = change.get("after")
                    if isinstance(before, str) and isinstance(after, str):
                        book_status_transition_counts[f"{before}->{after}"] += 1
            if action == "QUERY_REFORMULATION":
                if data.get("query_outcome") == "NEW":
                    query_new_count += 1
                elif data.get("query_outcome") == "REDUNDANT":
                    query_redundant_count += 1
        elif event_type == "ADVISOR_ACTION_SELECTED":
            advisor_selection_count += 1
            selector_truncated_attempt_count += data.get(
                "selector_truncated_attempt_count",
                0,
            )
            action = data.get("action")
            trigger = data.get("advisor_trigger", {})
            if not isinstance(trigger, dict):
                trigger = {}
            trigger_name = "/".join([
                str(trigger.get("trigger_type", data.get("trigger_type", "UNKNOWN"))),
                str(trigger.get("request_reason", data.get("request_reason") or "NONE")),
            ])
            advisor_trigger_counts[trigger_name] += 1
            planner = data.get("planner", {})
            if not isinstance(planner, dict):
                planner = {}
            planner_output = planner.get("output")
            if not isinstance(planner_output, dict):
                planner_output = data.get("planner_proposal", {})
            planned_action = (
                planner_output.get("action")
                if isinstance(planner_output, dict)
                else None
            )
            if not isinstance(planned_action, str) and planner.get(
                "validation_status"
            ) == "INVALID":
                planned_action = "INVALID_PLANNER"
            if isinstance(planned_action, str) and isinstance(action, str):
                planned_vs_executed_action_counts[
                    f"{planned_action}->{action}"
                ] += 1
            if planner.get("validation_status") == "INVALID":
                invalidity_by_role_and_trigger[
                    f"PLANNER/{trigger_name}"
                ] += 1
            specialists = data.get("specialists", {})
            guide_specialist = (
                specialists.get("guide") if isinstance(specialists, dict) else None
            )
            if isinstance(guide_specialist, dict) and guide_specialist.get(
                "validation_status"
            ) == "INVALID":
                invalidity_by_role_and_trigger[
                    f"GUIDE_SPECIALIST/{trigger_name}"
                ] += 1
            intent_audit = data.get("guide_intent_audit")
            if isinstance(intent_audit, dict) and isinstance(
                intent_audit.get("status"), str
            ):
                guide_intent_audit_counts[intent_audit["status"]] += 1
                avoidable_confirmation_count = intent_audit.get(
                    "avoidable_confirmation_count", 0,
                )
                if (
                    isinstance(avoidable_confirmation_count, int)
                    and not isinstance(avoidable_confirmation_count, bool)
                    and avoidable_confirmation_count > 0
                ):
                    guide_avoidable_confirmation_count += (
                        avoidable_confirmation_count
                    )
                    guide_avoidable_confirmation_decision_count += 1
            failure_origin = data.get("failure_origin")
            if data.get("selector_validation_reason") == "REFUSAL" and isinstance(
                failure_origin, str
            ):
                content_refusal_by_origin[failure_origin] += 1
                content_refusal_by_origin_and_trigger[
                    f"{failure_origin}/{trigger_name}"
                ] += 1
            origin = data.get("selection_origin", "UNKNOWN")
            _add_selector_decision_cost(
                selector_cost_by_selection_origin,
                str(origin),
                data.get("selector_decision_usage", {}),
            )
            if isinstance(action, str):
                advisor_selection_counts[action] = (
                    advisor_selection_counts.get(action, 0) + 1
                )
            for valid_action in data.get("valid_actions", []):
                if isinstance(valid_action, str):
                    action_menu_counts[valid_action] += 1
            if data.get("selection_mode") == "FORCED":
                forced_advisor_selection_count += 1
            elif data.get("selection_mode") == "DISCRETIONARY":
                discretionary_advisor_selection_count += 1
            silence_kind = data.get("silence_kind")
            if silence_kind is None and action == "STAY_SILENT":
                # Pre-C7 traces have no explicit label; infer only from their
                # recorded failure origin, never from the selected action.
                silence_kind = {
                    "PLANNER": "INVALID_PLANNER_FALLBACK",
                    "GUIDE_SPECIALIST": "INVALID_GUIDE_SPECIALIST_FALLBACK",
                }.get(failure_origin, "DELIBERATE_STAY_SILENT")
            if silence_kind == "DELIBERATE_STAY_SILENT":
                deliberate_stay_silent_count += 1
            elif silence_kind == "INVALID_PLANNER_FALLBACK":
                invalid_planner_fallback_count += 1
            elif silence_kind == "INVALID_GUIDE_SPECIALIST_FALLBACK":
                invalid_guide_specialist_fallback_count += 1
            validation_attempts = data.get("selector_validation_attempts", [])
            if isinstance(validation_attempts, list):
                selector_validation_attempt_count += len(validation_attempts)
                for attempt_index, attempt in enumerate(validation_attempts):
                    if not isinstance(attempt, dict):
                        continue
                    _add_selector_attempt_cost(
                        selector_cost_by_attempt_stage,
                        attempt.get(
                            "stage",
                            "INITIAL_SELECTION" if attempt_index == 0 else "UNKNOWN_STAGE",
                        ),
                        attempt,
                    )
                    _add_selector_attempt_cost(
                        selector_cost_by_outcome,
                        "INVALID_ATTEMPT"
                        if attempt.get("validation_status") == "INVALID"
                        else "VALID_ATTEMPT",
                        attempt,
                    )
                    if attempt.get("validation_status") != "INVALID":
                        continue
                    selector_invalid_attempt_count += 1
                    for reason in attempt.get("validation_violations", []):
                        if isinstance(reason, str):
                            selector_validation_reason_counts[reason] += 1
            for attempt in validation_attempts:
                if isinstance(action, str):
                    _add_selector_attempt_cost(
                        selector_cost_by_applied_action,
                        action,
                        attempt,
                    )
            parameter_modes = (
                data.get("feature_selection_mode"),
                data.get("guide_order_selection_mode"),
            )
            if "FORCED" in parameter_modes:
                forced_parameter_selection_count += 1
            if "DISCRETIONARY" in parameter_modes:
                discretionary_parameter_selection_count += 1
        elif event_type == "ITEM_DETAIL_UNANSWERED":
            forced_unanswered_count += 1
            phase = str(data.get("phase", "UNKNOWN"))
            failure_origin = data.get("failure_origin", "ITEM_DETAIL_SPECIALIST")
            if isinstance(failure_origin, str):
                invalidity_by_role_and_trigger[
                    f"{failure_origin}/ITEM_DETAIL/{phase}"
                ] += 1
                if data.get("failure_reason") == "REFUSAL":
                    content_refusal_by_origin[failure_origin] += 1
                    content_refusal_by_origin_and_trigger[
                        f"{failure_origin}/ITEM_DETAIL/{phase}"
                    ] += 1
        elif event_type == "GUIDED_REVIEW_ORDER_CREATED":
            guided_review_order_creation_count += 1
        elif event_type == "GUIDED_REVIEW_EMPTY":
            empty_guided_review_count += 1
        elif event_type == "GUIDED_REVIEW_ORDER_APPLIED":
            guided_review_order_application_count += 1
            applied_after = data.get("applied_after_advisor_action")
            if isinstance(applied_after, str):
                guided_review_application_after_action_counts[applied_after] += 1
            guided_review_applied_evidence_count += sum(
                bool(evidence)
                for evidence in data.get("new_evidence", {}).values()
            )
        elif event_type == "CONSTRAINT_FILTER_APPLIED":
            action_counts["ENVIRONMENT"]["CONSTRAINT_FILTER"] += 1
            canonical_profile_access_counts["CONSTRAINT_FILTER"] += 1
            constraint_filter_application_count += 1
            records = books_by_request.get(event["request_id"], {})
            for filtered_book in data.get("filtered_books", []):
                book = records.get(filtered_book.get("book_id"))
                if book is not None:
                    filtered_request_keys.add(
                        (event["request_id"], book["key"])
                    )
        elif event_type == "QUERY_REFORMULATED":
            reformulation_count += 1
        elif event_type == "REFORMULATION_CONTINUITY":
            reformulation_continuity.append(deepcopy(data))
        elif event_type == "SESSION_ENDED":
            abandonment_reason = data.get("abandonment_reason")
            choice_terminal_reason = data.get("choice_terminal_reason")

    selected_utilities = []
    selected_canonical_correctness = []
    constraint_violations = 0
    selected_unknown_constraint_count = 0
    selected_books_with_unknown_constraints = 0
    for selection in selected_choice_attempts:
        request_id = selection["request_id"]
        book_id = selection["book_id"]
        book = books_by_request.get(request_id, {}).get(book_id)
        if book is None:
            continue
        utility = _full_profile_utility(book["features"], latent_preferences)
        if utility is not None:
            selected_utilities.append(utility)
        acceptance_k = selection.get("acceptance_k")
        selected_canonical_correctness.append(
            utility is not None
            and isinstance(acceptance_k, int)
            and utility > acceptance_k / len(FEATURE_DOMAINS)
        )
        if book["advisor_constraint_violations"]:
            constraint_violations += 1
        unknown_constraints = sum(
            assessment.get("outcome") == "UNKNOWN"
            for assessment in book.get("constraint_assessments", [])
            if isinstance(assessment, dict)
        )
        selected_unknown_constraint_count += unknown_constraints
        selected_books_with_unknown_constraints += bool(unknown_constraints)

    if not selected_choice_attempts:
        selection_quality = "NO_CHOICE"
    elif all(selected_canonical_correctness):
        selection_quality = "ALL_CORRECT"
    elif not any(selected_canonical_correctness):
        selection_quality = "ALL_INCORRECT"
    else:
        selection_quality = "MIXED"

    eligible_request_keys = active_request_keys - filtered_request_keys
    eligible_keys = {key for _, key in eligible_request_keys}
    final_eligible_keys = set()
    if final_request is not None:
        final_eligible_keys = {
            key
            for request_id, key in eligible_request_keys
            if request_id == final_request
        }

    usage = run["usage"]
    shared_preparation_usage = _rebuild_usage(
        usage.get("shared_preparation", {}),
    )
    raw_lazy_environment_usage = usage.get("shared_lazy_environment", {})
    shared_lazy_environment_usage = (
        _rebuild_usage(raw_lazy_environment_usage)
        if raw_lazy_environment_usage else usage_snapshot([], [])
    )
    raw_condition_usage = usage.get("condition_execution", {})
    condition_usage = _rebuild_usage(raw_condition_usage)
    raw_paid_shared_lazy_environment_usage = usage.get(
        "paid_shared_lazy_environment", {},
    )
    paid_shared_lazy_environment_usage = (
        _rebuild_usage(raw_paid_shared_lazy_environment_usage, paid=True)
        if raw_paid_shared_lazy_environment_usage else usage_snapshot([], [])
    )
    raw_paid_condition_usage = usage.get("paid_condition_execution")
    paid_condition_usage = _rebuild_usage(
        (
            raw_paid_condition_usage
            if isinstance(raw_paid_condition_usage, dict)
            else raw_condition_usage
        ),
        paid=True,
    )
    raw_paid_usage = usage.get("actually_paid", {})
    paid_usage = _rebuild_usage(
        raw_paid_usage if isinstance(raw_paid_usage, dict) else raw_condition_usage,
        paid=True,
    )
    episode_modeled_cost = usage_cost_totals([
        shared_preparation_usage,
        shared_lazy_environment_usage,
        condition_usage,
    ])
    episode_paid_cost = usage_cost_totals([
        _rebuild_usage(usage.get("shared_preparation", {}), paid=True),
        paid_usage,
    ])
    shortlisted_before_reformulation_count = sum(
        len(record.get("shortlisted_book_ids_before", []))
        for record in reformulation_continuity
    )
    shortlist_retained_after_reformulation_count = sum(
        len(record.get("retained_shortlist_ids", []))
        for record in reformulation_continuity
    )
    final_book_states = run.get("final_state", {}).get(
        "final_user_state", {}
    ).get("book_states", {})
    final_book_status_counts = Counter()
    active_final_book_status_counts = Counter()
    if isinstance(final_book_states, dict):
        for book_state in final_book_states.values():
            if not isinstance(book_state, dict):
                continue
            status = book_state.get("status")
            if isinstance(status, str):
                final_book_status_counts[status] += 1
                if not book_state.get("hard_constraint_violated", False):
                    active_final_book_status_counts[status] += 1
    observed_acceptance_k = (
        next(iter(observed_acceptance_k_values))
        if len(observed_acceptance_k_values) == 1
        else None
    )
    model1_outcomes = _model1_selection_outcomes(
        terminal_outcome=run["terminal_status"],
        selected_choice_attempts=selected_choice_attempts,
        books_by_request=books_by_request,
        latent_preferences=latent_preferences,
        observed_acceptance_k=observed_acceptance_k,
    )
    return {
        "terminal_outcome": run["terminal_status"],
        "choice_completed": run["terminal_status"] == "CHOSEN",
        "selected_book_count": len(selected),
        "selection_quality": selection_quality,
        "selected_book_utility": mean(selected_utilities) if selected_utilities else None,
        "selected_book_min_utility": min(selected_utilities) if selected_utilities else None,
        "selected_book_canonical_mean_utility": (
            mean(selected_utilities) if selected_utilities else None
        ),
        "selected_book_canonical_min_utility": (
            min(selected_utilities) if selected_utilities else None
        ),
        "selected_book_perceived_utility": (
            mean(selected_perceived_utilities)
            if selected_perceived_utilities
            else None
        ),
        "time_to_choice_steps": completion_step,
        "first_choice_attempt_step": first_choice_attempt_step,
        "first_selection_step": completion_step,
        "robust_accept_count": robust_accept_count,
        "forced_accept_count": forced_accept_count,
        "correct_completion_robust_only": model1_outcomes[
            "correct_completion_robust_only"
        ],
        "correct_completion_total": model1_outcomes["correct_completion_total"],
        "model1_outcomes": model1_outcomes,
        "abandonment_reason": abandonment_reason,
        "choice_terminal_reason": choice_terminal_reason,
        "user_decision_steps": max(
            (event["user_step"] for event in events),
            default=0,
        ),
        "interaction_effort_units": run.get("final_state", {}).get(
            "interaction_effort_units"
        ),
        "attention_exhausted": (
            run.get("final_state", {}).get("search_willingness") == 0.0
        ),
        "cognitive_processing_count": cognitive_processing_count,
        "cumulative_cognitive_units": cumulative_cognitive_units,
        "choice_deferral_count": choice_deferrals,
        "user_paused_count": user_paused_count,
        "user_stuck_count": user_stuck_count,
        "shortlist_process_count": shortlist_process_count,
        "shortlisted_book_count": len(shortlisted_book_ids),
        "advisor_selection_count": advisor_selection_count,
        "forced_advisor_selection_count": forced_advisor_selection_count,
        "discretionary_advisor_selection_count": (
            discretionary_advisor_selection_count
        ),
        "deliberate_stay_silent_count": deliberate_stay_silent_count,
        "invalid_planner_fallback_count": invalid_planner_fallback_count,
        "invalid_guide_specialist_fallback_count": invalid_guide_specialist_fallback_count,
        "selector_validation_attempt_count": selector_validation_attempt_count,
        "selector_invalid_attempt_count": selector_invalid_attempt_count,
        "selector_truncated_attempt_count": selector_truncated_attempt_count,
        "selector_validation_reason_counts": dict(
            sorted(selector_validation_reason_counts.items())
        ),
        "invalidity_by_role_and_trigger": dict(
            sorted(invalidity_by_role_and_trigger.items())
        ),
        "content_refusal_by_origin": dict(
            sorted(content_refusal_by_origin.items())
        ),
        "content_refusal_by_origin_and_trigger": dict(
            sorted(content_refusal_by_origin_and_trigger.items())
        ),
        "advisor_k2_refusal_by_origin_and_trigger": dict(
            sorted(advisor_k2_refusal_by_origin_and_trigger.items())
        ),
        "planned_vs_executed_action_counts": dict(
            sorted(planned_vs_executed_action_counts.items())
        ),
        "guide_intent_audit_counts": dict(sorted(guide_intent_audit_counts.items())),
        "guide_avoidable_confirmation_count": guide_avoidable_confirmation_count,
        "guide_avoidable_confirmation_decision_count": (
            guide_avoidable_confirmation_decision_count
        ),
        "forced_unanswered_count": forced_unanswered_count,
        "selector_cost_by_attempt_stage": selector_cost_by_attempt_stage,
        "selector_cost_by_outcome": selector_cost_by_outcome,
        "selector_cost_by_applied_action": selector_cost_by_applied_action,
        "selector_cost_by_selection_origin": selector_cost_by_selection_origin,
        "decision_cost_by_applied_action": decision_cost_by_applied_action,
        "decision_cost_by_selection_origin": decision_cost_by_selection_origin,
        "forced_parameter_selection_count": forced_parameter_selection_count,
        "discretionary_parameter_selection_count": discretionary_parameter_selection_count,
        "guided_review_order_creation_count": guided_review_order_creation_count,
        "empty_guided_review_count": empty_guided_review_count,
        "guided_review_order_application_count": guided_review_order_application_count,
        "guided_review_next_book_change_rate": (
            guided_review_next_book_progress_count / action_counts["ADVISOR"]["GUIDED_REVIEW"]
            if action_counts["ADVISOR"]["GUIDED_REVIEW"] else None
        ),
        "guided_review_disclosure_only_count": guided_review_disclosure_only_count,
        "guided_review_disclosure_only_rate": (
            guided_review_disclosure_only_count / action_counts["ADVISOR"]["GUIDED_REVIEW"]
            if action_counts["ADVISOR"]["GUIDED_REVIEW"] else None
        ),
        "guided_review_application_after_action_counts": dict(
            sorted(guided_review_application_after_action_counts.items())
        ),
        "guided_review_applied_evidence_count": (
            guided_review_applied_evidence_count
        ),
        "guided_review_disclosed_feature_count": (
            guided_review_disclosed_feature_count
        ),
        "guided_review_evidence_progress_count": (
            guided_review_evidence_progress_count
        ),
        "guided_review_queue_progress_count": guided_review_queue_progress_count,
        "guided_review_next_book_progress_count": (
            guided_review_next_book_progress_count
        ),
        "guided_review_status_progress_count": guided_review_status_progress_count,
        "guided_review_first_orientation_count": (
            guided_review_first_orientation_count
        ),
        "guided_review_cosmetic_count": guided_review_cosmetic_count,
        "guided_review_evidence_redundant_count": (
            guided_review_evidence_redundant_count
        ),
        "guided_review_queue_redundant_count": (
            guided_review_queue_redundant_count
        ),
        "guided_review_first_book_diagnostics": (
            guided_review_first_book_diagnostics
        ),
        "advisor_action_observations": advisor_action_observations,
        "item_detail_observations": item_detail_observations,
        "advisor_redundant_action_count": advisor_redundant_action_count,
        "advisor_productive_action_count": advisor_productive_action_count,
        "advisor_interaction_effort_units": advisor_interaction_effort_units,
        "advisor_selection_origin_counts": dict(
            sorted(advisor_selection_origin_counts.items())
        ),
        "advisor_trigger_counts": dict(sorted(advisor_trigger_counts.items())),
        "advisor_productivity_dimension_counts": dict(
            sorted(advisor_productivity_dimension_counts.items())
        ),
        "book_status_transition_counts": dict(
            sorted(book_status_transition_counts.items())
        ),
        "query_new_count": query_new_count,
        "query_redundant_count": query_redundant_count,
        "advisor_selection_counts": advisor_selection_counts,
        "action_counts": {
            actor: dict(sorted(counts.items()))
            for actor, counts in action_counts.items()
        },
        "action_menu_counts": dict(sorted(action_menu_counts.items())),
        "canonical_profile_access_counts": dict(
            sorted(canonical_profile_access_counts.items())
        ),
        "preference_question_count": preference_question_count,
        "visible_message_count": visible_message_count,
        "visible_word_count": visible_word_count,
        "user_visible_word_count": user_visible_word_count,
        "interaction_message_counts": interaction_counts,
        "preference_elicitation_question_count": interaction_counts.get(
            "PREFERENCE_ELICITATION_QUESTION",
            0,
        ),
        "preference_elicitation_answer_count": interaction_counts.get(
            "PREFERENCE_ELICITATION_ANSWER",
            0,
        ),
        "item_detail_question_count": interaction_counts.get(
            "ITEM_DETAIL_REQUEST",
            0,
        ),
        "item_detail_answer_count": interaction_counts.get(
            "ITEM_DETAIL_RESPONSE",
            0,
        ),
        "item_detail_request_count": item_detail_request_count,
        "semantic_books_processed": len(processed_keys),
        "exposures_processed": processed_exposure_count,
        "duplicate_exposures_processed": duplicate_exposure_count,
        "reformulation_count": reformulation_count,
        "reformulation_continuity": reformulation_continuity,
        "shortlisted_before_reformulation_count": (
            shortlisted_before_reformulation_count
        ),
        "shortlist_retained_after_reformulation_count": (
            shortlist_retained_after_reformulation_count
        ),
        "shortlist_retention_rate_after_reformulation": (
            shortlist_retained_after_reformulation_count
            / shortlisted_before_reformulation_count
            if shortlisted_before_reformulation_count
            else None
        ),
        "repeated_book_without_effective_evidence_count": sum(
            len(record.get(
                "repeated_book_ids_without_effective_evidence", []
            ))
            for record in reformulation_continuity
        ),
        "set_aside_reopened_by_new_evidence_count": sum(
            len(record.get("set_aside_reopened_book_ids", []))
            for record in reformulation_continuity
        ),
        "recommended_book_count": len(recommended_request_keys),
        "recommended_constraint_violation_count": len(
            violating_request_keys
        ),
        "recommended_constraint_violation_rate": (
            len(violating_request_keys) / len(recommended_request_keys)
            if recommended_request_keys
            else None
        ),
        "constraint_filter_application_count": (
            constraint_filter_application_count
        ),
        "constraint_filtered_book_count": len(filtered_request_keys),
        "constraint_filter_coverage": (
            len(filtered_request_keys) / len(violating_request_keys)
            if violating_request_keys
            else None
        ),
        "constraint_violation_count": constraint_violations,
        "selected_unknown_constraint_count": selected_unknown_constraint_count,
        "selected_books_with_unknown_constraints": (
            selected_books_with_unknown_constraints
        ),
        "constraint_violation_rate": (
            constraint_violations / len(selected) if selected else None
        ),
        "opg": len(processed_keys) / len(eligible_keys) if eligible_keys else None,
        "opg_final": (
            len(processed_keys.intersection(final_eligible_keys))
            / len(final_eligible_keys)
            if final_eligible_keys
            else None
        ),
        "final_book_status_counts": dict(sorted(final_book_status_counts.items())),
        "active_final_book_status_counts": dict(
            sorted(active_final_book_status_counts.items())
        ),
        "llm_call_count": _usage_value(condition_usage, "llm_call_count"),
        "llm_total_tokens": _usage_value(condition_usage, "llm_total_tokens"),
        "llm_duration_seconds": _usage_value(
            condition_usage,
            "llm_duration_seconds",
        ),
        "modeled_policy_cost_usd": _usage_value(
            condition_usage,
            "llm_cost_usd",
        ),
        "modeled_policy_input_cost_usd": _usage_value(
            condition_usage,
            "llm_input_cost_usd",
        ),
        "modeled_policy_output_cost_usd": _usage_value(
            condition_usage,
            "llm_output_cost_usd",
        ),
        "modeled_policy_total_cost_usd": (
            _usage_value(condition_usage, "llm_total_cost_usd")
            if _usage_value(condition_usage, "llm_total_cost_usd") is not None
            else _usage_value(condition_usage, "llm_cost_usd")
        ),
        # Kept temporarily for existing result readers; it is the modeled cost.
        "llm_cost_usd": _usage_value(condition_usage, "llm_cost_usd"),
        "shared_lazy_environment_cost_usd": _usage_value(
            shared_lazy_environment_usage, "llm_cost_usd",
        ),
        "shared_lazy_environment_total_cost_usd": _usage_value(
            shared_lazy_environment_usage, "llm_total_cost_usd",
        ),
        "shared_lazy_environment_unit_count": len(
            usage.get("shared_lazy_environment", {}).get("units", [])
        ) if isinstance(usage.get("shared_lazy_environment"), dict) else 0,
        "paid_shared_lazy_environment_cost_usd": _usage_value(
            paid_shared_lazy_environment_usage, "llm_cost_usd",
        ),
        "paid_shared_lazy_environment_total_cost_usd": _usage_value(
            paid_shared_lazy_environment_usage, "llm_total_cost_usd",
        ),
        "cache_hit_count": _usage_value(condition_usage, "cache_hit_count"),
        "cache_miss_count": _usage_value(condition_usage, "cache_miss_count"),
        "actually_paid_cost_usd": _usage_value(paid_usage, "llm_cost_usd"),
        "actually_paid_input_cost_usd": _usage_value(
            paid_usage,
            "llm_input_cost_usd",
        ),
        "actually_paid_output_cost_usd": _usage_value(
            paid_usage,
            "llm_output_cost_usd",
        ),
        "actually_paid_total_cost_usd": (
            _usage_value(paid_usage, "llm_total_cost_usd")
            if _usage_value(paid_usage, "llm_total_cost_usd") is not None
            else _usage_value(paid_usage, "llm_cost_usd")
        ),
        "episode_modeled_cost": episode_modeled_cost,
        "episode_paid_cost": episode_paid_cost,
        "llm_usage_by_actor": _usage_breakdown(condition_usage, "llm_by_actor"),
        "llm_usage_by_task": _usage_breakdown(condition_usage, "llm_by_task"),
        "paid_llm_usage_by_actor": _usage_breakdown(paid_usage, "llm_by_actor"),
        "paid_llm_usage_by_task": _usage_breakdown(paid_usage, "llm_by_task"),
        "shared_preparation_llm_usage_by_task": _usage_breakdown(
            shared_preparation_usage,
            "llm_by_task",
        ),
        "paid_shared_preparation_llm_usage_by_task": _usage_breakdown(
            _rebuild_usage(usage.get("shared_preparation", {}), paid=True),
            "llm_by_task",
        ),
        "shared_lazy_environment_llm_usage_by_task": _usage_breakdown(
            shared_lazy_environment_usage,
            "llm_by_task",
        ),
        "paid_shared_lazy_environment_llm_usage_by_task": _usage_breakdown(
            paid_shared_lazy_environment_usage,
            "llm_by_task",
        ),
        "paid_condition_execution_llm_usage_by_task": _usage_breakdown(
            paid_condition_usage,
            "llm_by_task",
        ),
    }


def calculate_condition_metrics(runs, episodes_by_id=None):
    """Aggregate the primary completion outcome over one condition's runs."""
    run_metrics = [calculate_run_metrics(run) for run in runs]
    if not run_metrics:
        cost = _condition_cost_report([], [])
        cost["layers"] = _cost_layers({}, {}, {}, {})
        return {
            "session_count": 0,
            "technical_error_count": 0,
            "choice_completion_rate": None,
            "correct_completion_robust_only_rate": None,
            "correct_completion_total_rate": None,
            "model1_outcomes": {
                "primary_outcome": "CORRECT_COMPLETION_ROBUST_ONLY",
                "correct_completion_robust_only_rate": None,
                "correct_completion_total_rate": None,
            },
            "poststratified_model1": {
                "applicable": False,
                "reason": "NOT_LLM_ONLY_CONDITION",
            },
            "cognitive_processing_count": 0,
            "cumulative_cognitive_units": 0,
            "completion_by_step": {},
            "abandonment_reason_counts": {},
            "guided_review_order_creation_count": 0,
            "empty_guided_review_count": 0,
            "guided_review_order_application_count": 0,
            "guided_review_application_after_action_counts": {},
            "guided_review_applied_evidence_count": 0,
            "guided_review_disclosed_feature_count": 0,
            "guided_review_evidence_progress_count": 0,
            "guided_review_queue_progress_count": 0,
            "guided_review_next_book_progress_count": 0,
            "guided_review_next_book_change_rate": None,
            "guided_review_disclosure_only_count": 0,
            "guided_review_disclosure_only_rate": None,
            "guided_review_status_progress_count": 0,
            "guided_review_first_orientation_count": 0,
            "guided_review_cosmetic_count": 0,
            "guided_review_evidence_redundant_count": 0,
            "guided_review_queue_redundant_count": 0,
            "guided_review_first_book_diagnostics": [],
            "advisor_action_observations": [],
            "item_detail_observations": [],
            "selector_validation_attempt_count": 0,
            "selector_invalid_attempt_count": 0,
            "selector_truncated_attempt_count": 0,
            "selector_validation_reason_counts": {},
            "invalidity_by_role_and_trigger": {},
            "content_refusal_by_origin": {},
            "content_refusal_by_origin_and_trigger": {},
            "advisor_k2_refusal_by_origin_and_trigger": {},
            "planned_vs_executed_action_counts": {},
            "guide_intent_audit_counts": {},
            "guide_avoidable_confirmation_count": 0,
            "guide_avoidable_confirmation_decision_count": 0,
            "forced_unanswered_count": 0,
            "selector_cost_by_attempt_stage": {},
            "selector_cost_by_outcome": {},
            "selector_cost_by_applied_action": {},
            "selector_cost_by_selection_origin": {},
            "decision_cost_by_applied_action": {},
            "decision_cost_by_selection_origin": {},
            "deliberate_stay_silent_count": 0,
            "invalid_planner_fallback_count": 0,
            "invalid_guide_specialist_fallback_count": 0,
            "llm_by_actor": {},
            "llm_by_task": {},
            "paid_llm_by_actor": {},
            "paid_llm_by_task": {},
            "cost": cost,
            "advisor_redundant_action_count": 0,
            "advisor_productive_action_count": 0,
            "advisor_interaction_effort_units": 0,
            "advisor_selection_origin_counts": {},
            "advisor_trigger_counts": {},
            "advisor_productivity_dimension_counts": {},
            "book_status_transition_counts": {},
            "query_new_count": 0,
            "query_redundant_count": 0,
            "reformulation_continuity": {
                "round_count": 0,
                "shortlisted_before_count": 0,
                "retained_shortlist_count": 0,
                "shortlist_retention_rate": None,
                "repeated_book_without_effective_evidence_count": 0,
                "set_aside_reopened_by_new_evidence_count": 0,
            },
            "run_metrics": [],
        }
    valid_metrics = [
        metrics
        for metrics in run_metrics
        if metrics["terminal_outcome"] != "ERROR"
    ]
    max_steps = max(
        (metrics["user_decision_steps"] for metrics in valid_metrics),
        default=0,
    )
    continuity_records = [
        record
        for metrics in run_metrics
        for record in metrics["reformulation_continuity"]
    ]
    shortlisted_before = sum(
        len(record.get("shortlisted_book_ids_before", []))
        for record in continuity_records
    )
    retained_shortlists = sum(
        len(record.get("retained_shortlist_ids", []))
        for record in continuity_records
    )
    metrics = {
        "session_count": len(run_metrics),
        "technical_error_count": len(run_metrics) - len(valid_metrics),
        "choice_completion_rate": (
            mean(metrics["choice_completed"] for metrics in valid_metrics)
            if valid_metrics
            else None
        ),
        "completion_by_step": {
            str(step): mean(
                metrics["choice_completed"]
                and metrics["time_to_choice_steps"] is not None
                and metrics["time_to_choice_steps"] <= step
                for metrics in valid_metrics
            )
            for step in range(1, max_steps + 1)
        },
        "abandonment_reason_counts": dict(sorted(
            Counter(
                metrics["abandonment_reason"]
                for metrics in valid_metrics
                if metrics["abandonment_reason"]
            ).items()
        )),
        "cognitive_processing_count": sum(
            item["cognitive_processing_count"] for item in run_metrics
        ),
        "cumulative_cognitive_units": sum(
            item["cumulative_cognitive_units"] for item in run_metrics
        ),
        "guided_review_order_creation_count": sum(
            metrics["guided_review_order_creation_count"]
            for metrics in run_metrics
        ),
        "empty_guided_review_count": sum(
            metrics["empty_guided_review_count"]
            for metrics in run_metrics
        ),
        "guided_review_order_application_count": sum(
            metrics["guided_review_order_application_count"]
            for metrics in run_metrics
        ),
        "guided_review_application_after_action_counts": {
            action: sum(
                item["guided_review_application_after_action_counts"].get(
                    action,
                    0,
                )
                for item in run_metrics
            )
            for action in sorted({
                action
                for item in run_metrics
                for action in item[
                    "guided_review_application_after_action_counts"
                ]
            })
        },
        "guided_review_applied_evidence_count": sum(
            metrics["guided_review_applied_evidence_count"]
            for metrics in run_metrics
        ),
        "guided_review_disclosed_feature_count": sum(
            metrics["guided_review_disclosed_feature_count"]
            for metrics in run_metrics
        ),
        "guided_review_evidence_progress_count": sum(
            metrics["guided_review_evidence_progress_count"]
            for metrics in run_metrics
        ),
        "guided_review_queue_progress_count": sum(
            metrics["guided_review_queue_progress_count"]
            for metrics in run_metrics
        ),
        "guided_review_next_book_progress_count": sum(
            metrics["guided_review_next_book_progress_count"]
            for metrics in run_metrics
        ),
        "guided_review_disclosure_only_count": sum(
            metrics["guided_review_disclosure_only_count"]
            for metrics in run_metrics
        ),
        "guided_review_status_progress_count": sum(
            metrics["guided_review_status_progress_count"]
            for metrics in run_metrics
        ),
        "guided_review_first_orientation_count": sum(
            metrics["guided_review_first_orientation_count"]
            for metrics in run_metrics
        ),
        "guided_review_cosmetic_count": sum(
            metrics["guided_review_cosmetic_count"]
            for metrics in run_metrics
        ),
        "guided_review_evidence_redundant_count": sum(
            metrics["guided_review_evidence_redundant_count"]
            for metrics in run_metrics
        ),
        "guided_review_queue_redundant_count": sum(
            metrics["guided_review_queue_redundant_count"]
            for metrics in run_metrics
        ),
        "guided_review_first_book_diagnostics": [
            diagnostic
            for item in run_metrics
            for diagnostic in item[
                "guided_review_first_book_diagnostics"
            ]
        ],
        "advisor_action_observations": [
            observation
            for item in run_metrics
            for observation in item["advisor_action_observations"]
        ],
        "item_detail_observations": [
            observation
            for item in run_metrics
            for observation in item["item_detail_observations"]
        ],
        "selector_validation_attempt_count": sum(
            metrics["selector_validation_attempt_count"]
            for metrics in run_metrics
        ),
        "selector_invalid_attempt_count": sum(
            metrics["selector_invalid_attempt_count"]
            for metrics in run_metrics
        ),
        "selector_truncated_attempt_count": sum(
            metrics["selector_truncated_attempt_count"]
            for metrics in run_metrics
        ),
        "selector_validation_reason_counts": dict(sorted(
            sum(
                (
                    Counter(item["selector_validation_reason_counts"])
                    for item in run_metrics
                ),
                Counter(),
            ).items()
        )),
        "invalidity_by_role_and_trigger": dict(sorted(
            sum(
                (Counter(item["invalidity_by_role_and_trigger"])
                 for item in run_metrics),
                Counter(),
            ).items()
        )),
        "content_refusal_by_origin": dict(sorted(
            sum(
                (Counter(item["content_refusal_by_origin"]) for item in run_metrics),
                Counter(),
            ).items()
        )),
        "content_refusal_by_origin_and_trigger": dict(sorted(
            sum(
                (
                    Counter(item["content_refusal_by_origin_and_trigger"])
                    for item in run_metrics
                ),
                Counter(),
            ).items()
        )),
        "advisor_k2_refusal_by_origin_and_trigger": dict(sorted(
            sum(
                (
                    Counter(item["advisor_k2_refusal_by_origin_and_trigger"])
                    for item in run_metrics
                ),
                Counter(),
            ).items()
        )),
        "planned_vs_executed_action_counts": dict(sorted(
            sum(
                (Counter(item["planned_vs_executed_action_counts"])
                 for item in run_metrics),
                Counter(),
            ).items()
        )),
        "guide_intent_audit_counts": dict(sorted(
            sum(
                (Counter(item["guide_intent_audit_counts"])
                 for item in run_metrics),
                Counter(),
            ).items()
        )),
        "guide_avoidable_confirmation_count": sum(
            item["guide_avoidable_confirmation_count"]
            for item in run_metrics
        ),
        "guide_avoidable_confirmation_decision_count": sum(
            item["guide_avoidable_confirmation_decision_count"]
            for item in run_metrics
        ),
        "forced_unanswered_count": sum(
            item["forced_unanswered_count"] for item in run_metrics
        ),
        "selector_cost_by_attempt_stage": _sum_cost_buckets(
            run_metrics,
            "selector_cost_by_attempt_stage",
        ),
        "selector_cost_by_outcome": _sum_cost_buckets(
            run_metrics,
            "selector_cost_by_outcome",
        ),
        "selector_cost_by_applied_action": _sum_cost_buckets(
            run_metrics,
            "selector_cost_by_applied_action",
        ),
        "selector_cost_by_selection_origin": _sum_cost_buckets(
            run_metrics,
            "selector_cost_by_selection_origin",
        ),
        "decision_cost_by_applied_action": _sum_cost_buckets(
            run_metrics,
            "decision_cost_by_applied_action",
        ),
        "decision_cost_by_selection_origin": _sum_cost_buckets(
            run_metrics,
            "decision_cost_by_selection_origin",
        ),
        "deliberate_stay_silent_count": sum(
            metrics["deliberate_stay_silent_count"]
            for metrics in run_metrics
        ),
        "invalid_planner_fallback_count": sum(
            metrics["invalid_planner_fallback_count"]
            for metrics in run_metrics
        ),
        "invalid_guide_specialist_fallback_count": sum(
            metrics["invalid_guide_specialist_fallback_count"]
            for metrics in run_metrics
        ),
        "advisor_redundant_action_count": sum(
            metrics["advisor_redundant_action_count"]
            for metrics in run_metrics
        ),
        "advisor_productive_action_count": sum(
            metrics["advisor_productive_action_count"]
            for metrics in run_metrics
        ),
        "advisor_interaction_effort_units": sum(
            metrics["advisor_interaction_effort_units"]
            for metrics in run_metrics
        ),
        "advisor_selection_origin_counts": dict(sorted(
            sum(
                (Counter(item["advisor_selection_origin_counts"])
                 for item in run_metrics),
                Counter(),
            ).items()
        )),
        "advisor_trigger_counts": dict(sorted(
            sum(
                (Counter(item["advisor_trigger_counts"]) for item in run_metrics),
                Counter(),
            ).items()
        )),
        "advisor_productivity_dimension_counts": dict(sorted(
            sum(
                (
                    Counter(item["advisor_productivity_dimension_counts"])
                    for item in run_metrics
                ),
                Counter(),
            ).items()
        )),
        "llm_by_actor": _sum_usage_breakdowns(
            run_metrics,
            "llm_usage_by_actor",
        ),
        "llm_by_task": _sum_usage_breakdowns(
            run_metrics,
            "llm_usage_by_task",
        ),
        "paid_llm_by_actor": _sum_usage_breakdowns(
            run_metrics,
            "paid_llm_usage_by_actor",
        ),
        "paid_llm_by_task": _sum_usage_breakdowns(
            run_metrics,
            "paid_llm_usage_by_task",
        ),
        "cost": _condition_cost_report(runs, run_metrics),
        "book_status_transition_counts": dict(sorted(
            sum(
                (Counter(item["book_status_transition_counts"])
                 for item in run_metrics),
                Counter(),
            ).items()
        )),
        "query_new_count": sum(
            metrics["query_new_count"] for metrics in run_metrics
        ),
        "query_redundant_count": sum(
            metrics["query_redundant_count"] for metrics in run_metrics
        ),
        "reformulation_continuity": {
            "round_count": len(continuity_records),
            "shortlisted_before_count": shortlisted_before,
            "retained_shortlist_count": retained_shortlists,
            "shortlist_retention_rate": (
                retained_shortlists / shortlisted_before
                if shortlisted_before
                else None
            ),
            "repeated_book_without_effective_evidence_count": sum(
                len(record.get(
                    "repeated_book_ids_without_effective_evidence", []
                ))
                for record in continuity_records
            ),
            "set_aside_reopened_by_new_evidence_count": sum(
                len(record.get("set_aside_reopened_book_ids", []))
                for record in continuity_records
            ),
        },
        "run_metrics": run_metrics,
    }
    metrics["cost"]["layers"] = _cost_layers(
        _sum_usage_breakdowns(
            run_metrics,
            "shared_preparation_llm_usage_by_task",
        ),
        metrics["llm_by_task"],
        _sum_usage_breakdowns(
            run_metrics,
            "paid_shared_preparation_llm_usage_by_task",
        ),
        _sum_usage_breakdowns(
            run_metrics,
            "paid_condition_execution_llm_usage_by_task",
        ),
        lazy_environment_by_task=_sum_usage_breakdowns(
            run_metrics,
            "shared_lazy_environment_llm_usage_by_task",
        ),
        paid_lazy_environment_by_task=_sum_usage_breakdowns(
            run_metrics,
            "paid_shared_lazy_environment_llm_usage_by_task",
        ),
    )
    guided_review_count = sum(
        item["action_counts"]["ADVISOR"].get("GUIDED_REVIEW", 0)
        for item in run_metrics
    )
    metrics["guided_review_next_book_change_rate"] = (
        metrics["guided_review_next_book_progress_count"] / guided_review_count
        if guided_review_count
        else None
    )
    metrics["guided_review_disclosure_only_rate"] = (
        metrics["guided_review_disclosure_only_count"] / guided_review_count
        if guided_review_count
        else None
    )
    metrics["model1_outcomes"] = _aggregate_model1_outcomes(
        runs,
        run_metrics,
        episodes_by_id=episodes_by_id,
    )
    metrics["correct_completion_robust_only_rate"] = metrics[
        "model1_outcomes"
    ]["correct_completion_robust_only_rate"]
    metrics["correct_completion_total_rate"] = metrics["model1_outcomes"][
        "correct_completion_total_rate"
    ]
    metrics["poststratified_model1"] = _poststratified_llm_outcomes(
        runs,
        run_metrics,
        episodes_by_id,
    )
    if episodes_by_id is not None:
        missing_episode_ids = [
            run.get("episode_id")
            for run in runs
            if run.get("episode_id") not in episodes_by_id
        ]
        metrics["reachability"] = (
            calculate_reachability_metrics(runs, episodes_by_id)
            if not missing_episode_ids
            else {
                "scope": "OFFLINE_EVALUATION_ONLY",
                "status": "UNAVAILABLE",
                "reason": "MISSING_FROZEN_EPISODE_LINK",
            }
        )
    return metrics


def _percentile(sorted_values, percentile):
    if not sorted_values:
        return None
    index = (len(sorted_values) - 1) * percentile
    lower = int(index)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = index - lower
    return sorted_values[lower] + fraction * (
        sorted_values[upper] - sorted_values[lower]
    )


def _paired_interval(differences, bootstrap_samples=2000):
    if not differences:
        return None
    generator = random.Random(0)
    sample_means = []
    for _ in range(bootstrap_samples):
        sample_means.append(mean(
            differences[generator.randrange(len(differences))]
            for _ in differences
        ))
    sample_means.sort()
    return {
        "method": "PERCENTILE_BOOTSTRAP_OVER_REQUESTS",
        "confidence_level": 0.95,
        "bootstrap_samples": bootstrap_samples,
        "lower": _percentile(sample_means, 0.025),
        "upper": _percentile(sample_means, 0.975),
    }


def calculate_paired_policy_metrics(
    runs_by_policy,
    run_records,
    *,
    baseline_policy="ALWAYS_SILENT",
):
    """Compare policies within request/seed pairs, never treating seeds as N."""
    if baseline_policy not in runs_by_policy:
        return {}

    indexed = {policy: {} for policy in runs_by_policy}
    for policy, runs in runs_by_policy.items():
        records = [record for record in run_records if record["policy"] == policy]
        if len(records) != len(runs):
            raise ValueError("run_records must contain one record for every run")
        for record, run in zip(records, runs):
            key = (record["record_id"], record["seed"])
            if key in indexed[policy]:
                raise ValueError("duplicate request/seed run record")
            indexed[policy][key] = calculate_run_metrics(run)

    output = {}
    measures = (
        "choice_completed",
        "selected_book_utility",
        "selected_book_perceived_utility",
        "user_decision_steps",
        "interaction_effort_units",
        "attention_exhausted",
    )
    baseline = indexed[baseline_policy]
    for policy, candidates in indexed.items():
        if policy == baseline_policy:
            continue
        request_ids = sorted({key[0] for key in baseline} | {key[0] for key in candidates})
        request_rows = []
        for record_id in request_ids:
            baseline_seeds = {
                seed: metrics
                for (candidate_id, seed), metrics in baseline.items()
                if candidate_id == record_id
            }
            policy_seeds = {
                seed: metrics
                for (candidate_id, seed), metrics in candidates.items()
                if candidate_id == record_id
            }
            shared_seeds = sorted(set(baseline_seeds) & set(policy_seeds))
            if set(baseline_seeds) != set(policy_seeds) or not shared_seeds:
                request_rows.append({
                    "record_id": record_id,
                    "included": False,
                    "reason": "MISSING_PAIRED_RUN",
                })
                continue
            if any(
                baseline_seeds[seed]["terminal_outcome"] == "ERROR"
                or policy_seeds[seed]["terminal_outcome"] == "ERROR"
                for seed in shared_seeds
            ):
                request_rows.append({
                    "record_id": record_id,
                    "included": False,
                    "reason": "TECHNICAL_ERROR_IN_PAIR",
                })
                continue
            row = {
                "record_id": record_id,
                "included": True,
                "seed_count": len(shared_seeds),
                "differences": {},
            }
            for measure in measures:
                baseline_values = [baseline_seeds[seed][measure] for seed in shared_seeds]
                policy_values = [policy_seeds[seed][measure] for seed in shared_seeds]
                if any(value is None for value in baseline_values + policy_values):
                    row["differences"][measure] = None
                else:
                    row["differences"][measure] = (
                        mean(policy_values) - mean(baseline_values)
                    )
            request_rows.append(row)

        aggregate = {}
        for measure in measures:
            differences = [
                row["differences"][measure]
                for row in request_rows
                if row["included"] and row["differences"][measure] is not None
            ]
            aggregate[measure] = {
                "request_count": len(differences),
                "mean_paired_difference": mean(differences) if differences else None,
                "interval": _paired_interval(differences),
            }
        output[policy] = {
            "baseline_policy": baseline_policy,
            "unit_of_analysis": "REQUEST",
            "seed_role": "PAIRED_REPLICATIONS_AVERAGED_WITHIN_REQUEST",
            "requests": request_rows,
            "aggregate": aggregate,
        }
    return output


def validate_comparable_summaries(left, right):
    """Reject causal comparisons across non-identical frozen experiment families."""
    left_fingerprint = left.get("comparison_fingerprint")
    right_fingerprint = right.get("comparison_fingerprint")
    if not isinstance(left_fingerprint, str) or not isinstance(right_fingerprint, str):
        raise ValueError("Both summaries require a comparison_fingerprint")
    if left_fingerprint != right_fingerprint:
        raise ValueError(
            "Causal comparison requires identical comparison_fingerprint values"
        )
