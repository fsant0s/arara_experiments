from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
import re

from advisor import (
    assess_book_constraint_violations,
    constraint_filter_is_valid,
    enrich_book,
    extract_recommendation_batch,
    get_valid_actions,
    run_preference_elicitation,
    run_constraint_filter,
    run_guided_review,
    run_query_reformulation,
    select_llm_advisor_action,
    profile_recommended_books,
)
from advisor.advisor_context import (
    build_advisor_context,
    build_item_detail_specialist_context,
    factual_intervention_records,
)
from advisor.actions.guided_review import active_guide_book_ids
from advisor.actions.endorse_book import run_endorse_book
from advisor.canonical_evidence import (
    disclose_canonical_features,
    effective_detail_feature_ids,
)
from advisor.context.books.preparation import (
    CanonicalBookIntegrityError,
    seed_canonical_registries,
)
from advisor.context.books.errors import EnvironmentContentError
from advisor.policy.fixed_priority import select_fixed_priority_action
from advisor.policy.item_detail import (
    select_common_item_detail_feature,
    select_llm_item_detail_feature,
)
from advisor.selector_contract import SELECTOR_ACTIONS
from advisor.policy.uniform_valid_action import select_uniform_valid_action
from book_identity import book_identity_key
from experiment import create_episode
from config import user_behavior_parameters
from completion import current_llm_usage_events, usage_snapshot
from recommenders import (
    classify_recommender_outputs,
    partition_recommender_outputs,
    run_recommenders,
)
from recommender_identity import recommender_sort_key
from user import (
    User,
    active_shortlist,
    attention_exhaustion_decision,
    attempt_choose,
    browsing_patience_reached,
    decide_continue_processing,
    decide_process,
    impatience_abandonment_decision,
    item_detail_request,
    next_user_action,
    ordered_shortlist,
    process,
    processing_decision_state,
    quantile_record,
    question_fatigue_reached,
    reveal_preferences_from_effective_evidence,
    stuck_decision,
)
_DEFAULT_ADVISOR_POLICY = object()
_ADVISOR_CONTEXT_CONTRACT_VERSION = "A2_CURRENT"


def _profile_books(
    books,
    query_constraints,
    advisor_model,
    query_constraint_evidence=None,
    book_cache_dir=None,
    unresolved_books=None,
    environment_version=None,
    canonical_profile_registry=None,
    constraint_assessment_registry=None,
):
    arguments = {
        "model": advisor_model,
        "enrich_book_fn": enrich_book,
        "assess_constraints_fn": assess_book_constraint_violations,
    }
    if book_cache_dir is not None:
        arguments["book_cache_dir"] = book_cache_dir
    if unresolved_books is not None:
        arguments["unresolved_books"] = unresolved_books
    return profile_recommended_books(
        books,
        query_constraints,
        query_constraint_evidence=query_constraint_evidence,
        environment_version=environment_version,
        canonical_profile_registry=canonical_profile_registry,
        constraint_assessment_registry=constraint_assessment_registry,
        **arguments,
    )


def _merge_canonical_registry(target, incoming, label):
    """Merge frozen environment records without permitting a new truth."""
    for key, value in incoming.items():
        existing = target.get(key)
        if existing is not None and existing != value:
            raise CanonicalBookIntegrityError(
                f"Frozen canonical {label} diverged for a known Book"
            )
        target[key] = value


def _canonical_registry_scope(state):
    return {
        "episode_id": state.get("episode_id"),
        "environment_version": state.get("environment_version"),
    }


def _load_canonical_registries_from_ledger(state, ledger):
    if ledger is None:
        return
    registries = ledger.load_canonical_registries(_canonical_registry_scope(state))
    if registries is None:
        return
    _merge_canonical_registry(
        state["canonical_profile_registry"],
        registries["canonical_profile_registry"],
        "profile",
    )
    _merge_canonical_registry(
        state["constraint_assessment_registry"],
        registries["constraint_assessment_registry"],
        "constraint assessment",
    )


def _store_canonical_registries_in_ledger(state, ledger):
    if ledger is None:
        return
    ledger.store_canonical_registries(
        _canonical_registry_scope(state),
        {
            "canonical_profile_registry": state["canonical_profile_registry"],
            "constraint_assessment_registry": state[
                "constraint_assessment_registry"
            ],
        },
    )


def _record_evaluation_event(state, event_type, data=None):
    events = state.setdefault("evaluation_events", [])
    event = {
        "event_id": len(events) + 1,
        "type": event_type,
        "request_id": state.get("current_request_id"),
        "user_step": state.get("user_turns", 0),
        "data": deepcopy(data or {}),
    }
    events.append(event)
    return event


_PRIVATE_RANDOM_STREAMS = frozenset({
    "process_continuation:v1",
    "abandonment:v1",
})


def _record_private_random_draw(state, *, stream, index, draw, outcome):
    """Record one private stochastic decision without exposing it to Advisor."""
    if stream not in _PRIVATE_RANDOM_STREAMS:
        raise ValueError(f"Unknown private random stream: {stream}")
    if not isinstance(index, int) or isinstance(index, bool) or index < 1:
        raise ValueError("private random draw index must be a positive integer")
    if draw is not None and (
        not isinstance(draw, float) or not 0.0 <= draw < 1.0
    ):
        raise ValueError("private random draw must be a float in [0, 1)")
    if outcome not in {"YES", "NO"}:
        raise ValueError("private random draw outcome must be YES or NO")
    _ensure_attention_ledger(state)
    histories = state.setdefault("private_random_draw_history", {})
    history = histories.setdefault(stream, [])
    if not isinstance(history, list):
        raise ValueError("private random stream history must be a list")
    if index != len(history) + 1:
        raise ValueError("private random draw index is not contiguous")
    record = {
        "stream": stream,
        "index": index,
        "draw": draw,
        "cognitive_units": state["cognitive_units"],
        "outcome": outcome,
    }
    history.append(record)
    return record


def _record_continuation_draw(state, result):
    index = len(state.setdefault("process_continuation_history", [])) + 1
    result["continuation_index"] = index
    state["process_continuation_history"].append(result)
    _record_private_random_draw(
        state,
        stream="process_continuation:v1",
        index=index,
        draw=result.get("continuation_draw"),
        outcome=result["response"],
    )


def _record_abandonment_draw(state, result):
    if "abandonment_draw" not in result:
        return
    index = state.get("abandonment_index", 0) + 1
    result["abandonment_index"] = index
    state["abandonment_index"] = index
    _record_private_random_draw(
        state,
        stream="abandonment:v1",
        index=index,
        draw=result["abandonment_draw"],
        outcome="YES" if result["action"] == "ABANDON" else "NO",
    )


def _record_preference_revelation(
    state,
    preferences,
    *,
    origin,
    trace_fn=None,
    book_id=None,
    exposure_ids=None,
):
    """Record the one public preference-revelation contract for all channels."""
    if not preferences:
        return
    data = {
        "preferences": dict(preferences),
        "origin": origin,
    }
    if book_id is not None:
        data["book_id"] = book_id
    if exposure_ids is not None:
        data["exposure_ids"] = list(exposure_ids)
    _record_evaluation_event(state, "USER_PREFERENCES_REVEALED", data)
    _record_visible_message(
        state,
        "USER",
        "ADVISOR",
        "User revealed while considering book information: "
        + "; ".join(
            f"{feature} = {value}"
            for feature, value in preferences.items()
        ),
        "USER_PREFERENCE_REVEAL",
        trace_fn,
    )


def _completed_advisor_action_history(state):
    """Return the completed Advisor actions needed by the Fixed baseline."""
    selections = {
        event.get("event_id"): (event.get("data") or {}).get("selection")
        for event in state.get("evaluation_events", [])
        if event.get("type") == "ADVISOR_ACTION_SELECTED"
    }
    history = []
    for event in state.get("evaluation_events", []):
        data = event.get("data", {})
        if (
            event.get("type") != "ADVISOR_ACTION_COMPLETED"
            or data.get("action") not in SELECTOR_ACTIONS
        ):
            continue
        selection = data.get("selection")
        if not isinstance(selection, dict):
            selection = selections.get(data.get("selection_event_id"), {})
        record = {"actor": "ADVISOR", "action": data["action"]}
        if isinstance(selection, dict):
            record["fixed_cycle_positions_consumed"] = selection.get(
                "fixed_cycle_positions_consumed",
                1,
            )
        history.append(record)
    return history


def _record_visible_message(
    state,
    sender,
    recipient,
    text,
    message_type,
    trace_fn=None,
):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Visible message text must be a non-empty string")
    _record_evaluation_event(
        state,
        "VISIBLE_MESSAGE",
        {
            "sender": sender,
            "recipient": recipient,
            "message_type": message_type,
            "text": text,
            "word_count": len(re.findall(r"\S+", text)),
        },
    )
    if trace_fn:
        trace_fn(sender, recipient, text)


def _apply_interaction_effort(state, units):
    if not isinstance(units, int) or isinstance(units, bool) or units < 0:
        raise ValueError("interaction effort units must be a non-negative integer")
    state.setdefault("behavior_parameters", user_behavior_parameters())
    _ensure_attention_ledger(state)
    if not units:
        _recompute_search_willingness(state)
        return
    state.setdefault("interaction_effort_units", 0)
    _require_attention_units(state, units)
    state["interaction_effort_units"] += units
    state["cognitive_units"] += units
    _recompute_search_willingness(state)


def _ensure_attention_ledger(state):
    """Validate the Model 1 exact integer attention ledger."""
    budget = state.get("attention_budget")
    consumed = state.get("cognitive_units")
    if (
        not isinstance(budget, int)
        or isinstance(budget, bool)
        or budget < 1
    ):
        raise ValueError("attention_budget must be a positive integer")
    if (
        not isinstance(consumed, int)
        or isinstance(consumed, bool)
        or consumed < 0
    ):
        raise ValueError("cognitive_units must be a non-negative integer")
    if consumed > budget:
        raise ValueError("cognitive units cannot exceed the attention budget")


def _bind_attention_realization(state, user):
    """Attach the frozen User realization to a freshly constructed state.

    Production session states are initialized with these fields.  This also
    keeps direct, in-memory callers on the same frozen User realization
    rather than deriving capacity from a public willingness value.
    """
    state.setdefault("attention_budget_quantile", quantile_record(
        user.attention_budget_quantile
    ))
    state.setdefault("attention_budget", user.attention_budget)
    state.setdefault("cognitive_units", 0)
    _recompute_search_willingness(state)


def _attention_budget_units(state):
    """Return the frozen private Model 1 attention capacity."""
    _ensure_attention_ledger(state)
    return state["attention_budget"]


def _remaining_attention_units(state):
    """Return remaining complete cognitive units and reject ledger overflow."""
    budget = _attention_budget_units(state)
    consumed = state["cognitive_units"]
    if consumed > budget:
        raise ValueError("cognitive units cannot exceed the attention budget")
    return budget - consumed


def _attention_exhausted(state):
    _recompute_search_willingness(state)
    return _remaining_attention_units(state) == 0


def _require_attention_units(state, units):
    if not isinstance(units, int) or isinstance(units, bool) or units < 0:
        raise ValueError("attention units must be a non-negative integer")
    if units > _remaining_attention_units(state):
        raise ValueError("insufficient attention for cognitive interaction")


def _advisor_action_attention_units(action):
    """Return the documented cognitive cost of one visible Advisor action."""
    costs = {
        "STAY_SILENT": 0,
        "PREFERENCE_ELICITATION": 1,
        "GUIDED_REVIEW": 1,
        # Query includes its visible Advisor action and the User request send.
        "QUERY_REFORMULATION": 2,
        "ENDORSE_BOOK": 1,
    }
    try:
        return costs[action]
    except KeyError as error:
        raise ValueError(f"Unknown Advisor action: {action}") from error


def _recompute_search_willingness(state):
    """Derive W exactly from n/B, then serialize its public-safe numeric form."""
    _ensure_attention_ledger(state)
    willingness = max(
        Fraction(0),
        Fraction(1) - Fraction(state["cognitive_units"], state["attention_budget"]),
    )
    state["search_willingness"] = float(willingness)


def _apply_cognitive_units(state, cognitive_processing):
    """Count a cognitive PROCESS as one exact unit."""
    if not cognitive_processing:
        return
    _ensure_attention_ledger(state)
    _require_attention_units(state, 1)
    state["cognitive_units"] += 1
    _recompute_search_willingness(state)


def _user_behavior_snapshot(state):
    """Return public progress, never the User's numeric attention state."""
    state.setdefault("behavior_parameters", user_behavior_parameters())
    horizon = state["behavior_parameters"]["episode_horizon_steps"]
    return {
        "user_steps": state.get("user_turns", 0),
        "episode_horizon_steps": horizon,
        "remaining_user_steps": max(horizon - state.get("user_turns", 0), 0),
    }


def _current_queue_order(state):
    eligible = active_guide_book_ids(
        _active_books(state),
        state.get("exposures", []),
    )
    if state.get("guided_review_order") is None:
        return eligible
    guided = list(state["guided_review_order"])
    eligible_set = set(eligible)
    return [book_id for book_id in guided if book_id in eligible_set] + [
        book_id for book_id in eligible if book_id not in guided
    ]


def _guide_first_book_diagnostic(
    state,
    user,
    books,
    result,
    queue_order_before,
    queue_order_after,
):
    """Record public evidence supporting the old and new Guide priorities."""
    before_book_id = queue_order_before[0] if queue_order_before else None
    after_book_id = queue_order_after[0] if queue_order_after else None
    books_by_id = {book["book_id"]: book for book in books}
    disclosures_by_id = {
        disclosure["book_id"]: disclosure
        for disclosure in result.get("disclosures", [])
    }
    public_preferences = {
        feature: list(values)
        for feature, values in sorted(user.revealed_preferences.items())
    }

    def describe(book_id, status_key):
        if book_id is None:
            return None
        book = books_by_id.get(book_id)
        if book is None:
            return None
        disclosure = disclosures_by_id.get(book_id, {})
        catalog_values = {
            feature: book.get("features", {}).get(feature)
            for feature in public_preferences
            if feature in book.get("features", {})
        }
        matching_features = [
            feature for feature, value in catalog_values.items()
            if value in public_preferences[feature]
        ]
        status_before = disclosure.get("status_before", "UNPROCESSED")
        status_after = disclosure.get("status_after", status_before)
        return {
            "book_id": book_id,
            "catalog_values_for_revealed_preferences": catalog_values,
            "preference_match_features": sorted(matching_features),
            "diagnostic_match_count": len(matching_features),
            "guide_disclosed_feature_ids": sorted(
                disclosure.get("disclosed_features", {})
            ),
            "new_facts_guide_can_reveal": dict(
                disclosure.get("new_visible_evidence", {})
            ),
            "hard_constraint_violations": list(
                book.get("advisor_constraint_violations", [])
            ),
            "public_status": (
                status_before if status_key == "before" else status_after
            ),
        }

    return {
        "before": describe(before_book_id, "before"),
        "after": describe(after_book_id, "after"),
        "public_preferences": public_preferences,
        "request": {
            "current_query": state.get("current_query"),
            "constraints": deepcopy(state.get("query_constraints", {})),
        },
        "next_book_changed": before_book_id != after_book_id,
        "next_book_processed_after_guide": None,
        "diagnostic_only": True,
        "interpretation": (
            "Preference-match counts describe public catalog alignment only; "
            "they are not User utility or proof that the order is correct."
        ),
    }


def _mark_guide_first_book_processed(state, guide_instance_id, book_id):
    """Complete the Guide diagnostic once its first ordered Book is processed."""
    for event in state.get("evaluation_events", []):
        if event.get("type") not in {
            "ADVISOR_ACTION_COMPLETED",
            "GUIDED_REVIEW_ORDER_CREATED",
        }:
            continue
        data = event.get("data") or {}
        if data.get("guide_instance_id") != guide_instance_id:
            continue
        diagnostic = data.get("guide_first_book_diagnostic")
        if isinstance(diagnostic, dict):
            diagnostic["next_book_processed_after_guide"] = True
            diagnostic["processed_book_id"] = book_id


def _reconsiderable_shortlist(state, user):
    """The User state, not a duplicate evidence signature, governs re-entry."""
    return ordered_shortlist(user, state.get("exposures", []))


def _open_choice_sequence(state, user, trace_fn=None):
    """Incorporate pending shortlist facts once, then freeze its candidates."""
    _bind_attention_realization(state, user)
    if state.get("choice_sequence_active"):
        raise ValueError("CHOOSE is already open")

    shortlist_before = active_shortlist(user, state["exposures"])
    disclosures = state.setdefault("canonical_disclosures", {})
    integration_records = []
    newly_revealed_preferences = {}
    for book_id in shortlist_before:
        book_state = user.book_states[book_id]
        previous_status = book_state["status"]
        pending_disclosures = {
            feature: value
            for feature, value in disclosures.get(book_id, {}).items()
            if book_state["visible_features"].get(feature) != value
        }
        if pending_disclosures and _attention_exhausted(state):
            integration_records.append({
                "book_id": book_id,
                "new_visible_evidence": {},
                "previous_status": previous_status,
                "status": previous_status,
                "cognitive_units": 0,
                "blocked_by_attention": True,
            })
            continue
        new_evidence = user.update_book_evidence(
            book_id,
            disclosures.get(book_id, {}),
            reference=True,
            articulate=False,
        )
        if new_evidence:
            newly_revealed_preferences.update(
                reveal_preferences_from_effective_evidence(user, new_evidence)
            )
        # Opening CHOOSE is the single point at which triage is refreshed for
        # its fixed candidate set.  Incorporated facts articulate their
        # dimensions before that triage; later detail responses are assessed
        # only by the robust choice rule.
        user.evaluate_book(book_id)
        if new_evidence:
            _apply_cognitive_units(
                state,
                True,
            )
        integration_records.append({
            "book_id": book_id,
            "new_visible_evidence": new_evidence,
            "previous_status": previous_status,
            "status": user.book_states[book_id]["status"],
            "cognitive_units": 1 if new_evidence else 0,
        })

    state["choice_sequence_active"] = True
    state["choice_passage_active"] = True
    state["choice_candidate_book_ids"] = _reconsiderable_shortlist(
        state, user
    )
    state["choice_current_book_id"] = None
    event = {
        "shortlist_before_book_ids": shortlist_before,
        "integrations": integration_records,
        "fixed_candidate_book_ids": list(state["choice_candidate_book_ids"]),
        "cognitive_units": sum(
            record["cognitive_units"] for record in integration_records
        ),
        "newly_revealed_preferences": dict(newly_revealed_preferences),
    }
    _record_evaluation_event(state, "CHOOSE_OPENED", event)
    if any(record["new_visible_evidence"] for record in integration_records):
        _advance_evidence_version(state, "CHOOSE_OPENING")
    _record_preference_revelation(
        state,
        newly_revealed_preferences,
        origin="CHOOSE_OPENING",
        trace_fn=trace_fn,
    )
    if trace_fn:
        trace_fn("USER", "SESSION", {"event": "CHOOSE_OPENED", **event})
    return event


def _selector_decision_usage(selection):
    """Aggregate recorded selector attempts for one decision without raw output."""
    attempts = selection.get("validation_attempts", [])
    if not isinstance(attempts, list):
        attempts = []
    total = {
        "call_count": len(attempts),
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "input_cost_usd": 0.0,
        "output_cost_usd": 0.0,
        "total_cost_usd": 0.0,
    }
    reported_cost = False
    complete_cost = True
    for attempt in attempts:
        usage = attempt.get("usage", {}) if isinstance(attempt, dict) else {}
        if not isinstance(usage, dict):
            continue
        for field in ("input_tokens", "output_tokens", "total_tokens"):
            value = usage.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                total[field] += value
        for field in ("input_cost_usd", "output_cost_usd"):
            value = usage.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                total[field] += value
            else:
                complete_cost = False
        cost = usage.get("total_cost_usd", usage.get("cost_usd"))
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            total["total_cost_usd"] += cost
            reported_cost = True
        else:
            complete_cost = False
    if attempts and not reported_cost:
        total["total_cost_usd"] = None
    if attempts and not complete_cost:
        total["input_cost_usd"] = None
        total["output_cost_usd"] = None
    return total


def _llm_usage_summary(events):
    """Aggregate raw LLM usage events belonging to one completed action."""
    total = {
        "call_count": len(events),
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "input_cost_usd": 0.0,
        "output_cost_usd": 0.0,
        "total_cost_usd": 0.0,
    }
    successful = [event for event in events if event.get("status") == "OK"]
    reported_cost = False
    complete_cost = True
    for event in successful:
        for field in ("input_tokens", "output_tokens", "total_tokens"):
            value = event.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                total[field] += value
        for field in ("input_cost_usd", "output_cost_usd"):
            value = event.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                total[field] += value
            else:
                complete_cost = False
        cost = event.get("total_cost_usd", event.get("cost_usd"))
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            total["total_cost_usd"] += cost
            reported_cost = True
        else:
            complete_cost = False
    if successful and not reported_cost:
        total["total_cost_usd"] = None
    if successful and not complete_cost:
        total["input_cost_usd"] = None
        total["output_cost_usd"] = None
    return total


def _combined_decision_usage(selector_usage, action_usage):
    total = {}
    for field in (
        "call_count", "input_tokens", "output_tokens", "total_tokens",
        "input_cost_usd", "output_cost_usd",
    ):
        selector_value = selector_usage.get(field)
        action_value = action_usage.get(field)
        total[field] = (
            selector_value + action_value
            if isinstance(selector_value, (int, float))
            and isinstance(action_value, (int, float))
            else None
        )
    selector_cost = selector_usage.get("total_cost_usd")
    action_cost = action_usage.get("total_cost_usd")
    total["total_cost_usd"] = (
        None
        if selector_cost is None or action_cost is None
        else selector_cost + action_cost
    )
    return total


def _record_session_end(state):
    if state.get("status") == "RUNNING":
        return
    if any(
        event["type"] == "SESSION_ENDED"
        for event in state.setdefault("evaluation_events", [])
    ):
        state.setdefault(
            "factual_intervention_records",
            factual_intervention_records(state["evaluation_events"]),
        )
        return
    last_user_result = state.get("last_user_action_result") or {}
    last_action_result = state.get("last_action_result") or {}
    _record_evaluation_event(
        state,
        "SESSION_ENDED",
        {
            "status": state["status"],
            "trigger_action": state.get("horizon_trigger_action")
            or state.get("last_user_action")
            or state.get("last_action"),
            "chosen_book_ids": list(
                state.get(
                    "chosen_book_ids",
                    last_user_result.get("chosen_book_ids", []),
                )
            ),
            "user_steps": state.get("user_turns", 0),
            "abandonment_reason": (
                last_action_result.get("abandonment_reason")
                or last_user_result.get("abandonment_reason")
            ),
            "choice_terminal_reason": _choice_terminal_reason(state),
        },
    )
    state["factual_intervention_records"] = factual_intervention_records(
        state["evaluation_events"]
    )


def _choice_terminal_reason(state):
    """Classify the terminal outcome of a completed CHOOSE passage."""
    if not state.get("choice_passage_active"):
        return None
    if (
        state.get("status") == "HORIZON_END"
        or state.get("horizon_trigger_action") is not None
    ):
        return "HORIZON_AFTER_CHOICE"
    if state.get("search_willingness", 0.0) == 0.0:
        return "ATTENTION_EXHAUSTED_AFTER_CHOICE"
    if not any(
        exposure.get("active") and not exposure.get("seen")
        for exposure in state.get("exposures", [])
    ):
        return "SHORTLIST_EXHAUSTED"
    return "USER_STOPPED_AFTER_CHOICE"


def _record_user_action(state, result, previous_book_states=None, user=None):
    _record_evaluation_event(state, "USER_ACTION_COMPLETED", result)
    if result["action"] == "PROCESS":
        previous_book_states = previous_book_states or {}
        for exposure in result["processed_exposures"]:
            book_id = exposure["book_id"]
            _record_evaluation_event(
                state,
                "EXPOSURE_PROCESSED",
                {
                    **exposure,
                    "first_book_evaluation": exposure["first_book_evaluation"],
                    "previous_book_state": previous_book_states.get(book_id),
                    "book_state": deepcopy(user.book_states[book_id]),
                },
            )
    elif result["action"] == "ATTEMPT_CHOOSE":
        _record_evaluation_event(state, "CHOICE_ATTEMPTED", result)


def _record_recommender_environment(
    state,
    prepared=False,
    user_visible=True,
    visible_recommender_ids=None,
):
    visible_recommender_ids = (
        None
        if visible_recommender_ids is None
        else set(visible_recommender_ids)
    )
    for output in state["recommender_outputs"]:
        output_visible = (
            user_visible
            if visible_recommender_ids is None
            else output["recommender_id"] in visible_recommender_ids
        )
        _record_evaluation_event(
            state,
            "RECOMMENDER_RESPONSE_RECEIVED",
            {
                **output,
                "prepared": prepared,
                "user_visible": output_visible,
            },
        )
    for unavailable in state.get("unavailable_recommender_outputs", []):
        _record_evaluation_event(
            state,
            "RECOMMENDER_RESPONSE_UNAVAILABLE",
            {
                **unavailable,
                "prepared": prepared,
            },
        )
    _record_evaluation_event(
        state,
        "RECOMMENDER_ROUND_INTEGRATED",
        {
            "prepared": prepared,
            "user_visible": user_visible,
            "visible_recommender_ids": (
                None
                if visible_recommender_ids is None
                else sorted(visible_recommender_ids)
            ),
            "query": state["current_request_query"],
            "recommender_outputs": state["recommender_outputs"],
            "books": state["books"],
            "exposures": state["exposures"],
            "unresolved_books": state.get("unresolved_books", []),
            "unavailable_recommender_outputs": state.get(
                "unavailable_recommender_outputs", []
            ),
        },
    )


def _record_shared_lazy_environment_usage(
    state,
    scope,
    usage,
    *,
    materialized,
    event_indexes,
):
    """Record the frozen external unit consumed by this policy arm.

    Q0 belongs to preparation. Only a finite post-Q0 Query creates a lazy
    shared unit. Every arm records the same frozen usage; ``materialized``
    says whether this arm happened to make the one physical external call.
    """
    if scope.get("query_key") == "Q0":
        return
    if not isinstance(usage, dict):
        raise ValueError("Lazy environment unit requires recorded usage")
    record = {
        "scope": deepcopy(scope),
        "usage": deepcopy(usage),
        "materialized": bool(materialized),
        "event_indexes": list(event_indexes),
    }
    state.setdefault("shared_lazy_environment_units", []).append(record)
    _record_evaluation_event(
        state,
        "SHARED_LAZY_ENVIRONMENT_CONSUMED",
        {
            "scope": deepcopy(scope),
            "materialized": bool(materialized),
            "usage": deepcopy(usage),
        },
    )


def _visible_recommender_ids(state, advisor_enabled):
    return {
        output["recommender_id"]
        for output in state["recommender_outputs"]
    }


def _apply_constraint_filter(state, trace_fn=None):
    books = _active_books(state)
    constraints = state["query_constraints"]
    if (
        not constraints
        or not any("advisor_constraint_violations" in book for book in books)
        or not constraint_filter_is_valid(books, constraints)
    ):
        return None

    result = run_constraint_filter(books, constraints)
    filtered_ids = {book["book_id"] for book in result["filtered_books"]}
    for book in state["books"]:
        if book["book_id"] in filtered_ids:
            book["constraint_filter"] = {
                "request_id": state["current_request_id"],
                "violated_constraints": list(
                    book["advisor_constraint_violations"]
                ),
            }
    for exposure in state["exposures"]:
        if exposure["book_id"] in filtered_ids and exposure["active"]:
            exposure["active"] = False
            exposure["deactivation_reason"] = "CONSTRAINT_FILTER"
            exposure["filtered_request_id"] = state["current_request_id"]
    result["active_book_ids_after_filter"] = [
        book["book_id"] for book in _active_books(state)
    ]
    result["active_book_count_after_filter"] = len(
        result["active_book_ids_after_filter"]
    )
    _record_evaluation_event(state, "CONSTRAINT_FILTER_APPLIED", result)
    _record_visible_message(
        state,
        "ADVISOR",
        "USER",
        result["response"],
        "CONSTRAINT_FILTER_NOTICE",
        trace_fn,
    )
    return result


def _archive_current_request(state, user):
    if state.get("current_request_id") is None:
        return
    _record_evaluation_event(
        state,
        "GLOBAL_REQUEST_ARCHIVED",
        {
            "query": state.get("current_request_query"),
            "recommender_outputs": state.get("recommender_outputs", []),
            "books": state.get("books", []),
            "exposures": state.get("exposures", []),
            "book_states": user.book_states,
            "search_willingness": state.get("search_willingness"),
            "revealed_preferences": user.revealed_preferences,
            "preference_beliefs": user.preference_beliefs,
            "processing_decision_state": processing_decision_state(
                user,
                state.get("exposures", []),
                state.get("behavior_parameters"),
            ),
        },
    )


def _attach_final_user_state(state, user):
    state["final_user_state"] = {
        "latent_preferences": deepcopy(user.latent_preferences),
        "revealed_preferences": deepcopy(user.revealed_preferences),
        "preference_beliefs": deepcopy(user.preference_beliefs),
        "book_states": deepcopy(user.book_states),
    }
    return state


def _active_books(state):
    active_ids = {
        exposure["book_id"]
        for exposure in state.get("exposures", [])
        if exposure["active"]
    }
    return [
        book for book in state.get("books", [])
        if book["book_id"] in active_ids
    ]


def _book_key(book):
    key = book_identity_key(book)
    if key is None:
        raise ValueError("Book identity requires a non-empty title")
    return json.dumps(key, ensure_ascii=False, separators=(",", ":"))


def _advance_evidence_version(state, reason):
    state["evidence_version"] = state.get("evidence_version", 0) + 1
    _record_evaluation_event(
        state,
        "EVIDENCE_VERSION_ADVANCED",
        {
            "version": state["evidence_version"],
            "reason": reason,
        },
    )


def _mark_query_key_emitted(state, query_key):
    """Record a finite Query key in JSON-serializable episode state."""
    if not isinstance(query_key, str) or not query_key:
        raise ValueError("Emitted Query key must be a non-empty string")
    keys = state.setdefault("emitted_query_keys", [])
    if not isinstance(keys, list) or any(
        not isinstance(key, str) or not key for key in keys
    ):
        raise ValueError("Emitted Query keys must be a list of non-empty strings")
    if query_key not in keys:
        keys.append(query_key)


def _effective_emitted_query_keys(state):
    """Return finite Query keys public at the current decision boundary.

    A Query selected by the Advisor is a public request transition while its
    same-state consequence is evaluated. It becomes permanently emitted only
    after the User sends it to the Recommenders. Including the pending key
    here preserves that distinction: a new key changes state, while replaying
    an emitted key does not.
    """
    keys = set(state.get("emitted_query_keys", []))
    pending_key = state.get("pending_query_key")
    if pending_key is not None:
        if not isinstance(pending_key, str) or not pending_key:
            raise ValueError("Pending Query key must be a non-empty string")
        keys.add(pending_key)
    return sorted(keys)


def _user_visible_state_fingerprint(state, user):
    """Fingerprint the state the User could act on after an Advisor decline."""
    visible_books = []
    active_book_ids = {
        exposure["book_id"]
        for exposure in state.get("exposures", [])
        if exposure.get("active", False)
    }
    for book_id in sorted(active_book_ids):
        book_state = user.book_states.get(book_id, {})
        active_exposures = [
            exposure
            for exposure in state.get("exposures", [])
            if exposure.get("book_id") == book_id and exposure.get("active", False)
        ]
        visible_books.append({
            "book_id": book_id,
            "status": book_state.get("status", "UNPROCESSED"),
            "visible_features": book_state.get("visible_features", {}),
            "exposures": [
                {
                    "recommender_id": exposure.get("recommender_id"),
                    "rank": exposure.get("rank"),
                    "request_id": exposure.get("request_id"),
                    "seen": exposure.get("seen", False),
                }
                for exposure in sorted(
                    active_exposures,
                    key=lambda item: (
                        item.get("rank", 0),
                        recommender_sort_key(item.get("recommender_id")),
                        item.get("request_id", ""),
                        item.get("exposure_id", ""),
                    ),
                )
            ],
        })
    public_state = {
        "constraints": state.get("query_constraints", {}),
        "revealed_preferences": user.revealed_preferences,
        "active_books": visible_books,
        # The public queue is its effective remaining order.  A raw stale
        # GUIDE order cannot make a no-op intervention look productive.
        "effective_queue": _current_queue_order(state),
        # Δ is public Advisor presentation, even before PROCESS incorporates
        # it into the User's evidence.
        "canonical_disclosures": state.get("canonical_disclosures", {}),
        # Rendered Query text is not a new state. Finite keys are represented
        # as a set, so neither alternating redundant Queries nor ledger warmth
        # can evade same-state refusal.
        "emitted_query_keys": _effective_emitted_query_keys(state),
    }
    serialized = json.dumps(
        public_state,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(serialized.encode("utf-8")).hexdigest()


def _clear_changed_advisor_decline(state, user):
    """Clear a USER_STUCK decline only after the public state changes."""
    declined = state.get("advisor_declined_state")
    if not declined:
        return False
    current_fingerprint = _user_visible_state_fingerprint(state, user)
    if declined["fingerprint"] == current_fingerprint:
        return False
    state["advisor_declined_state"] = None
    _record_evaluation_event(
        state,
        "ADVISOR_DECLINED_STATE_CLEARED",
        {
            "previous_fingerprint": declined["fingerprint"],
            "current_fingerprint": current_fingerprint,
        },
    )
    return True


def _record_advisor_stuck_decline(state, user, selection_origin):
    fingerprint = _user_visible_state_fingerprint(state, user)
    state["advisor_declined_state"] = {
        "fingerprint": fingerprint,
        "request_id": state.get("current_request_id"),
        "user_step": state.get("user_turns", 0),
        "selection_origin": selection_origin,
    }
    _record_evaluation_event(
        state,
        "ADVISOR_DECLINED_WHILE_USER_STUCK",
        dict(state["advisor_declined_state"]),
    )


def _apply_unchanged_advisor_turn_consequence(
    state,
    user,
    *,
    trigger_type,
    request_reason,
    selection_origin,
    fingerprint_before,
    result,
):
    """Give no-op interventions the same consequence as silence.

    Valid actions remain selectable.  This only prevents a completed Advisor
    turn from recreating an identical USER_STUCK or terminal CHOICE_FAILED
    request without any public state transition.
    """
    if trigger_type != "USER_REQUEST":
        return False
    if fingerprint_before != _user_visible_state_fingerprint(state, user):
        return False

    if request_reason == "USER_STUCK":
        _record_advisor_stuck_decline(state, user, selection_origin)
        result["same_state_refusal"] = True
        return True

    if request_reason == "CHOICE_FAILED":
        has_unseen = any(
            exposure.get("active") and not exposure.get("seen")
            for exposure in state.get("exposures", [])
        )
        if not has_unseen:
            result["terminal_status"] = "ABANDONED"
            result["abandonment_reason"] = (
                "ADVISOR_DECLINED_AFTER_CHOICE_FAILED_NO_UNSEEN"
            )
            result["same_state_refusal"] = True
            return True
    return False


def _merge_round_books(state, user, books):
    memory = state.setdefault("semantic_book_memory", {})
    next_book_id = state.setdefault("next_semantic_book_id", 1)
    merged_books = []
    merged_exposures = []
    used_exposure_ids = {
        exposure.get("exposure_id") for exposure in state.get("exposures", [])
    }
    next_exposure = _next_id(state.get("exposures", []), "exposure_id", "E")
    catalog_changed = False
    continuity = {
        "new_catalog_book_ids": set(),
        "repeated_book_ids_without_effective_evidence": set(),
        "set_aside_reopened_book_ids": set(),
    }

    for book in books:
        key = _book_key(book)
        book_id = memory.get(key)
        if book_id is None:
            book_id = f"B{next_book_id:02d}"
            next_book_id += 1
            memory[key] = book_id
            catalog_changed = True
            continuity["new_catalog_book_ids"].add(book_id)
        target = {**book, "book_id": book_id, "exposures": []}
        for source in book.get("exposures", []):
            # A frozen environment unit is reusable across arms. Its source
            # request id is not: chronology belongs to this arm's round.
            exposure = {
                **source,
                "book_id": book_id,
                "request_id": state["current_request_id"],
            }
            if book_id in user.book_states:
                # A recommender claim is not a canonical disclosure. It is
                # retained as recommender history, but cannot alter User
                # evidence, status, or reopen a Book.
                continuity[
                    "repeated_book_ids_without_effective_evidence"
                ].add(book_id)
            if exposure.get("exposure_id") in used_exposure_ids:
                exposure["exposure_id"] = f"E{next_exposure:02d}"
                next_exposure += 1
            used_exposure_ids.add(exposure.get("exposure_id"))
            target["exposures"].append(exposure)
            merged_exposures.append(exposure)
        if target["exposures"]:
            merged_books.append(target)

    state["next_semantic_book_id"] = next_book_id
    return (
        merged_books,
        merged_exposures,
        catalog_changed,
        {
            name: sorted(book_ids)
            for name, book_ids in continuity.items()
        },
    )


def _extend_guided_review_order(state, new_exposures):
    """Keep the current public review order and append new active Books."""
    current_order = state.get("guided_review_order")
    if not current_order:
        return

    active_book_ids = {
        exposure["book_id"]
        for exposure in state.get("exposures", [])
        if exposure.get("active")
    }
    preserved_order = [
        book_id for book_id in current_order if book_id in active_book_ids
    ]
    appended_book_ids = []
    for exposure in new_exposures:
        book_id = exposure["book_id"]
        if (
            exposure.get("active")
            and book_id in active_book_ids
            and book_id not in preserved_order
            and book_id not in appended_book_ids
        ):
            appended_book_ids.append(book_id)
    state["guided_review_order"] = preserved_order + appended_book_ids


def _next_id(records, key, prefix):
    numbers = [
        int(record[key][len(prefix):])
        for record in records
        if record.get(key, "").startswith(prefix)
        and record[key][len(prefix):].isdigit()
    ]
    return max(numbers, default=0) + 1


def _finalize_pending_progress(state, progress):
    pending = state.pop("pending_progress", None)
    if pending is None:
        return
    progress = bool(progress)
    pending["result"]["progress"] = progress
    state["progress"][pending["index"]] = progress
    if not progress:
        state["unproductive_steps"] += 1
    _record_evaluation_event(
        state,
        "USER_ACTION_PROGRESS_FINALIZED",
        {
            "action": pending["result"]["action"],
            "progress": progress,
            "progress_index": pending["index"],
        },
    )


def _record_user_step(state, result):
    state["user_turns"] += result["user_steps"]
    if not result["user_steps"] or "progress" not in result:
        return

    progress = result["progress"]
    index = len(state["progress"])
    state["progress"].append(progress)
    if progress is None:
        state["pending_progress"] = {
            "index": index,
            "result": result,
        }
    elif not progress:
        state["unproductive_steps"] += 1


def _end_at_horizon(state, trigger_action, response_completed):
    # The horizon ends further deliberation; it never invalidates a Book
    # already accepted during this CHOOSE passage.
    state["status"] = (
        "CHOSEN" if state.get("chosen_book_ids") else "HORIZON_END"
    )
    state["initiative"] = "NONE"
    state["next_user_action"] = None
    state["horizon_pending_response"] = False
    state["horizon_trigger_action"] = trigger_action
    state["horizon_response_completed"] = response_completed
    _record_session_end(state)
    return state


def _complete_pending_horizon(state):
    if not state.get("horizon_pending_response"):
        return state
    return _end_at_horizon(
        state,
        trigger_action=state.get("horizon_trigger_action"),
        response_completed=True,
    )


def _item_detail_context(state, user, book_id):
    """Build the public LLM context for the explicit Item Detail ablation."""
    advisor_context = build_advisor_context(state, user)
    context = build_item_detail_specialist_context(
        advisor_context,
        book_id=book_id,
    )
    if not context["effective_detail_feature_ids"]:
        raise ValueError("ITEM_DETAIL D_eff is empty for an uncertain Book")
    return context


def _item_detail_feature_ids(state, user, book_id):
    book = next(
        (candidate for candidate in state["books"] if candidate["book_id"] == book_id),
        None,
    )
    if book is None:
        raise ValueError(f"Unknown Book for ITEM_DETAIL: {book_id}")
    feature_ids = effective_detail_feature_ids(
        book,
        user.book_states.get(book_id, {}).get("visible_features", {}),
        state.setdefault("canonical_disclosures", {}),
    )
    if not feature_ids:
        raise ValueError("ITEM_DETAIL D_eff is empty for an uncertain Book")
    return feature_ids


def _select_item_detail_feature(
    state,
    user,
    book_id,
    *,
    advisor_policy,
    advisor_model,
):
    feature_ids = _item_detail_feature_ids(state, user, book_id)
    if not state.get("item_detail_specialist_ablation", False):
        return {
            "requested_book": {"book_id": book_id},
            "effective_detail_feature_ids": list(feature_ids),
        }, select_common_item_detail_feature(book_id, feature_ids)

    context = _item_detail_context(state, user, book_id)
    selection = select_llm_item_detail_feature(context, model=advisor_model)
    return context, selection


def _next_item_detail_request(
    state,
    user,
    trace_fn=None,
    advisor_policy=_DEFAULT_ADVISOR_POLICY,
    advisor_model=None,
):
    _bind_attention_realization(state, user)
    phase = state.get("item_detail_phase")
    if phase != "CHOOSE":
        raise ValueError("ITEM_DETAIL_REQUEST is available only during CHOOSE")
    if _attention_exhausted(state):
        raise ValueError("ITEM_DETAIL_REQUEST requires positive search_willingness")
    candidates = state.setdefault("item_detail_candidate_book_ids", [])

    while candidates:
        book_id = candidates.pop(0)
        if user.book_states.get(book_id, {}).get("status") != "SHORTLISTED":
            continue
        request = item_detail_request(state["books"], book_id)
        request["detail_decision"] = {
            "book_id": book_id,
            "phase": phase,
            "response": "YES",
            "deterministic": True,
        }
        _record_evaluation_event(
            state,
            "ITEM_DETAIL_REQUESTED",
            {"book_id": book_id, "phase": phase},
        )
        if trace_fn:
            trace_fn(
                "USER",
                "SESSION",
                {"event": "ITEM_DETAIL_REQUESTED", "book_id": book_id},
            )
        return request
    return None


def _send_reformulated_request(state, trace_fn=None):
    result = {
        "action": "SEND_REFORMULATED_REQUEST",
        "query": state["current_query"],
        "progress": None,
        "user_steps": 1,
        "interaction_effort_units": 1,
    }
    state["last_user_action"] = result["action"]
    state["last_user_action_result"] = result
    state["user_action_history"].append(result)
    _record_user_step(state, result)
    _apply_interaction_effort(state, result["interaction_effort_units"])
    _record_user_action(state, result)
    _record_visible_message(
        state,
        "USER",
        "RECOMMENDERS",
        state["current_query"],
        "REFORMULATED_REQUEST",
        trace_fn,
    )
    state["request_send_traced"] = True
    # The following recommender response belongs to a visible Advisor Query,
    # not to the prepared Q0 round.  It therefore returns initiative to User.
    state["pending_query_response"] = True

    state["initiative"] = "RECOMMENDERS"
    if (
        state["user_turns"]
        >= state["behavior_parameters"]["episode_horizon_steps"]
    ):
        state["horizon_pending_response"] = True
        state["horizon_trigger_action"] = result["action"]
        state["horizon_response_completed"] = False
    return state


def _reuse_current_recommender_response(state, trace_fn=None, advisor_enabled=True):
    """Replay the current cached response without creating a new environment."""
    if not state.pop("pending_recommender_reuse", False):
        raise ValueError("A redundant QUERY_REFORMULATION reuse is required")
    state.pop("request_send_traced", None)
    query_key = state.get("current_query_key", "Q0")
    cached = state.get("recommender_response_cache", {}).get(query_key, {})
    outputs = list(cached.get(
        "recommender_outputs", state.get("recommender_outputs", [])
    ))
    _record_evaluation_event(
        state,
        "RECOMMENDER_REQUEST_SENT",
        {
            "query": state["current_query"],
            "prepared": False,
            "cache_reuse": True,
            "request_id": state.get("current_request_id"),
            "query_key": query_key,
        },
    )
    _record_evaluation_event(
        state,
        "RECOMMENDER_RESPONSE_REUSED",
        {
            "query": state["current_query"],
            "request_id": state.get("current_request_id"),
            "source": "FINITE_QUERY_RESPONSE_CACHE",
            "query_key": query_key,
            "recommender_ids": [
                output.get("recommender_id") for output in outputs
            ],
            "new_book_ids": [],
            "new_exposure_ids": [],
        },
    )
    visible_recommender_ids = _visible_recommender_ids(state, advisor_enabled)
    for output in outputs:
        if output.get("recommender_id") not in visible_recommender_ids:
            continue
        _record_visible_message(
            state,
            output["recommender_id"],
            "USER",
            output["response"],
            "RECOMMENDER_RESPONSE_REUSED",
            trace_fn,
        )
    query_response = bool(state.pop("pending_query_response", False))
    _mark_query_key_emitted(state, query_key)
    state.pop("pending_query_key", None)
    state["initiative"] = (
        "USER"
        if query_response or not _active_books(state)
        else "ADVISOR"
    )
    return _complete_pending_horizon(state)


def run_user_decisions(
    state,
    user,
    trace_fn=None,
    advisor_enabled=True,
    advisor_policy=_DEFAULT_ADVISOR_POLICY,
    advisor_model=None,
):
    _bind_attention_realization(state, user)
    state.setdefault("behavior_parameters", user_behavior_parameters())
    state.setdefault("item_detail_history", [])
    state.setdefault("item_detail_candidate_book_ids", [])
    state.setdefault("user_action_history", [])
    state.setdefault("progress", [])
    state.setdefault("unproductive_steps", 0)
    state.setdefault("interaction_effort_units", 0)
    state.setdefault("item_detail_sequence_active", False)
    state.setdefault("item_detail_phase", None)
    state.setdefault("processing_block_active", False)
    state.setdefault("processing_opportunity_available", True)
    state.setdefault("processing_resume_pending", False)
    state.setdefault("choice_sequence_active", False)
    state.setdefault("choice_passage_active", False)
    state.setdefault("choice_candidate_book_ids", [])
    state.setdefault("choice_current_book_id", None)
    state.setdefault("choice_failed_pending", False)
    state.setdefault("search_willingness", 1.0)
    state.setdefault("unproductive_book_streak", 0)
    _attention_exhausted(state)
    state.setdefault("pending_progress", None)
    _clear_changed_advisor_decline(state, user)
    while state["status"] == "RUNNING":
        action = next_user_action(
            user=user,
            exposures=state["exposures"],
            user_steps=state["user_turns"],
            processing_block_active=state["processing_block_active"],
            processing_opportunity_available=state[
                "processing_opportunity_available"
            ],
            processing_resume_pending=state["processing_resume_pending"],
            choice_sequence_active=state["choice_sequence_active"],
            choice_current_book_id=state["choice_current_book_id"],
            choice_candidate_book_ids=state["choice_candidate_book_ids"],
            choice_failed_pending=state["choice_failed_pending"],
            has_reconsiderable_shortlist=bool(
                _reconsiderable_shortlist(state, user)
            ),
            item_detail_sequence_active=state[
                "item_detail_sequence_active"
            ],
            has_pending_item_detail=bool(
                state["item_detail_candidate_book_ids"]
            ),
            search_willingness=state["search_willingness"],
            behavior_parameters=state["behavior_parameters"],
        )
        state["next_user_action"] = action
        if action in {"USER_PAUSED", "USER_STUCK"}:
            public_state = {
                "label": action,
                "unseen_books_remaining": any(
                    exposure.get("active") and not exposure.get("seen")
                    for exposure in state["exposures"]
                ),
                "reconsiderable_shortlist_book_ids": _reconsiderable_shortlist(
                    state, user
                ),
            }
            _record_evaluation_event(state, "USER_PUBLIC_STATE", public_state)
            if trace_fn:
                trace_fn(
                    "USER",
                    "SESSION",
                    {"event": "USER_PUBLIC_STATE", **public_state},
                )
        advisor_available = None

        if action == "PROCESS":
            process_decision = decide_process(
                user,
                state["exposures"],
                user.continuation_rng,
                search_willingness=state["search_willingness"],
                behavior_parameters=state["behavior_parameters"],
            )
            state["last_process_decision"] = process_decision
            _record_evaluation_event(
                state,
                "PROCESS_DECIDED",
                process_decision,
            )
            if trace_fn:
                trace_fn(
                    "USER",
                    "SESSION",
                    {"event": "PROCESS_DECISION", **process_decision},
                )
        _record_evaluation_event(
            state,
            "USER_ACTION_SELECTED",
            {
                "action": action,
                "search_willingness": state["search_willingness"],
                "choice_sequence_active": state["choice_sequence_active"],
                "choice_current_book_id": state["choice_current_book_id"],
                "item_detail_sequence_active": state[
                    "item_detail_sequence_active"
                ],
                "item_detail_candidate_book_ids": list(
                    state["item_detail_candidate_book_ids"]
                ),
                "processing_decision_state": processing_decision_state(
                    user,
                    state["exposures"],
                    state["behavior_parameters"],
                ),
                "processing_resume_pending": state[
                    "processing_resume_pending"
                ],
                "reconsiderable_shortlist_book_ids": (
                    _reconsiderable_shortlist(state, user)
                ),
            },
        )

        if action == "USER_STUCK":
            declined = state.get("advisor_declined_state")
            same_declined_state = bool(
                declined
                and declined["fingerprint"] == _user_visible_state_fingerprint(
                    state,
                    user,
                )
            )
            if advisor_enabled and not same_declined_state:
                advisor_available = bool(
                    get_valid_actions(
                        books=_active_books(state),
                        user=user,
                        query_constraints=state.get("query_constraints", {}),
                        trigger_type="USER_REQUEST",
                        request_reason="USER_STUCK",
                        advisor_state=state.get("advisor_state"),
                        critic_state=state,
                        exposures=state.get("exposures", []),
                    )
                )
            else:
                advisor_available = False
        elif action == "USER_PAUSED":
            if advisor_enabled:
                advisor_available = bool(
                    get_valid_actions(
                        books=_active_books(state),
                        user=user,
                        query_constraints=state.get("query_constraints", {}),
                        trigger_type="USER_REQUEST",
                        request_reason=action,
                        advisor_state=state.get("advisor_state"),
                        critic_state=state,
                        exposures=state.get("exposures", []),
                    )
                )
            else:
                advisor_available = False
        if action == "HORIZON_END":
            return _end_at_horizon(
                state,
                trigger_action=state.get("last_user_action"),
                response_completed=True,
            )

        guided_review_order_application = None
        if action == "PROCESS" and browsing_patience_reached(
            state["unproductive_book_streak"], state["behavior_parameters"],
        ):
            previous_book_states = None
            result = impatience_abandonment_decision(
                "USER_BROWSING_PATIENCE_EXHAUSTED"
            )
            recipient = "SESSION"
        elif action == "PROCESS":
            state["choice_passage_active"] = False
            state["processing_resume_pending"] = False
            state["processing_opportunity_available"] = False
            state["item_detail_sequence_active"] = False
            state["item_detail_candidate_book_ids"] = []
            previous_book_states = deepcopy(user.book_states)
            _reconsiderable_shortlist(state, user)
            guided_review_order = state.get("guided_review_order")
            result = process(
                user=user,
                books=state["books"],
                exposures=state["exposures"],
                search_willingness=state["search_willingness"],
                behavior_parameters=state["behavior_parameters"],
                preferred_book_ids=guided_review_order,
                canonical_disclosures=state.setdefault(
                    "canonical_disclosures", {}
                ),
            )
            guided_exposures = (
                result["processed_exposures"] if guided_review_order else []
            )
            if guided_review_order is not None and not guided_exposures:
                raise ValueError(
                    "GUIDED_REVIEW must be followed by processing its ordered queue"
                )
            if guided_exposures:
                first_processed_book_id = guided_exposures[0]["book_id"]
                expected_book_id = next(
                    (
                        book_id for book_id in guided_review_order
                        if any(
                            exposure["book_id"] == book_id
                            for exposure in guided_exposures
                        )
                    ),
                    None,
                )
                if first_processed_book_id != expected_book_id:
                    raise ValueError(
                        "GUIDED_REVIEW did not process the first available Book "
                        "in its public order"
                    )
                guide_record = next(
                    (
                        record
                        for record in reversed(
                            state.setdefault("guided_review_history", [])
                        )
                        if record.get("ordered_book_ids") == guided_review_order
                    ),
                    None,
                )
                guided_review_order_application = {
                    "ordered_book_ids": list(guided_review_order),
                    "guide_instance_id": (
                        guide_record.get("guide_instance_id")
                        if guide_record is not None
                        else None
                    ),
                    "guide_created_event_id": (
                        guide_record.get("created_event_id")
                        if guide_record is not None
                        else None
                    ),
                    "applied_after_advisor_action": state.get("last_action"),
                    "first_processed_book_id": first_processed_book_id,
                    "processed_exposure_ids": [
                        exposure["exposure_id"]
                        for exposure in guided_exposures
                    ],
                    "new_evidence": {
                        exposure["exposure_id"]: dict(
                            exposure["new_visible_evidence"]
                        )
                        for exposure in guided_exposures
                    },
                    "newly_revealed_preferences": {
                        feature: value
                        for exposure in guided_exposures
                        for feature, value in exposure[
                            "newly_revealed_preferences"
                        ].items()
                    },
                }
                if guide_record is not None:
                    guide_record["application_count"] = (
                        guide_record.get("application_count", 0) + 1
                    )
                    guide_record["last_processed_exposure_ids"] = [
                        exposure["exposure_id"]
                        for exposure in guided_exposures
                    ]
                    _mark_guide_first_book_processed(
                        state,
                        guide_record.get("guide_instance_id"),
                        first_processed_book_id,
                    )
            _apply_cognitive_units(
                state,
                result.get("cognitive_processing", False),
            )
            if result["progress"]:
                state["advisor_state"] = None
            state["processing_block_active"] = True
            if result["newly_revealed_preferences"]:
                _advance_evidence_version(state, "PROCESS_PREFERENCE_REVEALED")
            recipient = "SESSION"
        elif action == "PROCESS_CONTINUATION":
            result = decide_continue_processing(
                user,
                state["exposures"],
                user.continuation_rng,
                state["search_willingness"],
            )
            if result is None:
                result = {
                    "action": "PROCESS_CONTINUATION",
                    "response": "NO",
                    "probability": 0.0,
                    "continuation_draw": None,
                    "deterministic": True,
                }
            result["user_steps"] = 0
            result["interaction_effort_units"] = 0
            _record_continuation_draw(state, result)
            _record_evaluation_event(
                state,
                "PROCESS_CONTINUATION_DECIDED",
                result,
            )
            if result["response"] == "YES":
                # The continuation draw authorizes exactly the next unread
                # exposure.  Clearing the block causes the next loop to run
                # PROCESS once; keeping it active would draw forever.
                state["processing_block_active"] = False
                state["processing_opportunity_available"] = True
                state["processing_resume_pending"] = True
            else:
                state["processing_block_active"] = False
                state["processing_opportunity_available"] = False
                state["processing_resume_pending"] = False
            recipient = "SESSION"
        elif action == "ATTEMPT_CHOOSE":
            if not state["choice_sequence_active"]:
                _open_choice_sequence(state, user, trace_fn=trace_fn)
            if state["choice_current_book_id"] is None:
                if not state["choice_candidate_book_ids"]:
                    state["choice_failed_pending"] = not bool(
                        state.get("chosen_book_ids", [])
                    )
                    continue
                state["choice_current_book_id"] = state[
                    "choice_candidate_book_ids"
                ].pop(0)
            current_book_id = state["choice_current_book_id"]
            result = attempt_choose(
                user=user,
                exposures=state["exposures"],
                terminal=False,
                only_book_id=current_book_id,
                force_uncertain_decision=(
                    state["search_willingness"] == 0.0
                    or not advisor_enabled
                ),
                forced_decision_reason=(
                    "ATTENTION_EXHAUSTION"
                    if state["search_willingness"] == 0.0
                    else "NO_CHANNEL"
                    if not advisor_enabled
                    else "UNANSWERED"
                ),
            )
            # A shortlisted book remains eligible for a final choice after
            # attention is exhausted, but the offline evaluator must be able
            # to distinguish that exception from an ordinary choice.
            # Instrumentation only: it does not affect the state transition.
            result["forced_by_attention_exhaustion"] = (
                state["search_willingness"] <= 0.0
            )
            state["chosen_book_ids"] = list(dict.fromkeys(
                [
                    *state.get("chosen_book_ids", []),
                    *result["chosen_book_ids"],
                ]
            ))
            choice_attempt = result["attempts"][0]
            state["item_detail_candidate_book_ids"] = (
                [current_book_id]
                if (
                    choice_attempt["response"] == "UNCERTAIN"
                    and advisor_enabled
                    and state["search_willingness"] > 0.0
                ) else []
            )
            state["item_detail_sequence_active"] = bool(
                state["item_detail_candidate_book_ids"]
            )
            state["item_detail_phase"] = (
                "CHOOSE" if state["item_detail_sequence_active"] else None
            )
            if not state["item_detail_sequence_active"]:
                state["choice_current_book_id"] = None
                if not state["choice_candidate_book_ids"]:
                    if state.get("chosen_book_ids", []):
                        result["terminal_status"] = "CHOSEN"
                    else:
                        state["choice_failed_pending"] = True
            recipient = "SESSION"
        elif action == "ITEM_DETAIL_REQUEST":
            result = _next_item_detail_request(
                state,
                user,
                trace_fn=trace_fn,
                advisor_policy=advisor_policy,
                advisor_model=advisor_model,
            )
            if result is None:
                state["item_detail_sequence_active"] = False
                state["item_detail_phase"] = None
                continue
            recipient = result["recipient"]
        elif action == "CHOICE_FAILED":
            state["choice_failed_pending"] = False
            state["choice_sequence_active"] = False
            state["choice_current_book_id"] = None
            state["processing_resume_pending"] = False
            result = {
                "action": "CHOICE_FAILED",
                "response": "NO_SELECTION",
                "progress": False,
                "user_steps": 0,
                "interaction_effort_units": 0,
            }
            _record_evaluation_event(state, "CHOICE_FAILED", result)
            _record_visible_message(
                state,
                "USER",
                "ADVISOR",
                "User could not choose any shortlisted book.",
                "CHOICE_FAILED",
                trace_fn,
            )
            recipient = "ADVISOR"
        elif action == "USER_PAUSED":
            # Preserve the previous pause behavior: the User can request help
            # or abandon under the existing stochastic abandonment model.
            result = stuck_decision(
                user=user,
                exposures=state["exposures"],
                user_steps=state["user_turns"],
                unproductive_steps=state["unproductive_steps"],
                rng=user.abandonment_rng,
                advisor_available=advisor_available,
                abandonment_reason=(
                    "NO_FURTHER_INFORMATIVE_ACTION"
                    if not advisor_available else None
                ),
                behavior_parameters=state["behavior_parameters"],
            )
            if result["action"] == "ASK_ADVISOR":
                state["pending_user_request_reason"] = "USER_PAUSED"
            _record_abandonment_draw(state, result)
            recipient = (
                "ADVISOR" if result["action"] == "ASK_ADVISOR" else "SESSION"
            )
        elif action == "USER_STUCK":
            if any(
                book_state["status"] == "CHOSEN"
                for book_state in user.book_states.values()
            ):
                state["status"] = "CHOSEN"
                state["initiative"] = "NONE"
                state["next_user_action"] = None
                _record_session_end(state)
                return state
            state["item_detail_sequence_active"] = False
            result = stuck_decision(
                user=user,
                exposures=state["exposures"],
                user_steps=state["user_turns"],
                unproductive_steps=state["unproductive_steps"],
                rng=user.abandonment_rng,
                advisor_available=advisor_available,
                abandonment_reason=(
                    "ADVISOR_DECLINED_WHILE_USER_STUCK"
                    if same_declined_state
                    else (
                        "NO_FURTHER_INFORMATIVE_ACTION"
                        if not advisor_available
                        else None
                    )
                ),
                behavior_parameters=state["behavior_parameters"],
            )
            _record_abandonment_draw(state, result)
            if result["action"] == "ASK_ADVISOR":
                state["pending_user_request_reason"] = "USER_STUCK"
            recipient = (
                "ADVISOR" if result["action"] == "ASK_ADVISOR" else "SESSION"
            )
        elif action == "USER_ATTENTION_EXHAUSTED":
            result = attention_exhaustion_decision()
            recipient = "SESSION"
        else:
            raise ValueError(f"Unknown User action: {action}")

        state["last_user_action"] = result["action"]
        state["last_user_action_result"] = result
        state["user_action_history"].append(result)
        _record_user_step(state, result)
        _apply_interaction_effort(
            state,
            result.get("interaction_effort_units", 0),
        )
        _record_user_action(
            state,
            result,
            previous_book_states=(
                previous_book_states if action == "PROCESS" else None
            ),
            user=user,
        )
        if guided_review_order_application is not None:
            _record_evaluation_event(
                state,
                "GUIDED_REVIEW_ORDER_APPLIED",
                guided_review_order_application,
            )

        if result["action"] == "PROCESS":
            for book_id in result["processed_book_ids"]:
                if user.book_states[book_id]["status"] == "SHORTLISTED":
                    state["unproductive_book_streak"] = 0
                else:
                    state["unproductive_book_streak"] += 1
            newly_revealed = result["newly_revealed_preferences"]
            _record_preference_revelation(
                state,
                newly_revealed,
                origin="PROCESS",
                trace_fn=trace_fn,
                book_id=(result["processed_book_ids"][0]
                         if result["processed_book_ids"] else None),
                exposure_ids=result["processed_exposure_ids"],
            )

        if result["action"] == "ITEM_DETAIL_REQUEST":
            _record_visible_message(
                state,
                "USER",
                result["recipient"],
                result["question"],
                "ITEM_DETAIL_REQUEST",
                trace_fn,
            )

        if trace_fn and result["action"] != "ITEM_DETAIL_REQUEST":
            trace_fn("USER", recipient, result)

        if result.get("terminal_status"):
            state["status"] = result["terminal_status"]
            state["initiative"] = "NONE"
            state["next_user_action"] = None
            _record_session_end(state)
            return state
        if result["action"] == "ITEM_DETAIL_REQUEST":
            state["initiative"] = "ITEM_DETAIL"
            state["next_user_action"] = None
            if (
                state["user_turns"]
                >= state["behavior_parameters"]["episode_horizon_steps"]
            ):
                state["horizon_pending_response"] = True
                state["horizon_trigger_action"] = result["action"]
                state["horizon_response_completed"] = False
            return state
        if (
            state["user_turns"]
            >= state["behavior_parameters"]["episode_horizon_steps"]
        ):
            return _end_at_horizon(
                state,
                trigger_action=result["action"],
                response_completed=True,
            )
        if result["action"] == "ASK_ADVISOR":
            state["initiative"] = "ADVISOR"
            state["next_user_action"] = None
            return state
        if result["action"] == "CHOICE_FAILED":
            state["initiative"] = "ADVISOR"
            state["pending_user_request_reason"] = "CHOICE_FAILED"
            state["next_user_action"] = None
            return state

    _record_session_end(state)
    return state


def _item_detail_visible_response(book, feature_id, value):
    """Render one canonical Book fact as the User-facing Advisor message."""
    book_id = book.get("book_id")
    title = book.get("title")
    if not isinstance(book_id, str) or not book_id:
        raise ValueError("ITEM_DETAIL Book requires a public book_id")
    if not isinstance(title, str) or not title:
        raise ValueError("ITEM_DETAIL Book requires a public title")
    if not isinstance(feature_id, str) or not feature_id:
        raise ValueError("ITEM_DETAIL feature must be a non-empty string")
    if not isinstance(value, str) or not value:
        raise ValueError("ITEM_DETAIL value must be a non-empty string")
    return (
        f'Book {book_id} ("{title}"): '
        f"{feature_id.replace('_', ' ')} is {value.replace('_', ' ')}."
    )


def run_advisor_after_item_detail(
    state,
    user,
    trace_fn=None,
    advisor_policy=_DEFAULT_ADVISOR_POLICY,
    advisor_model=None,
):
    """Resolve one generic detail request through the active Advisor policy."""
    _bind_attention_realization(state, user)
    request = state.get("last_user_action_result") or {}
    if request.get("action") != "ITEM_DETAIL_REQUEST":
        raise ValueError("An ITEM_DETAIL_REQUEST is required")
    if request.get("detail_decision", {}).get("phase") != "CHOOSE":
        raise ValueError("ITEM_DETAIL_REQUEST is available only during CHOOSE")
    if _attention_exhausted(state):
        raise ValueError("ITEM_DETAIL response requires positive search_willingness")

    book = next(
        (
            candidate
            for candidate in state["books"]
            if candidate["book_id"] == request["book_id"]
        ),
        None,
    )
    if book is None:
        raise ValueError(
            f"Unknown Book for ITEM_DETAIL_REQUEST: {request['book_id']}"
        )

    detail_context, selection = _select_item_detail_feature(
        state,
        user,
        request["book_id"],
        advisor_policy=advisor_policy,
        advisor_model=advisor_model,
    )
    if selection["validation_status"] != "VALID":
        record = {
            "advisor_context_contract_version": _ADVISOR_CONTEXT_CONTRACT_VERSION,
            "book_id": request["book_id"],
            "phase": request["detail_decision"]["phase"],
            "response": "UNANSWERED",
            "failure_reason": selection["validation_reason"],
            "failure_origin": selection.get(
                "failure_origin", "ITEM_DETAIL_SPECIALIST",
            ),
            "failure_consequence": "FORCED_UNANSWERED",
            "parameter_source": selection.get("parameter_source"),
            "detail_context": deepcopy(detail_context),
            "specialist": {
                "item_detail": {
                    "output": None,
                    "validation_status": selection.get("validation_status"),
                    "validation_reason": selection.get("validation_reason"),
                    "attempts": deepcopy(selection.get("validation_attempts", [])),
                    "request_snapshot": deepcopy(
                        selection.get("item_detail_request_snapshot")
                    ),
                },
            },
            "selection": selection,
        }
        request["detail_response"] = record
        state.setdefault("item_detail_history", []).append(record)
        _record_evaluation_event(state, "ITEM_DETAIL_UNANSWERED", record)
        _apply_interaction_effort(state, 1)
        _finalize_pending_progress(state, False)
        state["item_detail_candidate_book_ids"] = []
        state["item_detail_sequence_active"] = False
        state["item_detail_phase"] = None
        forced_result = attempt_choose(
            user=user,
            exposures=state["exposures"],
            terminal=False,
            only_book_id=request["book_id"],
            force_uncertain_decision=True,
            forced_decision_reason="UNANSWERED",
        )
        forced_result["forced_by_attention_exhaustion"] = False
        forced_result["after_item_detail_failure"] = True
        state["chosen_book_ids"] = list(dict.fromkeys([
            *state.get("chosen_book_ids", []),
            *forced_result["chosen_book_ids"],
        ]))
        state["choice_current_book_id"] = None
        if not state.get("choice_candidate_book_ids", []):
            if state.get("chosen_book_ids", []):
                forced_result["terminal_status"] = "CHOSEN"
            else:
                state["choice_failed_pending"] = True
        _record_evaluation_event(state, "CHOICE_ATTEMPTED", forced_result)
        if forced_result.get("terminal_status"):
            state["status"] = forced_result["terminal_status"]
            state["initiative"] = "NONE"
            state["next_user_action"] = None
            _record_session_end(state)
            return state
        state["initiative"] = "USER"
        return _complete_pending_horizon(state)

    feature_id = selection["feature_id"]
    value = book["features"].get(feature_id)
    if value is None:
        raise ValueError("ITEM_DETAIL selected feature is absent from canonical profile")
    detail = {
        "provider": "ADVISOR_POLICY",
        "source": "CANONICAL_BOOK_PROFILE",
        "book_id": request["book_id"],
        "feature": feature_id,
        "value": value,
        "feature_evidence": book.get("feature_evidence", {}).get(
            feature_id
        ),
        "selection": selection,
        "detail_context": detail_context,
        # This is an execution trace, not a User message.  Retain the compact
        # structured fact for technical audit while rendering the visible
        # message below in readable book/feature/value form.
        "technical_response": {"value": value},
        "response": _item_detail_visible_response(book, feature_id, value),
    }
    new_disclosures = disclose_canonical_features(
        state.setdefault("canonical_disclosures", {}),
        request["book_id"],
        {feature_id: value},
    )
    _record_visible_message(
        state,
        "ADVISOR",
        "USER",
        detail["response"],
        "ITEM_DETAIL_RESPONSE",
        trace_fn,
    )

    book_state = user.book_states[request["book_id"]]
    previous_utility = book_state["perceived_utility"]
    previous_status = book_state["status"]
    new_evidence = user.update_book_evidence(
        request["book_id"],
        {feature_id: detail["value"]},
        reference=True,
        reevaluate=False,
        articulate=False,
    )
    newly_revealed_preferences = reveal_preferences_from_effective_evidence(
        user,
        new_evidence,
    )
    book_state = user.book_states[request["book_id"]]
    outcome = (
        "MATCH"
        if detail["value"] == user.latent_preferences[feature_id]
        else "MISMATCH"
    )
    record = {
        "advisor_context_contract_version": _ADVISOR_CONTEXT_CONTRACT_VERSION,
        **detail,
        "phase": request["detail_decision"]["phase"],
        "request_decision": request.get("detail_decision"),
        "outcome": outcome,
        "new_visible_evidence": new_evidence,
        "new_canonical_disclosures": new_disclosures,
        "newly_revealed_preferences": newly_revealed_preferences,
        "previous_perceived_utility": previous_utility,
        "perceived_utility": book_state["perceived_utility"],
        "previous_status": previous_status,
        "status": book_state["status"],
        "parameter_source": selection.get("parameter_source"),
        "common_rule": (
            {
                "effective_detail_feature_ids": list(
                    detail_context["effective_detail_feature_ids"]
                ),
                "selected_feature_id": feature_id,
            }
            if selection.get("parameter_source") == "COMMON_ITEM_DETAIL_RULE"
            else None
        ),
        "specialist": (
            {
                "item_detail": {
                    "output": {"feature_id": feature_id},
                    "validation_status": selection.get("validation_status"),
                    "validation_reason": selection.get("validation_reason"),
                    "attempts": deepcopy(selection.get("validation_attempts", [])),
                    "request_snapshot": deepcopy(
                        selection.get("item_detail_request_snapshot")
                    ),
                },
            }
            if state.get("item_detail_specialist_ablation", False)
            else {}
        ),
    }
    state.setdefault("item_detail_history", []).append(record)
    request["detail_response"] = record
    _record_evaluation_event(
        state,
        "ITEM_DETAIL_RESPONSE_INTEGRATED",
        record,
    )
    _record_preference_revelation(
        state,
        newly_revealed_preferences,
        origin="ITEM_DETAIL",
        trace_fn=trace_fn,
        book_id=request["book_id"],
    )
    _apply_interaction_effort(state, 1)
    _finalize_pending_progress(state, bool(new_evidence))
    # The detail is consumed immediately. A feature is never requested twice
    # for a Book; CHOOSE may request another still-unknown feature only while
    # its own decision interval remains unresolved.
    state["item_detail_candidate_book_ids"] = []
    state["item_detail_sequence_active"] = False
    state["item_detail_phase"] = None
    if new_evidence:
        state["advisor_state"] = None
        _advance_evidence_version(state, "ITEM_DETAIL")
    state["initiative"] = "USER"
    return _complete_pending_horizon(state)


def run_recommender_round(
    state,
    user,
    recommender_models=None,
    advisor_model=None,
    trace_fn=None,
    advisor_enabled=True,
    recommender_response_ledger=None,
):
    _archive_current_request(state, user)
    state["recommender_round"] += 1
    request_id = f"Q{state['recommender_round']:02d}"
    state["current_request_id"] = request_id
    state["current_request_query"] = state["current_query"]
    _mark_query_key_emitted(state, state.get("current_query_key", "Q0"))
    state.pop("pending_query_key", None)

    shortlisted_book_ids_before = []
    active_book_ids_before = []
    if state["recommender_round"] > 1:
        retained_ids = {
            exposure["book_id"]
            for exposure in state["exposures"]
            if exposure.get("active")
        }
        active_book_ids_before = sorted(retained_ids)
        shortlisted_book_ids_before = sorted({
            exposure["book_id"]
            for exposure in state["exposures"]
            if (
                exposure.get("active")
                and user.book_states.get(exposure["book_id"], {}).get("status")
                == "SHORTLISTED"
            )
        })
        retained_books = [
            book for book in state["books"] if book["book_id"] in retained_ids
        ]
        retained_exposures = [
            exposure
            for exposure in state["exposures"]
            if exposure["book_id"] in retained_ids and exposure.get("active")
        ]
        state["books"] = retained_books
        state["exposures"] = retained_exposures
        state["recommender_outputs"] = []
        state["advisor_state"] = None
        state["item_detail_sequence_active"] = False
    state["unresolved_books"] = []

    _record_evaluation_event(
        state,
        "RECOMMENDER_REQUEST_SENT",
        {
            "query": state["current_request_query"],
            "prepared": False,
        },
    )

    if not state.pop("request_send_traced", False):
        _record_visible_message(
            state,
            "USER",
            "RECOMMENDERS",
            state["current_query"],
            "RECOMMENDATION_REQUEST",
            trace_fn,
        )

    recommender_arguments = {
        "models": recommender_models,
        "ledger_scope": {
            "episode_id": state.get("episode_id"),
            "query_key": state.get("current_query_key", "Q0"),
            "environment_version": state.get("environment_version"),
        },
    }
    environment_scope = dict(recommender_arguments["ledger_scope"])
    _load_canonical_registries_from_ledger(state, recommender_response_ledger)
    frozen_environment = (
        recommender_response_ledger.load_environment_unit(environment_scope)
        if recommender_response_ledger is not None else None
    )
    if recommender_response_ledger is not None:
        recommender_arguments["response_ledger"] = recommender_response_ledger
    usage_events = current_llm_usage_events()
    environment_event_start = (
        len(usage_events) if usage_events is not None else None
    )
    if frozen_environment is None:
        recommender_outputs = run_recommenders(
            state["current_query"], **recommender_arguments
        )
        recommender_outputs, unavailable_recommender_outputs = (
            partition_recommender_outputs(recommender_outputs)
        )
        environment_content_failure = None
        try:
            extracted_batch = (
                extract_recommendation_batch(
                    recommender_outputs,
                    model=advisor_model,
                    request_id=request_id,
                    query_constraints=state["query_constraints"],
                )
                if recommender_outputs else {"books": []}
            )
            profiled_books = _profile_books(
                extracted_batch["books"],
                state["query_constraints"],
                advisor_model,
                state["query_constraint_evidence"],
                unresolved_books=state["unresolved_books"],
                environment_version=state["environment_version"],
                canonical_profile_registry=state["canonical_profile_registry"],
                constraint_assessment_registry=state[
                    "constraint_assessment_registry"
                ],
            )
        except EnvironmentContentError as error:
            extracted_batch = {"books": []}
            profiled_books = []
            environment_content_failure = {
                "reason": "ENVIRONMENT_CONTENT_UNUSABLE",
                "stage": error.stage or "unknown",
                "message": str(error),
            }
        if extracted_batch["books"] and not profiled_books and state["unresolved_books"]:
            environment_content_failure = {
                "reason": "ENVIRONMENT_CONTENT_UNUSABLE",
                "stage": "book_enrichment",
                "message": "No extracted Book could be enriched.",
            }
        recommender_outputs = classify_recommender_outputs(
            recommender_outputs, extracted_batch["books"]
        )
        environment_events = (
            deepcopy(usage_events[environment_event_start:])
            if environment_event_start is not None else []
        )
        environment_usage = usage_snapshot(environment_events, [])
        if recommender_response_ledger is not None:
            _store_canonical_registries_in_ledger(
                state, recommender_response_ledger
            )
            recommender_response_ledger.store_environment_unit(
                environment_scope,
                {
                    "recommender_outputs": recommender_outputs,
                    "unavailable_recommender_outputs": unavailable_recommender_outputs,
                    "profiled_books": profiled_books,
                    "unresolved_books": state["unresolved_books"],
                    "content_failure": environment_content_failure,
                    "usage": environment_usage,
                },
            )
        environment_materialized = True
        environment_event_indexes = (
            list(range(environment_event_start, len(usage_events)))
            if environment_event_start is not None else []
        )
    else:
        recommender_outputs = deepcopy(frozen_environment["recommender_outputs"])
        unavailable_recommender_outputs = deepcopy(
            frozen_environment["unavailable_recommender_outputs"]
        )
        profiled_books = deepcopy(frozen_environment["profiled_books"])
        state["unresolved_books"] = deepcopy(frozen_environment["unresolved_books"])
        environment_content_failure = deepcopy(
            frozen_environment.get("content_failure")
        )
        environment_usage = deepcopy(frozen_environment.get("usage"))
        if environment_usage is None:
            raise ValueError(
                "Frozen lazy environment unit lacks usage provenance"
            )
        if profiled_books:
            profiles, assessments = seed_canonical_registries(
                profiled_books,
                state["query_constraints"],
                state["environment_version"],
            )
            _merge_canonical_registry(
                state["canonical_profile_registry"], profiles, "profile"
            )
            _merge_canonical_registry(
                state["constraint_assessment_registry"],
                assessments,
                "constraint assessment",
            )
        _store_canonical_registries_in_ledger(
            state, recommender_response_ledger
        )
        environment_materialized = False
        environment_event_indexes = []
    _record_shared_lazy_environment_usage(
        state,
        environment_scope,
        environment_usage,
        materialized=environment_materialized,
        event_indexes=environment_event_indexes,
    )
    state["environment_content_failure"] = environment_content_failure
    if environment_content_failure is not None:
        _record_evaluation_event(
            state,
            "RECOMMENDER_CONTENT_UNUSABLE",
            {
                "query_key": state.get("current_query_key", "Q0"),
                **environment_content_failure,
            },
        )
    state["recommender_outputs"] = recommender_outputs
    state["unavailable_recommender_outputs"] = unavailable_recommender_outputs
    state.setdefault("recommender_response_cache", {})[
        state.get("current_query_key", "Q0")
    ] = {
        "recommender_outputs": deepcopy(recommender_outputs),
        "unavailable_recommender_outputs": deepcopy(unavailable_recommender_outputs),
    }
    (
        merged_books,
        merged_exposures,
        catalog_changed,
        merge_continuity,
    ) = _merge_round_books(state, user, profiled_books)
    retained_by_id = {book["book_id"]: book for book in state["books"]}
    for book in state["books"]:
        book["exposures"] = [
            exposure for exposure in state["exposures"]
            if exposure["book_id"] == book["book_id"]
        ]
    for book in merged_books:
        retained = retained_by_id.get(book["book_id"])
        if retained is None:
            state["books"].append(book)
        else:
            retained.update({
                key: value for key, value in book.items() if key != "exposures"
            })
            retained["exposures"].extend(book["exposures"])
    state["exposures"].extend(merged_exposures)
    if any(
        exposure.get("active") and not exposure.get("seen")
        for exposure in merged_exposures
    ):
        state["processing_opportunity_available"] = True
    filter_result = _apply_constraint_filter(state)
    _extend_guided_review_order(state, merged_exposures)
    if state["recommender_round"] > 1:
        active_book_ids_after = sorted({
            exposure["book_id"]
            for exposure in state["exposures"]
            if exposure.get("active")
        })
        shortlisted_book_ids_after = sorted({
            exposure["book_id"]
            for exposure in state["exposures"]
            if (
                exposure.get("active")
                and user.book_states.get(exposure["book_id"], {}).get("status")
                == "SHORTLISTED"
            )
        })
        retained_shortlist_ids = sorted(
            set(shortlisted_book_ids_before) & set(shortlisted_book_ids_after)
        )
        filtered_ids = {
            book["book_id"]
            for book in (filter_result or {}).get("filtered_books", [])
        }
        lost_shortlist_ids = sorted(
            set(shortlisted_book_ids_before) - set(shortlisted_book_ids_after)
        )
        retained_active_book_ids = sorted(
            set(active_book_ids_before) & set(active_book_ids_after)
        )
        lost_active_book_ids = sorted(
            set(active_book_ids_before) - set(active_book_ids_after)
        )
        _record_evaluation_event(
            state,
            "REFORMULATION_CONTINUITY",
            {
                "shortlisted_book_ids_before": shortlisted_book_ids_before,
                "shortlisted_book_ids_after": shortlisted_book_ids_after,
                "retained_shortlist_ids": retained_shortlist_ids,
                "lost_shortlist_ids": lost_shortlist_ids,
                "lost_shortlist_reasons": {
                    book_id: (
                        "CONSTRAINT_FILTER"
                        if book_id in filtered_ids
                        else "NO_LONGER_ACTIVE"
                    )
                    for book_id in lost_shortlist_ids
                },
                "active_book_ids_before": active_book_ids_before,
                "active_book_ids_after": active_book_ids_after,
                "retained_active_book_ids": retained_active_book_ids,
                "lost_active_book_ids": lost_active_book_ids,
                "lost_active_book_reasons": {
                    book_id: (
                        "CONSTRAINT_FILTER"
                        if book_id in filtered_ids
                        else "NO_LONGER_ACTIVE"
                    )
                    for book_id in lost_active_book_ids
                },
                **merge_continuity,
            },
        )
    visible_recommender_ids = _visible_recommender_ids(
        state,
        advisor_enabled,
    )
    for output in recommender_outputs:
        if output["recommender_id"] not in visible_recommender_ids:
            continue
        _record_visible_message(
            state,
            output["recommender_id"],
            "USER",
            output["response"],
            "RECOMMENDER_RESPONSE",
            trace_fn,
        )
    if state.get("pending_progress") is not None:
        _finalize_pending_progress(state, bool(state["exposures"]))
    query_response = bool(state.pop("pending_query_response", False))
    state["initiative"] = (
        "USER"
        if query_response or not _active_books(state)
        else "ADVISOR"
    )
    _record_recommender_environment(
        state,
        prepared=False,
        user_visible=bool(visible_recommender_ids),
        visible_recommender_ids=visible_recommender_ids,
    )
    return _complete_pending_horizon(state)


def run_advisor_decision(
    state,
    user,
    trigger_type,
    request_reason=None,
    print_fn=print,
    trace_fn=None,
    advisor_model=None,
    advisor_policy=_DEFAULT_ADVISOR_POLICY,
    allow_query_reformulation=True,
):
    """Execute one final Advisor selection for one Advisor opportunity.

    A policy may deliberate internally before returning its selection.  That
    work does not create messages, consume User attention, or mutate session
    state here; this function applies exactly the returned final action.
    """
    state.setdefault("behavior_parameters", user_behavior_parameters())
    _bind_attention_realization(state, user)
    state.setdefault("interaction_effort_units", 0)
    state.setdefault("processing_resume_pending", False)
    state.setdefault("evidence_version", 0)
    state.setdefault("canonical_disclosures", {})
    state.setdefault("emitted_query_keys", [])
    _clear_changed_advisor_decline(state, user)
    if state.get("initiative") != "ADVISOR":
        raise ValueError("Advisor may act only when it has initiative")
    if not isinstance(allow_query_reformulation, bool):
        raise ValueError("allow_query_reformulation must be a boolean")
    if trigger_type == "PREFERENCE_RESPONSE":
        if state.pop("pending_advisor_trigger", None) != "PREFERENCE_RESPONSE":
            raise ValueError(
                "PREFERENCE_RESPONSE requires a pending User preference answer"
            )
    if _attention_exhausted(state):
        _record_evaluation_event(
            state,
            "ADVISOR_TURN_BLOCKED",
            {
                "reason": "ATTENTION_EXHAUSTED",
                "trigger_type": trigger_type,
                "request_reason": request_reason,
            },
        )
        state["initiative"] = "USER"
        state["next_user_action"] = None
        return state
    decision_books = _active_books(state)
    policy = (
        select_llm_advisor_action
        if advisor_policy is _DEFAULT_ADVISOR_POLICY
        else advisor_policy
    )
    if policy is None:
        raise ValueError("Advisor policy is disabled")
    if not callable(policy):
        raise ValueError("advisor_policy must be callable or None")
    fingerprint_before_action = _user_visible_state_fingerprint(state, user)
    valid_actions = get_valid_actions(
        books=decision_books,
        user=user,
        query_constraints=state["query_constraints"],
        trigger_type=trigger_type,
        request_reason=request_reason,
        advisor_state=state.get("advisor_state"),
        critic_state=state,
        exposures=state.get("exposures", []),
    )
    # M12 is an explicitly Query-free, offline diagnostic regime.  Removing
    # the action before policy selection keeps Fixed/Uniform action domains
    # comparable and makes it impossible to materialize a lazy environment
    # unit. Production keeps the default ``True``.
    if not allow_query_reformulation:
        valid_actions = [
            action for action in valid_actions
            if action != "QUERY_REFORMULATION"
        ]
    if not valid_actions:
        state["initiative"] = "USER"
        return state
    advisor_context = build_advisor_context(
        state,
        user,
        trigger_type=trigger_type,
        request_reason=request_reason,
    )
    if not allow_query_reformulation:
        advisor_context["action_cards"] = [
            card for card in advisor_context["action_cards"]
            if card["action"] != "QUERY_REFORMULATION"
        ]
    policy_arguments = {
        "trigger_type": trigger_type,
        "request_reason": request_reason,
        "advisor_context": advisor_context,
        "model": advisor_model,
    }
    if policy is select_uniform_valid_action:
        selection = policy(
            **policy_arguments,
            valid_actions=list(valid_actions),
            rng=user.uniform_action_rng,
        )
    elif policy is select_fixed_priority_action:
        selection = policy(
            **policy_arguments,
            valid_actions=list(valid_actions),
            interaction_history=_completed_advisor_action_history(state),
        )
    else:
        selection = policy(
            **policy_arguments,
            valid_actions=list(valid_actions),
        )
    if not isinstance(selection, dict):
        raise ValueError("Advisor policy must return an object")
    action = selection.get("action")
    if action not in valid_actions:
        raise ValueError(
            f"Advisor policy selected invalid action {action!r}; "
            f"valid actions: {valid_actions}"
        )
    feature_id = selection.get("feature_id", "")
    guide_order = selection.get("guide_order", [])
    guide_feature_ids = selection.get("guide_feature_ids", {})
    valid_feature_ids = set()
    if not isinstance(feature_id, str):
        raise ValueError("feature_id must be a string")
    if not isinstance(guide_order, list) or not all(
        isinstance(book_id, str) for book_id in guide_order
    ):
        raise ValueError("guide_order must be a list of Book IDs")
    if (
        not isinstance(guide_feature_ids, dict)
        or not all(
            isinstance(book_id, str) and isinstance(feature, str)
            for book_id, feature in guide_feature_ids.items()
        )
    ):
        raise ValueError("guide_feature_ids must map Book IDs to feature IDs")
    endorse_book_id = selection.get("book_id", "")
    if endorse_book_id and action != "ENDORSE_BOOK":
        raise ValueError("Only ENDORSE_BOOK may select a book_id")
    if action == "ENDORSE_BOOK":
        endorse_book_ids = next(
            card["parameters"]["book_id"]["allowed_values"]
            for card in advisor_context["action_cards"]
            if card["action"] == "ENDORSE_BOOK"
        )
        if endorse_book_id not in endorse_book_ids:
            raise ValueError(
                "ENDORSE_BOOK requires a book_id selected from its Action Card"
            )
        if feature_id or guide_order or guide_feature_ids:
            raise ValueError("ENDORSE_BOOK requires empty feature and Guide parameters")
    elif action == "PREFERENCE_ELICITATION":
        valid_feature_ids = {
            feature_id
            for card in advisor_context["action_cards"]
            if card["action"] == "PREFERENCE_ELICITATION"
            for feature_id in card["parameters"]["feature_id"]["allowed_values"]
        }
        if feature_id not in valid_feature_ids:
            raise ValueError(
                "PREFERENCE_ELICITATION requires a valid feature_id selected from "
                "its Action Card"
            )
        if guide_order or guide_feature_ids:
            raise ValueError("PREFERENCE_ELICITATION requires an empty guide_order")
    elif action == "GUIDED_REVIEW":
        valid_guide_book_ids = active_guide_book_ids(
            decision_books,
            state.get("exposures", []),
        )
        if (
            len(guide_order) != len(valid_guide_book_ids)
            or len(set(guide_order)) != len(guide_order)
            or set(guide_order) != set(valid_guide_book_ids)
        ):
            raise ValueError(
                "GUIDED_REVIEW requires guide_order to be a duplicate-free "
                "permutation of active Books"
            )
        if feature_id:
            raise ValueError("GUIDED_REVIEW requires an empty feature_id")
        feature_domains = next(
            (
                card.get("parameters", {})
                .get("guide_feature_ids", {})
                .get("domains_by_book", {})
                for card in advisor_context["action_cards"]
                if card.get("action") == "GUIDED_REVIEW"
            ),
            {},
        )
        expected_feature_books = {
            book_id for book_id, domain in feature_domains.items() if domain
        }
        if set(guide_feature_ids) != expected_feature_books or any(
            guide_feature_ids[book_id] not in feature_domains[book_id]
            for book_id in expected_feature_books
        ):
            raise ValueError(
                "GUIDED_REVIEW requires one feature from each Book disclosure domain"
            )
    elif action == "QUERY_REFORMULATION":
        valid_query_feature_ids = {
            candidate
            for card in advisor_context["action_cards"]
            if card["action"] == "QUERY_REFORMULATION"
            for candidate in card.get("parameters", {}).get(
                "feature_id", {}
            ).get("allowed_values", [])
        }
        if not feature_id or feature_id not in valid_query_feature_ids:
            raise ValueError(
                "QUERY_REFORMULATION requires an exact revealed feature_id from its Action Card"
            )
        if guide_order or guide_feature_ids:
            raise ValueError("QUERY_REFORMULATION requires empty Guide parameters")
    elif feature_id:
        raise ValueError(
            "Only PREFERENCE_ELICITATION may select a feature_id"
        )
    elif guide_order or guide_feature_ids:
        raise ValueError("Only GUIDED_REVIEW may select guide_order")
    required_attention_units = _advisor_action_attention_units(action)
    if required_attention_units > _remaining_attention_units(state):
        _record_evaluation_event(
            state,
            "ADVISOR_ACTION_BLOCKED",
            {
                "reason": "INSUFFICIENT_ATTENTION",
                "action": action,
                "required_attention_units": required_attention_units,
                "trigger_type": trigger_type,
                "request_reason": request_reason,
                "selection_origin": selection.get("selection_origin"),
                "selector_decision_usage": _selector_decision_usage(selection),
            },
        )
        state["last_selection"] = selection
        state["initiative"] = "USER"
        state["next_user_action"] = None
        blocked_result = {}
        _apply_unchanged_advisor_turn_consequence(
            state,
            user,
            trigger_type=trigger_type,
            request_reason=request_reason,
            selection_origin=selection.get("selection_origin"),
            fingerprint_before=fingerprint_before_action,
            result=blocked_result,
        )
        if blocked_result.get("terminal_status"):
            state["status"] = blocked_result["terminal_status"]
            state["initiative"] = "NONE"
            _record_session_end(state)
        return state
    planner_proposal = selection.get("planner_proposal")
    planner_plan = (
        deepcopy(planner_proposal.get("plan"))
        if isinstance(planner_proposal, dict)
        else deepcopy(selection.get("plan"))
    )
    final_selection = {
        "action": action,
        "feature_id": feature_id,
        "book_id": endorse_book_id,
        "guide_order": list(guide_order),
        "guide_feature_ids": dict(guide_feature_ids),
        "reason": selection.get("reason"),
        "plan": deepcopy(selection.get("plan")),
    }
    parameter_source = selection.get("parameter_source")
    if not isinstance(parameter_source, str):
        parameter_source = {
            "ALWAYS_SILENT": "ALWAYS_SILENT_RULE",
            "FIXED_PRIORITY_POLICY": "FIXED_RULE",
            "UNIFORM_ACTION_POLICY": "UNIFORM_DRAW",
            "HEURISTIC_ACTION_POLICY": "HEURISTIC_RULE",
        }.get(selection.get("policy"), "PLANNER")
    planner_trace = {
        "output": deepcopy(planner_proposal),
        "validation_status": selection.get("validation_status"),
        "validation_reason": selection.get("validation_reason"),
        "audit": deepcopy(selection.get("planner_audit")),
        "attempts": deepcopy(selection.get("validation_attempts", []))[:1],
        "request_snapshot": deepcopy(selection.get("planner_request_snapshot")),
    }
    specialist_trace = {
        "guide": deepcopy(selection.get("guide_specialist_selection")),
        "item_detail": None,
    }
    action_selection_mode = (
        "FORCED" if len(valid_actions) == 1 else "DISCRETIONARY"
    )
    feature_selection_mode = None
    if action == "PREFERENCE_ELICITATION":
        feature_selection_mode = (
            "FORCED" if len(valid_feature_ids) == 1 else "DISCRETIONARY"
        )
    guide_order_selection_mode = None
    guide_feature_selection_mode = None
    if action == "GUIDED_REVIEW":
        guide_order_selection_mode = "DISCRETIONARY"
        guide_feature_selection_mode = "DISCRETIONARY"
    selection_mode = (
        "DISCRETIONARY"
        if "DISCRETIONARY" in {
            action_selection_mode,
            feature_selection_mode,
            guide_order_selection_mode,
            guide_feature_selection_mode,
        }
        else "FORCED"
    )
    queue_order_before = _current_queue_order(state)
    next_book_before = queue_order_before[0] if queue_order_before else None
    user_behavior_before = _user_behavior_snapshot(state)
    selection_origin = selection.get("selection_origin")
    if selection_origin is None:
        selection_origin = {
            "ALWAYS_SILENT": "ALWAYS_SILENT",
            "FIXED_PRIORITY_POLICY": "FIXED",
            "UNIFORM_ACTION_POLICY": "UNIFORM",
        }.get(selection.get("policy"), "CUSTOM")
    invalid_selection_fallback = bool(
        selection.get("invalid_selection_fallback", False)
    )
    if action == "STAY_SILENT":
        if selection.get("failure_origin") == "PLANNER":
            silence_kind = "INVALID_PLANNER_FALLBACK"
        elif selection.get("failure_origin") == "GUIDE_SPECIALIST":
            silence_kind = "INVALID_GUIDE_SPECIALIST_FALLBACK"
        else:
            silence_kind = "DELIBERATE_STAY_SILENT"
    else:
        silence_kind = None
    if invalid_selection_fallback:
        _record_evaluation_event(
            state,
            "INVALID_SELECTION",
            {
                "fallback_action": "STAY_SILENT",
                "selection_origin": selection_origin,
                "validation_reason": selection.get("validation_reason"),
                "validation_attempts": selection.get("validation_attempts", []),
            },
        )
    selection_event = _record_evaluation_event(
        state,
        "ADVISOR_ACTION_SELECTED",
        {
            "advisor_context_contract_version": _ADVISOR_CONTEXT_CONTRACT_VERSION,
            "action": action,
            "feature_id": feature_id,
            "guide_order": list(guide_order),
            "guide_feature_ids": dict(guide_feature_ids),
            "selection_origin": selection_origin,
            "parameter_source": parameter_source,
            "queue_order_before": queue_order_before,
            "next_book_before": next_book_before,
            "trigger_type": trigger_type,
            "request_reason": request_reason,
            "advisor_trigger": {
                "trigger_type": trigger_type,
                "request_reason": request_reason,
            },
            "user_behavior_before": user_behavior_before,
            "selector_decision_usage": _selector_decision_usage(selection),
            "valid_actions": list(valid_actions),
            "selection_mode": selection_mode,
            "action_selection_mode": action_selection_mode,
            "feature_selection_mode": feature_selection_mode,
            "guide_order_selection_mode": guide_order_selection_mode,
            "guide_feature_selection_mode": guide_feature_selection_mode,
            "invalid_selection_fallback": invalid_selection_fallback,
            "silence_kind": silence_kind,
            "selector_validation_status": selection.get("validation_status"),
            "selector_validation_reason": selection.get("validation_reason"),
            "selector_attempt_count": selection.get("attempt_count", 0),
            "selector_logical_call_count": selection.get(
                "logical_call_count",
                len(selection.get("validation_attempts", [])),
            ),
            "selector_output_truncated": selection.get(
                "output_truncated",
                False,
            ),
            "selector_truncated_attempt_count": sum(
                bool(attempt.get("truncated"))
                for attempt in selection.get("validation_attempts", [])
            ),
            "selector_validation_attempts": selection.get(
                "validation_attempts",
                [],
            ),
            "selector_selection_origin": selection_origin,
            "planner_plan": planner_plan,
            "planner_proposal": deepcopy(planner_proposal),
            "planner": planner_trace,
            "specialists": specialist_trace,
            "guide_intent_audit": deepcopy(selection.get("guide_intent_audit")),
            "failure_origin": selection.get("failure_origin"),
            "failure_consequence": selection.get("failure_consequence"),
            "final_selection_source": selection.get("final_selection_source"),
            "final_selection": final_selection,
            "policy_decision_context": {
                "trigger_type": trigger_type,
                "request_reason": request_reason,
                "valid_actions": list(valid_actions),
                "advisor_context": policy_arguments["advisor_context"],
            },
            "selection": selection,
        },
    )
    if selection_origin == "FIXED":
        skipped = selection.get("fixed_skipped_unavailable", [])
        if not isinstance(skipped, list) or any(
            not isinstance(item, dict) for item in skipped
        ):
            raise ValueError("Fixed skipped positions must be a list of objects")
        for skipped_position in skipped:
            _record_evaluation_event(
                state,
                "FIXED_SKIPPED_UNAVAILABLE",
                {
                    "selection_event_id": selection_event["event_id"],
                    "cycle_position": skipped_position.get("cycle_position"),
                    "action": skipped_position.get("action"),
                    "feature_id": skipped_position.get("feature_id"),
                    "valid_actions": list(valid_actions),
                },
            )
    action_usage_events = current_llm_usage_events()
    action_usage_start = (
        len(action_usage_events)
        if isinstance(action_usage_events, list)
        else None
    )
    decision_progress = False
    previous_query = state.get("current_query")
    _reconsiderable_shortlist(state, user)
    if trace_fn:
        trace_fn("ADVISOR_POLICY", "ADVISOR", action)

    if action == "PREFERENCE_ELICITATION" and question_fatigue_reached(
        state.get("consecutive_preference_questions", 0),
        state.get("behavior_parameters"),
    ):
        result = impatience_abandonment_decision("USER_QUESTION_FATIGUE")
        _record_evaluation_event(
            state,
            "USER_ABANDONED_BEFORE_ADVISOR_ACTION",
            {
                "selection_event_id": selection_event["event_id"],
                "action": action,
                "feature_id": feature_id,
                "consecutive_preference_questions": state.get(
                    "consecutive_preference_questions", 0
                ),
                "abandonment_reason": result["abandonment_reason"],
            },
        )
        if trace_fn:
            trace_fn("USER", "SESSION", result)
        state["last_selection"] = selection
        state["last_action_result"] = result
        state["status"] = result["terminal_status"]
        state["initiative"] = "NONE"
        state["next_user_action"] = None
        _record_session_end(state)
        return state

    if action == "STAY_SILENT":
        result = {
            "response": "NONE",
            "user_turns": 0,
            "interaction_effort_units": 0,
            "redundant": False,
        }
    elif action == "PREFERENCE_ELICITATION":
        result = run_preference_elicitation(
            user=user,
            feature_id=feature_id,
            print_fn=lambda _: None,
        )
        state["advisor_state"] = None
        if (
            request_reason == "USER_STUCK"
            and any(
                exposure.get("active") and not exposure.get("seen")
                for exposure in state.get("exposures", [])
            )
            and state.get("search_willingness", 0.0) > 0.0
        ):
            state["processing_opportunity_available"] = True
        decision_progress = result["decision_progress"]
    elif action == "GUIDED_REVIEW":
        previous_order = list(queue_order_before)
        comparison_order = (
            None
            if state.get("guided_review_order") is None
            else queue_order_before
        )
        result = run_guided_review(
            books=decision_books,
            user=user,
            exposures=state.get("exposures", []),
            guide_order=guide_order,
            guide_feature_ids=guide_feature_ids,
            previous_order=comparison_order,
            canonical_disclosures=state.setdefault("canonical_disclosures", {}),
        )
        if result["ordered_book_ids"]:
            state["guided_review_order"] = result["ordered_book_ids"]
            history_record = {
                "ordered_book_ids": list(result["ordered_book_ids"]),
                "guide_feature_ids": dict(result["guide_feature_ids"]),
                "previous_ordered_book_ids": previous_order,
                "evidence_version": state.get("evidence_version", 0),
                "application_count": 0,
            }
            state.setdefault("guided_review_history", []).append(history_record)
            created_event = _record_evaluation_event(
                state,
                "GUIDED_REVIEW_ORDER_CREATED",
                {
                    "previous_ordered_book_ids": previous_order,
                    "ordered_book_ids": list(result["ordered_book_ids"]),
                    "guide_feature_ids": dict(result["guide_feature_ids"]),
                    "disclosures": result["disclosures"],
                    "new_canonical_disclosure_book_ids": list(
                        result["new_canonical_disclosure_book_ids"]
                    ),
                    "evidence_version": state.get("evidence_version", 0),
                },
            )
            guide_instance_id = f"GUIDE-{created_event['event_id']}"
            history_record["guide_instance_id"] = guide_instance_id
            history_record["created_event_id"] = created_event["event_id"]
        else:
            # An empty Guide is an executed action, but it orders nothing and
            # mutates nothing: no order is created and the order in force, if
            # any, remains the one PROCESS must follow.
            created_event = _record_evaluation_event(
                state,
                "GUIDED_REVIEW_EMPTY",
                {
                    "order_created": False,
                    "previous_ordered_book_ids": previous_order,
                    "evidence_version": state.get("evidence_version", 0),
                },
            )
            guide_instance_id = f"GUIDE-{created_event['event_id']}"
        created_event["data"]["guide_instance_id"] = guide_instance_id
        result["guide_instance_id"] = guide_instance_id
        decision_progress = result["decision_progress"]
    elif action == "ENDORSE_BOOK":
        result = run_endorse_book(
            books=decision_books,
            book_id=endorse_book_id,
            queue_order=queue_order_before,
            canonical_disclosures=state.setdefault("canonical_disclosures", {}),
        )
        state["guided_review_order"] = list(result["ordered_book_ids"])
    elif action == "QUERY_REFORMULATION":
        result = run_query_reformulation(
            current_query=state.get("base_query", state["current_query"]),
            query_constraints=state["query_constraints"],
            user=user,
            previous_queries=state["query_history"],
            model=advisor_model,
            feature_id=feature_id,
        )
        state["current_query"] = result["query"]
        state["current_query_key"] = result.get("query_key", "Q0")
        state["pending_query_key"] = state["current_query_key"]
        state["query_history"] = result["query_history"]
        result["redundant"] = state["current_query_key"] in (
            state["emitted_query_keys"]
            or state.get("recommender_response_cache", {})
        )
        state["pending_recommender_reuse"] = (
            state["current_query_key"] in state.get("recommender_response_cache", {})
        )
        state["advisor_state"] = None
        decision_progress = bool(result.get("accepted"))
    else:
        raise ValueError(f"Unknown Advisor action: {action}")

    state["last_selection"] = selection
    state["last_action"] = action
    state["last_action_result"] = result
    if action == "PREFERENCE_ELICITATION":
        state["consecutive_preference_questions"] = (
            state.get("consecutive_preference_questions", 0) + 1
        )
    elif action in {"GUIDED_REVIEW", "QUERY_REFORMULATION", "ENDORSE_BOOK"}:
        state["consecutive_preference_questions"] = 0
    state["user_turns"] += result["user_turns"]
    _apply_interaction_effort(
        state,
        result.get("interaction_effort_units", 0),
    )
    state.setdefault("progress", [])
    state.setdefault("unproductive_steps", 0)
    if result["user_turns"] and action in {
        "PREFERENCE_ELICITATION",
    }:
        progress = decision_progress
        state["progress"].append(progress)
        if not progress:
            state["unproductive_steps"] += 1
    if action == "QUERY_REFORMULATION":
        state["initiative"] = "USER_SEND_REFORMULATED_REQUEST"
    elif action == "PREFERENCE_ELICITATION":
        if result.get("preference_was_new", False):
            state["initiative"] = "ADVISOR"
            state["pending_advisor_trigger"] = "PREFERENCE_RESPONSE"
        else:
            state["initiative"] = "USER"
    else:
        state["initiative"] = "USER"
        if request_reason in {"CHOICE_FAILED", "USER_STUCK", "USER_PAUSED"} and any(
            exposure.get("active") and not exposure.get("seen")
            for exposure in state.get("exposures", [])
        ) and state.get("search_willingness", 0.0) > 0.0:
            state["processing_opportunity_available"] = True
            state["processing_resume_pending"] = True
    _apply_unchanged_advisor_turn_consequence(
        state,
        user,
        trigger_type=trigger_type,
        request_reason=request_reason,
        selection_origin=selection_origin,
        fingerprint_before=fingerprint_before_action,
        result=result,
    )
    if action == "PREFERENCE_ELICITATION":
        question = (
            f"About {result['feature_id']}, which do you prefer? "
            + "; ".join(result["available_values"])
            + "."
        )
        _record_visible_message(state, "ADVISOR", "USER", question,
                                "PREFERENCE_ELICITATION_QUESTION", trace_fn)
        _record_visible_message(state, "USER", "ADVISOR", str(result["answer"]),
                                "PREFERENCE_ELICITATION_ANSWER", trace_fn)
        result["response"] = "Preference recorded; current books remain available."
    elif action == "QUERY_REFORMULATION":
        result["response"] = "Reformulated request: " + result["query"]
    if result.get("response") not in (None, "NONE"):
        _record_visible_message(
            state,
            "ADVISOR",
            "USER",
            result["response"],
            f"{action}_RESULT",
            trace_fn,
        )
    guide_disclosures = list(result.get("disclosures", []))
    status_changes = [
        {
            "book_id": disclosure["book_id"],
            "before": disclosure["status_before"],
            "after": disclosure["status_after"],
        }
        for disclosure in guide_disclosures
        if (
            "status_before" in disclosure
            and "status_after" in disclosure
            and disclosure["status_before"] != disclosure["status_after"]
        )
    ]
    queue_order_after = _current_queue_order(state)
    next_book_after = queue_order_after[0] if queue_order_after else None
    guide_first_book_diagnostic = (
        _guide_first_book_diagnostic(
            state,
            user,
            decision_books,
            result,
            queue_order_before,
            queue_order_after,
        )
        if action == "GUIDED_REVIEW"
        else None
    )
    action_usage = _llm_usage_summary(
        action_usage_events[action_usage_start:]
        if action_usage_start is not None
        else []
    )
    selector_usage = _selector_decision_usage(selection)
    _record_evaluation_event(
        state,
        "ADVISOR_ACTION_COMPLETED",
        {
            "selection_event_id": selection_event["event_id"],
            "action": action,
            "feature_id": feature_id,
            "guide_order": list(guide_order),
            "guide_feature_ids": dict(guide_feature_ids),
            "guide_instance_id": result.get("guide_instance_id"),
            "selection_origin": selection_origin,
            "parameter_source": parameter_source,
            "queue_order_before": queue_order_before,
            "queue_order_after": queue_order_after,
            "next_book_before": next_book_before,
            "next_book_after": next_book_after,
            "advisor_trigger": {
                "trigger_type": trigger_type,
                "request_reason": request_reason,
            },
            "user_behavior_before": user_behavior_before,
            "user_behavior_after": _user_behavior_snapshot(state),
            "selector_decision_usage": selector_usage,
            "action_execution_usage": action_usage,
            "decision_usage": _combined_decision_usage(
                selector_usage,
                action_usage,
            ),
            "guide_productivity": {
                name: result[name]
                for name in (
                    "evidence_progress",
                    "queue_progress",
                    "next_book_progress",
                    "status_progress",
                    "first_orientation",
                    "cosmetic",
                    "evidence_redundant",
                    "queue_redundant",
                )
                if name in result
            },
            "guide_first_book_diagnostic": guide_first_book_diagnostic,
            "revealed_book_facts": guide_disclosures,
            "revealed_preference": (
                {
                    "feature_id": result["feature_id"],
                    "value": result["answer"],
                    "new": result["preference_was_new"],
                }
                if action == "PREFERENCE_ELICITATION"
                else None
            ),
            "book_status_changes": status_changes,
            "redundant": bool(result.get("redundant", False)),
            "productive": bool(result.get("productive", decision_progress)),
            "interaction_effort_units": result.get(
                "interaction_effort_units",
                0,
            ),
            "query_outcome": (
                ("REDUNDANT" if result.get("redundant") else "NEW")
                if action == "QUERY_REFORMULATION" else None
            ),
            "result": result,
            "decision_progress": decision_progress,
        },
    )
    if action == "QUERY_REFORMULATION":
        _record_evaluation_event(
            state,
            "QUERY_REFORMULATED",
            {
                "previous_query": previous_query,
                "reformulated_query": state["current_query"],
                "query_history": state["query_history"],
                "redundant": bool(result.get("redundant")),
            },
        )
    if result.get("terminal_status"):
        state["status"] = result["terminal_status"]
        state["initiative"] = "NONE"
        state["next_user_action"] = None
        _record_session_end(state)
    return state


def _initial_session_state(
    user_query,
    query_constraints,
    user,
    behavior_parameters=None,
    query_constraint_evidence=None,
):
    behavior = user_behavior_parameters(behavior_parameters)
    return {
        "status": "RUNNING",
        "initiative": "RECOMMENDERS",
        "current_query": user_query,
        "base_query": user_query,
        "current_query_key": "Q0",
        "emitted_query_keys": [],
        "pending_query_key": None,
        "recommender_response_cache": {},
        "query_history": [user_query],
        "query_constraints": dict(query_constraints),
        "query_constraint_evidence": dict(query_constraint_evidence or {}),
        # Q0 is the original request. Its already explicit preferences are
        # public context that has reached the Recommenders and must not be
        # offered again as a later finite Query parameter.
        "incorporated_query_context": {
            "constraints": dict(query_constraints),
            "revealed_preferences": {
                feature_id: list(values)
                for feature_id, values in user.revealed_preferences.items()
            },
        },
        "books": [],
        "advisor_state": None,
        "exposures": [],
        "item_detail_history": [],
        "item_detail_candidate_book_ids": [],
        "user_action_history": [],
        "evaluation_events": [],
        "recommender_round": 0,
        "current_request_id": None,
        "current_request_query": None,
        "behavior_parameters": behavior,
        # Model 1 private attention ledger.  The quantile and capacity remain
        # in the private snapshot/state and are stripped from Advisor views.
        "attention_budget_quantile": quantile_record(user.attention_budget_quantile),
        "attention_budget": user.attention_budget,
        "cognitive_units": 0,
        "search_willingness": 1.0,
        "evidence_version": 0,
        # Δ(Book): facts canonically disclosed by the Advisor. These are
        # separate from recommender claims and from User-incorporated facts.
        "canonical_disclosures": {},
        "semantic_book_memory": {},
        "next_semantic_book_id": 1,
        "progress": [],
        "unproductive_steps": 0,
        "interaction_effort_units": 0,
        "item_detail_sequence_active": False,
        "item_detail_phase": None,
        "item_detail_specialist_ablation": False,
        "processing_block_active": False,
        "processing_opportunity_available": True,
        "processing_resume_pending": False,
        "process_continuation_history": [],
        # M8 private replay ledger. It never reaches Advisor contexts or HTML.
        "private_random_draw_history": {
            "process_continuation:v1": [],
            "abandonment:v1": [],
        },
        "choice_sequence_active": False,
        "choice_passage_active": False,
        "choice_candidate_book_ids": [],
        "choice_current_book_id": None,
        "choice_failed_pending": False,
        "guided_review_order": None,
        "user_turns": 0,
        "last_selection": None,
        "chosen_book_ids": [],
        "last_action": None,
        "last_action_result": None,
        "last_user_action": None,
        "last_user_action_result": None,
        "next_user_action": None,
        "pending_progress": None,
        "horizon_pending_response": False,
        "horizon_trigger_action": None,
        "horizon_response_completed": None,
        "pending_advisor_trigger": None,
        "advisor_declined_state": None,
        "environment_version": None,
        "canonical_profile_registry": {},
        "constraint_assessment_registry": {},
        "shared_lazy_environment_units": [],
    }


def _run_session_loop(
    state,
    user,
    recommender_models=None,
    advisor_model=None,
    print_fn=print,
    trace_fn=None,
    initial_round_prepared=False,
    advisor_policy=_DEFAULT_ADVISOR_POLICY,
    recommender_response_ledger=None,
    allow_query_reformulation=True,
):
    advisor_enabled = advisor_policy is not None
    prepared_round = initial_round_prepared
    while state["status"] == "RUNNING":
        if prepared_round:
            prepared_round = False
            _record_evaluation_event(
                state,
                "RECOMMENDER_REQUEST_SENT",
                {
                    "query": state["current_request_query"],
                    "prepared": True,
                },
            )
            visible_recommender_ids = _visible_recommender_ids(
                state,
                advisor_enabled,
            )
            _record_recommender_environment(
                state,
                prepared=True,
                user_visible=bool(visible_recommender_ids),
                visible_recommender_ids=visible_recommender_ids,
            )
            state.pop("pending_constraint_filter_notice", None)
            _record_visible_message(
                state,
                "USER",
                "RECOMMENDERS",
                state["current_query"],
                "RECOMMENDATION_REQUEST",
                trace_fn,
            )
            for output in state["recommender_outputs"]:
                if output["recommender_id"] not in visible_recommender_ids:
                    continue
                _record_visible_message(
                    state,
                    output["recommender_id"],
                    "USER",
                    output["response"],
                    "RECOMMENDER_RESPONSE",
                    trace_fn,
                )
        elif state.get("pending_recommender_reuse"):
            state = _reuse_current_recommender_response(
                state,
                trace_fn=trace_fn,
                advisor_enabled=advisor_enabled,
            )
        else:
            state = run_recommender_round(
                state=state,
                user=user,
                recommender_models=recommender_models,
                advisor_model=advisor_model,
                trace_fn=trace_fn,
                advisor_enabled=advisor_enabled,
                recommender_response_ledger=recommender_response_ledger,
            )

        if (
            trace_fn
            and advisor_enabled
            and state["initiative"] == "ADVISOR"
            and not state["item_detail_sequence_active"]
        ):
            trace_fn(
                "RECOMMENDERS",
                "ADVISOR",
                f"{len(state['recommender_outputs'])} responses",
            )

        trigger_type = "RECOMMENDER_RESPONSE"
        request_reason = None
        while state["status"] == "RUNNING":
            if (
                state["initiative"] == "ADVISOR"
                and advisor_enabled
                and not state["item_detail_sequence_active"]
            ):
                if (
                    state["user_turns"]
                    >= state["behavior_parameters"]["episode_horizon_steps"]
                ):
                    return _end_at_horizon(
                        state,
                        trigger_action=state.get("last_action"),
                        response_completed=True,
                    )
                state = run_advisor_decision(
                    state=state,
                    user=user,
                    trigger_type=trigger_type,
                    request_reason=request_reason,
                    print_fn=print_fn,
                    trace_fn=trace_fn,
                    advisor_model=advisor_model,
                    advisor_policy=advisor_policy,
                    allow_query_reformulation=allow_query_reformulation,
                )
                if state["status"] != "RUNNING":
                    _record_session_end(state)
                    return state
                if (
                    state["user_turns"]
                    >= state["behavior_parameters"]["episode_horizon_steps"]
                ):
                    return _end_at_horizon(
                        state,
                        trigger_action=state.get("last_action"),
                        response_completed=True,
                    )
                if state["initiative"] == "USER_SEND_REFORMULATED_REQUEST":
                    state = _send_reformulated_request(state, trace_fn=trace_fn)
                    if state["status"] != "RUNNING":
                        _record_session_end(state)
                        return state
                    break
                if state["initiative"] == "ADVISOR":
                    trigger_type = state.get("pending_advisor_trigger")
                    if trigger_type != "PREFERENCE_RESPONSE":
                        raise ValueError(
                            "Advisor may not auto-chain a visible action"
                        )
                    request_reason = None
                    continue
            elif state["initiative"] == "ADVISOR":
                state["initiative"] = "USER"

            if state["initiative"] != "USER":
                raise ValueError(
                    f"Unexpected initiative: {state['initiative']}"
                )

            state = run_user_decisions(
                state,
                user,
                trace_fn=trace_fn,
                advisor_enabled=advisor_enabled,
                advisor_policy=advisor_policy,
                advisor_model=advisor_model,
            )
            if state["initiative"] == "ITEM_DETAIL":
                if state["last_user_action"] == "ITEM_DETAIL_REQUEST":
                    state = run_advisor_after_item_detail(
                        state,
                        user=user,
                        trace_fn=trace_fn,
                        advisor_policy=advisor_policy,
                        advisor_model=advisor_model,
                    )
                else:
                    raise ValueError("ITEM_DETAIL initiative requires its request")
                if state["status"] != "RUNNING":
                    _record_session_end(state)
                    return state
                if trace_fn:
                    trace_fn(
                        "ADVISOR",
                        state["initiative"],
                        "1 response",
                    )
                if state["initiative"] == "ADVISOR":
                    trigger_type = "RECOMMENDER_RESPONSE"
                    request_reason = None
                continue
            if state["initiative"] != "ADVISOR":
                _record_session_end(state)
                return state
            trigger_type = "USER_REQUEST"
            request_reason = state.pop(
                "pending_user_request_reason",
                "USER_STUCK",
            )

    _record_session_end(state)
    return state


def _prepared_environment(environment):
    books = deepcopy(environment["books"])
    exposures = deepcopy(environment["exposures"])
    books_by_id = {}
    for book in books:
        book_id = book.get("book_id")
        if not isinstance(book_id, str) or not book_id:
            raise ValueError("Every prepared Book must have a book_id")
        if book_id in books_by_id:
            raise ValueError(f"Duplicate prepared book_id: {book_id}")
        book["exposures"] = []
        books_by_id[book_id] = book

    exposures_by_id = {}
    for exposure in exposures:
        exposure_id = exposure.get("exposure_id")
        if not isinstance(exposure_id, str) or not exposure_id:
            raise ValueError("Every prepared Exposure must have an exposure_id")
        if exposure_id in exposures_by_id:
            raise ValueError(f"Duplicate prepared exposure_id: {exposure_id}")
        exposures_by_id[exposure_id] = exposure
        book_id = exposure.get("book_id")
        if book_id not in books_by_id:
            raise ValueError(
                f"Prepared Exposure references missing Book: {book_id}"
            )
        books_by_id[book_id]["exposures"].append(exposure)

    recommender_outputs, unavailable_recommender_outputs = (
        partition_recommender_outputs(environment["recommender_outputs"])
    )
    return {
        "recommender_outputs": recommender_outputs,
        "books": books,
        "exposures": exposures,
        "unresolved_books": deepcopy(environment.get("unresolved_books", [])),
        "unavailable_recommender_outputs": (
            deepcopy(environment.get("unavailable_recommender_outputs", []))
            + unavailable_recommender_outputs
        ),
        "environment_content_failure": deepcopy(
            environment.get("environment_content_failure")
        ),
    }


def run_prepared_episode(
    episode,
    recommender_models=None,
    advisor_model=None,
    print_fn=print,
    trace_fn=None,
    advisor_policy=_DEFAULT_ADVISOR_POLICY,
    recommender_response_ledger=None,
    item_detail_specialist_ablation=False,
    allow_query_reformulation=True,
):
    if not isinstance(episode, dict):
        raise ValueError("episode must be an object")
    if not isinstance(item_detail_specialist_ablation, bool):
        raise ValueError("item_detail_specialist_ablation must be a boolean")
    if not isinstance(allow_query_reformulation, bool):
        raise ValueError("allow_query_reformulation must be a boolean")
    episode = create_episode(
        episode_id=episode.get("episode_id"),
        source=episode.get("source"),
        request=episode.get("request"),
        replication=episode.get("replication"),
        user=episode.get("user"),
        initial_environment=episode.get("initial_environment"),
        configuration=episode.get("configuration"),
    )
    request = episode["request"]
    user_snapshot = episode["user"]
    replication = episode["replication"]
    user_model = episode["configuration"]["models"].get("USER")
    user = User(
        latent_preferences=user_snapshot["latent_preferences"],
        historical_books=user_snapshot["eligible_prior_history"],
        user_id=user_snapshot["profile_id"],
        model=user_model,
        seed=replication["seed"],
        choice_acceptance_k=user_snapshot["choice_acceptance_k"],
        user_realization_key=user_snapshot["user_realization_key"],
        attention_stratum=user_snapshot["attention_stratum"],
        attention_budget=user_snapshot["attention_budget"],
        attention_budget_quantile_record=user_snapshot[
            "attention_budget_quantile"
        ],
    )
    user.start_session(request["initially_revealed_preferences"])
    if user.latent_preferences != user_snapshot["latent_preferences"]:
        raise ValueError("Prepared latent preferences could not be restored")
    user.preference_initialization = deepcopy(
        user_snapshot["preference_initialization"]
    )
    user.preference_beliefs = {
        feature: dict(record["probabilities"])
        for feature, record in user.preference_initialization.items()
    }
    user.initial_latent_preferences = dict(user.latent_preferences)
    user.initial_revealed_preferences = dict(user.revealed_preferences)
    user.initial_preference_beliefs = deepcopy(user.preference_beliefs)
    user.print_debug_state()

    environment = _prepared_environment(episode["initial_environment"])
    state = _initial_session_state(
        request["query"],
        request["constraints"],
        user,
        episode["configuration"]["parameters"]["user_behavior"],
        request["constraint_evidence"],
    )
    state.update(environment)
    state["item_detail_specialist_ablation"] = item_detail_specialist_ablation
    state["episode_id"] = episode["episode_id"]
    state["recommender_response_cache"] = {
        "Q0": {
            "recommender_outputs": deepcopy(state["recommender_outputs"]),
            "unavailable_recommender_outputs": deepcopy(
                state.get("unavailable_recommender_outputs", [])
            ),
        }
    }
    state["emitted_query_keys"] = ["Q0"]
    state["environment_version"] = episode["configuration"]["environment_version"][
        "sha256"
    ]
    (
        state["canonical_profile_registry"],
        state["constraint_assessment_registry"],
    ) = seed_canonical_registries(
        state["books"],
        request["constraints"],
        state["environment_version"],
    )
    _store_canonical_registries_in_ledger(state, recommender_response_ledger)
    state["recommender_round"] = 1
    state["current_request_id"] = "Q01"
    state["current_request_query"] = request["query"]
    (
        state["books"],
        state["exposures"],
        catalog_changed,
        _,
    ) = _merge_round_books(state, user, state["books"])
    state["pending_constraint_filter_notice"] = _apply_constraint_filter(state)
    state["initiative"] = (
        "USER"
        if not _active_books(state)
        else "ADVISOR"
    )
    _record_evaluation_event(
        state,
        "SESSION_STARTED",
        {
            "query": request["query"],
            "query_constraints": request["constraints"],
            "latent_preferences": user.initial_latent_preferences,
            "revealed_preferences": user.initial_revealed_preferences,
            "incorporated_preferences": request.get(
                "initially_incorporated_preferences",
                user.initial_revealed_preferences,
            ),
            "preference_beliefs": user.initial_preference_beliefs,
            "preference_uncertainty_by_feature": (
                user.preference_uncertainties()
            ),
            "preference_uncertainty": user.preference_uncertainty(),
            "behavior_parameters": deepcopy(state["behavior_parameters"]),
            "advisor_enabled": advisor_policy is not None,
            "prepared_episode_id": episode["episode_id"],
        },
    )
    state = _run_session_loop(
        state,
        user,
        recommender_models=recommender_models,
        advisor_model=advisor_model,
        print_fn=print_fn,
        trace_fn=trace_fn,
        initial_round_prepared=True,
        advisor_policy=advisor_policy,
        recommender_response_ledger=recommender_response_ledger,
        allow_query_reformulation=allow_query_reformulation,
    )
    return _attach_final_user_state(state, user)
