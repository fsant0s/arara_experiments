"""Build the single context supplied to an Advisor policy."""

from copy import deepcopy
import json

from config import user_behavior_parameters
from feature_space import FEATURE_DOMAINS
from recommender_identity import recommender_sort_key
from advisor.canonical_evidence import undisclosed_feature_ids
from .actions.endorse_book import endorse_book_domain, grounding_feature_ids

from .actions.query_reformulation import (
    unincorporated_query_context,
)
from .selector_contract import (
    GUIDE_INTENT_OBJECTIVES,
    SELECTOR_ACTIONS,
    assert_advisor_context,
)


def _session_feedback(state):
    feedback = {
        "choice_attempt_count": 0,
        "rejected_choice_attempt_count": 0,
        "rejected_book_ids": [],
        "guided_review_order_application_count": 0,
        "last_guided_review_order_application": None,
    }
    for event in state.get("evaluation_events", []):
        data = event.get("data")
        if (
            event.get("type") == "GUIDED_REVIEW_ORDER_APPLIED"
            and isinstance(data, dict)
            and isinstance(data.get("ordered_book_ids"), list)
        ):
            feedback["guided_review_order_application_count"] += 1
            feedback["last_guided_review_order_application"] = {
                "guide_instance_id": data.get("guide_instance_id"),
                "guide_created_event_id": data.get(
                    "guide_created_event_id"
                ),
                "applied_after_advisor_action": data.get(
                    "applied_after_advisor_action"
                ),
                "ordered_book_ids": data["ordered_book_ids"],
                "first_processed_book_id": data["first_processed_book_id"],
                "processed_exposure_count": len(
                    data.get("processed_exposure_ids", [])
                ),
                "new_evidence_feature_count": sum(
                    len(evidence)
                    for evidence in data.get("new_evidence", {}).values()
                ),
                "revealed_preference_features": sorted(
                    data.get("newly_revealed_preferences", {})
                ),
            }
    for event in state.get("evaluation_events", []):
        data = event["data"]
        if event["type"] == "CHOICE_ATTEMPTED":
            for attempt in data.get("attempts", []):
                feedback["choice_attempt_count"] += 1
                if attempt.get("response") == "NO":
                    feedback["rejected_choice_attempt_count"] += 1
                    feedback["rejected_book_ids"].append(attempt["book_id"])
    feedback["rejected_book_ids"] = sorted(set(feedback["rejected_book_ids"]))
    return feedback


def _selection_event_for_completion(events, completion_index):
    """Return the selection event explicitly linked to one completion."""
    completed = events[completion_index].get("data") or {}
    selection_event_id = completed.get("selection_event_id")
    if selection_event_id is not None:
        return next(
            (
                event for event in events[:completion_index]
                if event.get("event_id") == selection_event_id
                and event.get("type") == "ADVISOR_ACTION_SELECTED"
            ),
            None,
        )

    return None


def _projection_for_selection(selection_event, action):
    context = (
        (selection_event or {}).get("data", {})
        .get("policy_decision_context", {})
        .get("advisor_context", {})
    )
    return next(
        (
            deepcopy(card.get("consequence_projection", {}))
            for card in context.get("action_cards", [])
            if card.get("action") == action
        ),
        {}
    )


def _intended_effect(action, parameters, projection):
    """Describe the selected action's public prediction, never its outcome."""
    result = {
        "is_prediction": True,
        "source": (
            "ACTION_CARD_CONSEQUENCE_PROJECTION"
            if projection else "ACTION_CONTRACT"
        ),
    }
    if action == "GUIDED_REVIEW":
        order = list(parameters["guide_order"])
        result.update({
            "kind": "QUEUE_ORDER",
            "queue_after": order,
            "next_book_after": order[0] if order else None,
            "guide_feature_ids": deepcopy(
                parameters.get("guide_feature_ids", {})
            ),
            "feature_domains_by_book": deepcopy(
                projection.get("feature_domains_by_book", {})
            ),
        })
    elif action == "PREFERENCE_ELICITATION":
        result.update({
            "kind": "PREFERENCE_RESPONSE",
            "feature_id": parameters["feature_id"],
            "queue_preserved": True,
            "book_facts_revealed": False,
            "response_value": "unknown_until_user_response",
        })
    elif action == "QUERY_REFORMULATION":
        result.update({
            "kind": "QUERY_REFORMULATION",
            "existing_queue_preserved": (
                projection.get("existing_queue_after") == "preserved"
            ),
            "candidate_arrival": "conditional",
            "processing_if_candidate_arrives": deepcopy(
                projection.get("processing_if_candidate_arrives", {})
            ),
        })
    else:
        result.update({
            "kind": "RETURN_INITIATIVE",
            "immediate_transition": deepcopy(
                projection.get("immediate_transition", {})
            ),
        })
    return result


def _new_book_facts(disclosures):
    return [
        {
            "book_id": disclosure.get("book_id"),
            "feature_ids": sorted(
                (disclosure.get("new_visible_evidence") or {}).keys()
            ),
        }
        for disclosure in disclosures
        if disclosure.get("new_visible_evidence")
    ]


def _canonical_recommender_feature_claims(claims):
    """Copy public claim maps in one stable feature order."""
    if not isinstance(claims, dict):
        return deepcopy(claims)
    ordered_feature_ids = [
        feature_id for feature_id in FEATURE_DOMAINS if feature_id in claims
    ]
    residual_keys = sorted(
        key for key in claims if key not in FEATURE_DOMAINS
    )
    return {
        feature_id: deepcopy(claims[feature_id])
        for feature_id in [*ordered_feature_ids, *residual_keys]
    }


def _intervention_window(events, completion_index):
    following = []
    for event in events[completion_index + 1:]:
        if event.get("type") == "ADVISOR_ACTION_SELECTED":
            return following, "NEXT_ADVISOR_DECISION"
        following.append(event)
    if any(event.get("type") == "SESSION_ENDED" for event in following):
        return following, "EPISODE_ENDED"
    return following, "CURRENT_EPISODE_STATE"


def factual_intervention_records(events):
    """Reconstruct public intervention records from one episode's events."""
    records = []
    for completion_index, event in enumerate(events):
        if event.get("type") != "ADVISOR_ACTION_COMPLETED":
            continue
        completed = event.get("data") or {}
        action = completed.get("action")
        parameters = {
            "feature_id": completed.get("feature_id", ""),
            "guide_order": list(completed.get("guide_order", [])),
        }
        selection_event = _selection_event_for_completion(
            events,
            completion_index,
        )
        projection = _projection_for_selection(selection_event, action)
        following, window_end = _intervention_window(events, completion_index)

        processed_book_ids = []
        choice_attempts = []
        guide_application = None
        revealed_preferences = {}
        book_facts_since = []
        recommender_rounds_received = 0
        for following_event in following:
            event_type = following_event.get("type")
            data = following_event.get("data") or {}
            if event_type == "EXPOSURE_PROCESSED":
                book_id = data.get("book_id")
                if isinstance(book_id, str) and book_id not in processed_book_ids:
                    processed_book_ids.append(book_id)
                evidence = data.get("new_visible_evidence") or {}
                if evidence and isinstance(book_id, str):
                    book_facts_since.append({
                        "book_id": book_id,
                        "feature_ids": sorted(evidence),
                        "source": "PROCESS",
                    })
            elif event_type == "CHOICE_ATTEMPTED":
                choice_attempts.extend({
                    "book_id": attempt.get("book_id"),
                    "response": attempt.get("response"),
                } for attempt in data.get("attempts", []))
            elif event_type == "USER_PREFERENCES_REVEALED":
                revealed_preferences.update(data.get("preferences") or {})
            elif event_type == "ITEM_DETAIL_RESPONSE_INTEGRATED":
                evidence = data.get("new_visible_evidence") or {}
                if evidence and isinstance(data.get("book_id"), str):
                    book_facts_since.append({
                        "book_id": data["book_id"],
                        "feature_ids": sorted(evidence),
                        "source": "ITEM_DETAIL",
                    })
            elif event_type == "RECOMMENDER_ROUND_INTEGRATED":
                recommender_rounds_received += 1
            elif (
                event_type == "GUIDED_REVIEW_ORDER_APPLIED"
                and action == "GUIDED_REVIEW"
                and (
                    completed.get("guide_instance_id") is None
                    or data.get("guide_instance_id")
                    == completed.get("guide_instance_id")
                )
            ):
                guide_application = {
                    "first_processed_book_id": data.get(
                        "first_processed_book_id"
                    ),
                    "processed_exposure_count": len(
                        data.get("processed_exposure_ids", [])
                    ),
                }

        productivity = completed.get("guide_productivity") or {}
        chosen_book_ids = [
            attempt["book_id"]
            for attempt in choice_attempts
            if attempt.get("response") == "YES"
            and isinstance(attempt.get("book_id"), str)
        ]
        records.append({
            "selection_event_id": (
                selection_event.get("event_id") if selection_event else None
            ),
            "completion_event_id": event.get("event_id"),
            "action": action,
            "parameters": parameters,
            "intended_effect": _intended_effect(
                action,
                parameters,
                projection,
            ),
            "observed_effect": {
                "queue_before": list(
                    completed.get("queue_order_before", [])
                ),
                "queue_after": list(
                    completed.get("queue_order_after", [])
                ),
                "next_book_before": completed.get("next_book_before"),
                "next_book_after": completed.get("next_book_after"),
                "new_book_facts": _new_book_facts(
                    completed.get("revealed_book_facts", [])
                ),
                "revealed_preference": deepcopy(
                    completed.get("revealed_preference")
                ),
                "query_outcome": completed.get("query_outcome"),
                "productive_dimensions": {
                    name: bool(productivity.get(name, False))
                    for name in (
                        "evidence_progress",
                        "queue_progress",
                        "next_book_progress",
                        "status_progress",
                        "cosmetic",
                    )
                },
            },
            "information_new_since": {
                "revealed_preferences": revealed_preferences,
                "book_facts": book_facts_since,
                "recommender_rounds_received": recommender_rounds_received,
            },
            "outcome_since_intervention": {
                "window_end": window_end,
                "processed_book_ids": processed_book_ids,
                "choice_attempts": choice_attempts,
                "chosen_book_ids": chosen_book_ids,
                "guide_order_application": guide_application,
                "choice_outcome": (
                    "CHOSEN" if chosen_book_ids else
                    "NO_CHOICE_AFTER_ATTEMPT" if choice_attempts else
                    "NOT_OBSERVED"
                ),
            },
            # Kept as the compact observation consumed by the current
            # selector. It is a subset of the factual outcome above, not an
            # independently inferred summary.
            "observed_after_action": {
                "processed_book_ids": processed_book_ids,
                "choice_attempts": choice_attempts,
                "guide_order_application": guide_application,
            },
            "causal_claim": False,
        })
    return records


def _last_intervention_outcome(state):
    """Return the latest factual intervention record for the Advisor."""
    records = factual_intervention_records(
        state.get("evaluation_events", [])
    )
    return records[-1] if records else None


def _action_outcomes(state):
    """Summarize completed public Advisor actions without judging their value."""
    outcomes = {
        "STAY_SILENT": {
            "times_selected": 0,
            "consecutive_no_progress": 0,
            "last_parameters": {},
        },
        "PREFERENCE_ELICITATION": {
            "times_selected": 0,
            "asked_features": [],
            "repeated_question_count": 0,
            "consecutive_no_progress": 0,
            "last_parameters": {},
        },
        "GUIDED_REVIEW": {
            "times_selected": 0,
            "times_with_new_canonical_disclosures": 0,
            "times_queue_changed": 0,
            "times_next_book_changed": 0,
            "times_status_changed": 0,
            "times_first_orientation": 0,
            "times_queue_applied": 0,
            "consecutive_no_progress": 0,
            "last_parameters": {},
        },
        "QUERY_REFORMULATION": {
            "times_selected": 0,
            "new_count": 0,
            "redundant_count": 0,
            "consecutive_no_progress": 0,
            "last_parameters": {},
        },
    }

    for event in state.get("evaluation_events", []):
        if event.get("type") != "ADVISOR_ACTION_COMPLETED":
            continue
        data = event.get("data") or {}
        action = data.get("action")
        if action not in outcomes:
            continue

        outcome = outcomes[action]
        result = data.get("result") or {}
        outcome["times_selected"] += 1
        if action == "PREFERENCE_ELICITATION":
            feature_id = data.get("feature_id", "")
            outcome["last_parameters"] = {"feature_id": feature_id}
            if feature_id and feature_id not in outcome["asked_features"]:
                outcome["asked_features"].append(feature_id)
            if not result.get("preference_was_new", False):
                outcome["repeated_question_count"] += 1
        elif action == "GUIDED_REVIEW":
            outcome["last_parameters"] = {
                "guide_order": list(data.get("guide_order", [])),
                "guide_feature_ids": dict(
                    data.get("guide_feature_ids", {})
                ),
            }
            productivity = data.get("guide_productivity") or {}
            outcome["times_with_new_canonical_disclosures"] += bool(
                productivity.get(
                    "disclosure_progress",
                    bool(result.get("new_canonical_disclosure_book_ids")),
                )
            )
            outcome["times_next_book_changed"] += bool(
                productivity.get("next_book_progress", False)
            )
            outcome["times_queue_changed"] += bool(
                productivity.get("queue_progress", False)
            )
            outcome["times_status_changed"] += bool(
                productivity.get("status_progress", False)
            )
            outcome["times_first_orientation"] += bool(
                productivity.get("first_orientation", False)
            )
        elif action == "QUERY_REFORMULATION":
            outcome["last_parameters"] = {}
            if data.get("query_outcome") == "NEW":
                outcome["new_count"] += 1
            else:
                outcome["redundant_count"] += 1

        if action == "GUIDED_REVIEW":
            productivity = data.get("guide_productivity") or {}
            made_public_progress = bool(
                productivity.get("evidence_progress")
                or productivity.get("next_book_progress")
                or productivity.get("status_progress")
                or productivity.get("first_orientation")
            )
        else:
            made_public_progress = bool(
                data.get("productive", data.get("decision_progress", False))
            )
        if made_public_progress:
            outcome["consecutive_no_progress"] = 0
        else:
            outcome["consecutive_no_progress"] += 1

    outcomes["GUIDED_REVIEW"]["times_queue_applied"] = sum(
        event.get("type") == "GUIDED_REVIEW_ORDER_APPLIED"
        for event in state.get("evaluation_events", [])
    )
    return outcomes


def _last_completed_user_action(state):
    for event in reversed(state.get("evaluation_events", [])):
        if event.get("type") != "USER_ACTION_COMPLETED":
            continue
        action = (event.get("data") or {}).get("action")
        if isinstance(action, str):
            return action
    return None


def _advisor_actions_since_last_processed_book(state):
    events = state.get("evaluation_events", [])
    last_processed_index = max(
        (
            index
            for index, event in enumerate(events)
            if event.get("type") == "EXPOSURE_PROCESSED"
        ),
        default=-1,
    )
    return sum(
        event.get("type") == "ADVISOR_ACTION_COMPLETED"
        for event in events[last_processed_index + 1:]
    )


def _planning_facts(state, user, feedback):
    """Return compact public facts needed to avoid repeated interventions."""
    last_guide = feedback["last_guided_review_order_application"]
    return {
        "unincorporated_public_context": unincorporated_query_context(
            user,
            state.get("query_constraints", {}),
            state.get("emitted_query_keys", []),
            state.get("incorporated_query_context", {}),
        ),
        "last_user_action": _last_completed_user_action(state),
        "advisor_actions_since_last_processed_book": (
            _advisor_actions_since_last_processed_book(state)
        ),
        "last_guided_review_application": (
            None if last_guide is None else {
                "first_processed_book_id": last_guide[
                    "first_processed_book_id"
                ],
                "processed_exposure_count": last_guide[
                    "processed_exposure_count"
                ],
            }
        ),
        "last_intervention": _last_intervention_outcome(state),
    }


def _processing_feasibility(state):
    """Expose behavioral feasibility without exposing private fatigue values."""
    behavior = user_behavior_parameters(state.get("behavior_parameters"))
    has_unseen = any(
        exposure.get("active") and not exposure.get("seen")
        for exposure in state.get("exposures", [])
    )
    remaining_user_steps = max(
        behavior["episode_horizon_steps"] - state.get("user_turns", 0),
        0,
    )
    query_action_effort_units = 1
    query_send_effort_units = 1
    query_total_effort_units = (
        query_action_effort_units + query_send_effort_units
    )
    query_and_process_user_steps = 2
    return {
        "has_unseen_books": has_unseen,
        "query_capacity": {
            "action_effort_units": query_action_effort_units,
            "request_send_effort_units": query_send_effort_units,
            "total_effort_units": query_total_effort_units,
            "user_steps_through_first_processing": (
                query_and_process_user_steps
            ),
            "candidate_arrival": "UNKNOWN",
        },
        "horizon_allows_query_then_processing": (
            remaining_user_steps >= query_and_process_user_steps
        ),
    }


def _advisor_catalog(state, user):
    canonical_disclosures = state.get("canonical_disclosures", {})
    exposures_by_book = {}
    for exposure in state.get("exposures", []):
        exposures_by_book.setdefault(exposure["book_id"], []).append(exposure)

    catalog = []
    for book in sorted(state.get("books", []), key=lambda item: item["book_id"]):
        exposures = sorted(
            exposures_by_book.get(book["book_id"], []),
            key=lambda item: (
                item.get("rank", 0),
                recommender_sort_key(item.get("recommender_id")),
                item.get("request_id", ""),
                item.get("exposure_id", ""),
            ),
        )
        if not any(exposure.get("active", False) for exposure in exposures):
            continue
        canonical_features = deepcopy(book.get("features", {}))
        if set(canonical_features) != set(FEATURE_DOMAINS):
            raise ValueError(
                "Advisor catalog Book must contain every canonical feature"
            )
        book_state = user.book_states.get(book["book_id"], {})
        advisor_reference_corrections = {
            feature: record["reference_value"]
            for feature, record in book_state.get(
                "feature_evidence", {}
            ).items()
            if record.get("reference_value") is not None
        }
        catalog.append({
            "book_id": book["book_id"],
            "title": book["title"],
            "author": book.get("author"),
            "canonical_features": canonical_features,
            "hard_constraint_violations": list(
                book.get("advisor_constraint_violations", [])
            ),
            "exposures": [{
                "exposure_id": exposure.get("exposure_id"),
                "recommender_id": exposure.get("recommender_id"),
                "rank": exposure.get("rank"),
                "request_id": exposure.get("request_id"),
                "active": exposure.get("active", False),
                "processed": exposure.get("seen", False),
                "recommender_feature_claims": deepcopy(
                    exposure.get("visible_features", {})
                ),
            } for exposure in exposures],
            "canonical_disclosed_features": deepcopy(
                canonical_disclosures.get(book["book_id"], {})
            ),
            "undisclosed_canonical_feature_ids": undisclosed_feature_ids(
                canonical_disclosures,
                book["book_id"],
            ),
            "user_incorporated_evidence": deepcopy(
                book_state.get("visible_features", {})
            ),
            "advisor_reference_corrections": advisor_reference_corrections,
            "user_feedback": book_state.get("status", "UNPROCESSED"),
        })
    return catalog


def _preference_response_projection(queue_book_ids, catalog, revealed):
    books_by_id = {
        book["book_id"]: book
        for book in catalog
    }
    projections = {}
    for feature, domain in FEATURE_DOMAINS.items():
        possible_answers = (
            list(revealed[feature])
            if feature in revealed
            else list(domain)
        )
        matching_book_ids_by_answer = {}
        unresolved_book_ids = []
        for book_id in queue_book_ids:
            value = books_by_id[book_id]["canonical_features"].get(feature)
            if value not in domain:
                unresolved_book_ids.append(book_id)
            elif value in possible_answers:
                matching_book_ids_by_answer.setdefault(value, []).append(
                    book_id
                )
        projections[feature] = {
            "matching_book_ids_by_answer": matching_book_ids_by_answer,
            "unresolved_book_ids": unresolved_book_ids,
        }
    return projections


def _guide_consequence_projection(queue_book_ids, catalog, user):
    books_by_id = {
        book["book_id"]: book
        for book in catalog
    }
    newly_disclosed_facts = {}
    for book_id in queue_book_ids:
        book = books_by_id[book_id]
        newly_disclosed_facts[book_id] = list(
            book.get("undisclosed_canonical_feature_ids", [])
        )
    return {
        "queue_ref": "session.current_process_queue",
        "order_after_parameter": "guide_order",
        "next_book_before_ref": "session.current_process_queue[0]",
        "next_book_after_parameter_index": 0,
        "feature_domains_by_book": newly_disclosed_facts,
        "incorporation": "only_when_book_is_processed",
    }


def _silence_transition_projection(
    trigger_type,
    request_reason,
    queue_book_ids,
):
    has_unseen_books = bool(queue_book_ids)
    result = {
        "immediate_transition": {
            "initiative": "USER",
            "status": "RUNNING",
            "advisor_declined_state_recorded": False,
            "abandonment_reason": None,
        },
    }
    immediate = result["immediate_transition"]
    if trigger_type == "USER_REQUEST" and request_reason == "USER_PAUSED":
        immediate["processing_resume_source"] = (
            "conditional_on_user_state" if has_unseen_books else None
        )
    elif trigger_type == "USER_REQUEST" and request_reason == "USER_STUCK":
        immediate["advisor_declined_state_recorded"] = True
        immediate["processing_resume_source"] = (
            "conditional_on_user_state" if has_unseen_books else None
        )
        result["same_state_reask"] = {
            "allowed": False,
            "result_if_attempted": "ABANDONED",
            "abandonment_reason": "ADVISOR_DECLINED_WHILE_USER_STUCK",
        }
    elif trigger_type == "USER_REQUEST" and request_reason == "CHOICE_FAILED":
        if has_unseen_books:
            immediate.update({
                "status": "CONDITIONAL",
                "abandonment_reason": "conditional_on_private_attention",
            })
        else:
            immediate.update({
                "status": "ABANDONED",
                "abandonment_reason": "ADVISOR_DECLINED_AFTER_CHOICE_FAILED_NO_UNSEEN",
            })
    return result


def _query_consequence_projection(
    current_process_queue,
    processing_feasibility,
    unincorporated_public_context,
    guide_order_has_remaining_books,
):
    """Describe Query's known transition without predicting recommender output."""
    query_capacity = processing_feasibility["query_capacity"]
    if guide_order_has_remaining_books:
        queue_after = {
            "existing_queue": "preserved",
            "new_candidates": "appended_after_active_guide_order_if_returned",
            "reexposed_books": "may_reenter_active_guide_order",
            "next_book_after_query": (
                "may_change_if_reexposures_or_candidates_return"
            ),
        }
    else:
        queue_after = {
            "existing_queue": "preserved",
            "new_candidates": "merged_by_ranking_if_returned",
            "next_book_after_query": "may_change_if_candidates_return",
        }
    return {
        "unincorporated_context_ref": (
            "session.planning_facts.unincorporated_public_context"
        ),
        "public_context_available": bool(
            unincorporated_public_context["constraints"]
            or unincorporated_public_context["revealed_preferences"]
        ),
        "queue_ref": "session.current_process_queue",
        "queue_before": list(current_process_queue),
        "queue_after": queue_after,
        "existing_queue_after": "preserved",
        "costs": {
            "advisor_action_effort_units": query_capacity[
                "action_effort_units"
            ],
            "request_send_effort_units": query_capacity[
                "request_send_effort_units"
            ],
            "total_effort_units": query_capacity["total_effort_units"],
        },
        "candidate_addition": {
            "status": "conditional",
            "details": "response details unknown",
        },
        "processing_if_candidate_arrives": {
            "possible": "conditional",
            "requires_candidate_arrival": True,
            "horizon_allows_query_then_processing": processing_feasibility[
                "horizon_allows_query_then_processing"
            ],
        },
        "new_candidates": {
            "status": "unknown",
            "identities": "unknown",
            "count": "unknown",
            "content": "unknown",
        },
    }


def _action_cards(
    user,
    guide_order_domain,
    current_process_queue,
    catalog,
    processing_feasibility,
    trigger_type,
    request_reason,
    unincorporated_public_context,
    guide_order_has_remaining_books,
):
    revealed = user.revealed_preferences
    cards = [
        {
            "action": "STAY_SILENT",
            "parameters": {},
            "consequence_projection": _silence_transition_projection(
                trigger_type,
                request_reason,
                current_process_queue,
            ),
            "prediction_boundary": {
                "certain_effects": [
                    "Costs 0 interaction effort units.",
                    "Preserves the current processing queue.",
                ],
                "conditional_effects": [
                    "The User may process the queue if the current session state permits it.",
                    "Returns initiative to the User if the episode stays active; after CHOICE_FAILED with no unseen Books, the episode ends.",
                ],
                "unknown_results": [
                    "The User's next action and the episode outcome.",
                ],
            },
        },
        {
            "action": "PREFERENCE_ELICITATION",
            "parameters": {
                "feature_id": {
                    "allowed_values": list(FEATURE_DOMAINS),
                    "domains": {
                        feature: list(values)
                        for feature, values in FEATURE_DOMAINS.items()
                    },
                    "already_revealed": {
                        feature: feature in revealed
                        for feature in FEATURE_DOMAINS
                    },
                    "previous_answers": {
                        feature: value
                        for feature, value in sorted(revealed.items())
                    },
                },
            },
            "consequence_projection": {
                "queue_ref": "session.current_process_queue",
                "user_turns": 1,
                "response_groups_by_feature": _preference_response_projection(
                    current_process_queue,
                    catalog,
                    revealed,
                ),
            },
            "prediction_boundary": {
                "certain_effects": [
                    "The User answers the selected preference question.",
                    "Records the answer as a revealed preference without revealing a Book fact.",
                    "Preserves the current processing queue.",
                    "Consumes 1 User turn and costs 1 interaction effort unit.",
                ],
                "conditional_effects": [
                    "If the episode remains within its horizon, the answer returns one Advisor decision.",
                    "The answer can affect later Books only through a subsequent action and visible evidence.",
                ],
                "unknown_results": [
                    "The answer value before the User responds and its eventual effect on a choice.",
                ],
            },
        },
        {
            "action": "GUIDED_REVIEW",
            "parameters": {
                "guide_order": {
                    "must_be_permutation_of_active_book_ids": True,
                    "domain_reference": "session.guide_order_domain",
                },
                "guide_feature_ids": {
                    "must_select_one_undisclosed_feature_per_book": True,
                    "domains_by_book": {
                        book_id: list(book.get(
                            "undisclosed_canonical_feature_ids", []
                        ))
                        for book_id, book in {
                            item["book_id"]: item for item in catalog
                        }.items()
                        if book_id in guide_order_domain
                    },
                },
            },
            "consequence_projection": _guide_consequence_projection(
                current_process_queue,
                catalog,
                user,
            ),
            "prediction_boundary": {
                "certain_effects": [
                    "Applies the selected valid order to the remaining active queue.",
                    "Discloses one policy-selected, previously undisclosed canonical fact for each eligible Book whose disclosure domain is non-empty.",
                    "Costs 1 interaction effort unit and does not itself grant processing permission.",
                ],
                "conditional_effects": [
                    "The User may process the first eligible Book if a processing opportunity is available and selected.",
                    "A disclosed fact affects User evidence only if its Book is later processed.",
                ],
                "unknown_results": [
                    "Whether the User processes the queue or any Book is chosen.",
                ],
            },
        },
    ]
    query_feature_ids = list(
        unincorporated_public_context.get("revealed_preferences", {})
    )
    if query_feature_ids:
        cards.append({
            "action": "QUERY_REFORMULATION",
            "parameters": {
                "feature_id": {
                    "allowed_values": query_feature_ids,
                    "semantics": "Selects Q(feature=the exact public preference). Q0 is the prepared initial request.",
                },
            },
            "consequence_projection": _query_consequence_projection(
                current_process_queue,
                processing_feasibility,
                unincorporated_public_context,
                guide_order_has_remaining_books,
            ),
            "prediction_boundary": {
                "certain_effects": [
                    (
                        "Builds the selected finite Q(feature=exact public preference) and retains existing Books. "
                        "A reexposed Book may reenter an active Guide order and change the next Book."
                    ),
                    "Applies 1 effort unit for the Advisor action and 1 for sending the request.",
                    "Returns initiative to the User to send the request.",
                ],
                "conditional_effects": [
                    (
                        "The recommender response may add candidates; if it does, they are appended after the remaining Guide order."
                        if guide_order_has_remaining_books else
                        "The recommender response may add candidates; if it does, they are merged by public ranking and may change the next Book."
                    ),
                    "The User may process a returned candidate if disposition and horizon still permit it.",
                ],
                "unknown_results": [
                    "Whether new Books are added and their identities, number, or content, or whether any is chosen.",
                ],
            },
        })
    catalog_by_id = {item["book_id"]: item for item in catalog}
    disclosures = {
        book_id: item.get("canonical_disclosed_features", {})
        for book_id, item in catalog_by_id.items()
    }
    claims_by_book = {
        book_id: [
            exposure.get("recommender_feature_claims") or {}
            for exposure in item.get("exposures", [])
        ]
        for book_id, item in catalog_by_id.items()
    }
    endorse_book_ids = endorse_book_domain(
        current_process_queue, disclosures, claims_by_book, revealed,
    )
    cards.append({
        "action": "ENDORSE_BOOK",
        "parameters": {
            "book_id": {
                "allowed_values": endorse_book_ids,
                "semantics": (
                    "Selects one unseen eligible Book whose public description already "
                    "shows a revealed preference, to recommend with a complete book talk."
                ),
            },
        },
        "consequence_projection": {
            "queue_ref": "session.current_process_queue",
            "queue_after": "selected Book first, then the remaining queue in its current order",
            "grounding_feature_ids_by_book": {
                book_id: grounding_feature_ids(
                    claims_by_book[book_id], disclosures[book_id], revealed,
                )
                for book_id in endorse_book_ids
            },
            "disclosed_feature_ids_by_book": {
                book_id: list(
                    catalog_by_id[book_id].get("undisclosed_canonical_feature_ids", [])
                )
                for book_id in endorse_book_ids
            },
        },
        "prediction_boundary": {
            "certain_effects": [
                "Places the selected Book at the head of the queue.",
                "Presents every previously undisclosed canonical fact of the selected Book.",
                "Costs 1 interaction effort unit and returns initiative to the User.",
            ],
            "conditional_effects": [
                "The presented facts become User evidence only if the User processes the Book.",
                "With complete evidence, the User can settle that Book without detail requests.",
            ],
            "unknown_results": [
                "Whether the User keeps, sets aside, or chooses the selected Book.",
            ],
        },
    })
    return cards


def active_guide_book_ids(advisor_context):
    """Return the Guide parameter domain, not a proposed ordering."""
    eligible = []
    for book in advisor_context.get("advisor_catalog", []):
        exposures = [
            exposure for exposure in book.get("exposures", [])
            if (
                exposure.get("active", False)
                and not exposure.get("processed", False)
            )
        ]
        if not book.get("hard_constraint_violations") and exposures:
            eligible.append((
                min(
                    (
                        exposure.get("rank", 0),
                        recommender_sort_key(exposure.get("recommender_id")),
                    )
                    for exposure in exposures
                ),
                book["book_id"],
            ))
    return [book_id for _, book_id in sorted(eligible)]


def build_planner_context(advisor_context):
    """Return the complete public decision context for the Planner."""
    assert_advisor_context(advisor_context)
    context = deepcopy(advisor_context)
    for book in context.get("advisor_catalog", []):
        if not isinstance(book, dict):
            continue
        for exposure in book.get("exposures", []):
            if not isinstance(exposure, dict):
                continue
            exposure["recommender_feature_claims"] = (
                _canonical_recommender_feature_claims(
                    exposure.get("recommender_feature_claims", {})
                )
            )
    # Internal deliberation is strictly decision-local.  A malformed or
    # historical artifact must not turn a prior plan/intent into policy memory.
    internal_fields = {
        "previous_planner_intent", "previous_planner_plan",
        "previous_planner_reason", "planner_proposal", "planner_audit",
        "guide_specialist_selection", "guide_specialist_context",
        "guide_intent_audit", "intent", "plan", "reason",
    }

    def strip_internal(value):
        if isinstance(value, dict):
            for key in list(value):
                if key in internal_fields:
                    value.pop(key)
                else:
                    strip_internal(value[key])
        elif isinstance(value, list):
            for item in value:
                strip_internal(item)

    strip_internal(context)
    # Serialize now so malformed public artifacts fail before an LLM call.
    json.dumps(context, ensure_ascii=False)
    return context


def _guide_feature_domains(advisor_context):
    card = next(
        (
            card for card in advisor_context.get("action_cards", [])
            if card.get("action") == "GUIDED_REVIEW"
        ),
        None,
    )
    if card is None:
        raise ValueError("Guide specialist context requires a GUIDE Action Card")
    domains = (
        card.get("parameters", {})
        .get("guide_feature_ids", {})
        .get("domains_by_book", {})
    )
    if not isinstance(domains, dict) or any(
        not isinstance(book_id, str)
        or not isinstance(feature_ids, list)
        or not all(isinstance(feature_id, str) for feature_id in feature_ids)
        for book_id, feature_ids in domains.items()
    ):
        raise ValueError("Guide Action Card has invalid disclosure domains")
    return domains


def _validate_planner_intent(planner_intent):
    # Audit fields never make an otherwise executable Planner action invalid.
    # A missing/invalid intent is therefore represented explicitly as null for
    # the specialist instead of preventing a valid GUIDE from being executed.
    if planner_intent is None:
        return
    if not isinstance(planner_intent, dict):
        raise ValueError("Guide specialist context requires a Planner intent")
    if set(planner_intent) != {"objective"}:
        raise ValueError("Planner intent has an invalid contract")
    if planner_intent["objective"] not in GUIDE_INTENT_OBJECTIVES:
        raise ValueError("Planner intent objective is invalid for GUIDE")
    assert_advisor_context({"planner_intent": planner_intent})


def build_guide_specialist_context(
    advisor_context,
    *,
    trigger_type,
    request_reason,
    planner_intent,
):
    """Return the deterministic public subset used by the Guide specialist.

    Eligibility and disclosure domains are copied from the already-built Action
    Card.  This function neither ranks Books nor narrows a domain according to
    the Planner intent.
    """
    assert_advisor_context(advisor_context)
    _validate_planner_intent(planner_intent)
    if not isinstance(trigger_type, str) or not trigger_type:
        raise ValueError("Guide specialist context requires a trigger type")
    if request_reason is not None and not isinstance(request_reason, str):
        raise ValueError("Guide specialist request reason must be text or null")

    session = advisor_context.get("session", {})
    if not isinstance(session, dict):
        raise ValueError("Advisor context session must be an object")
    guide_order_domain = session.get("guide_order_domain", [])
    if not isinstance(guide_order_domain, list) or not all(
        isinstance(book_id, str) for book_id in guide_order_domain
    ):
        raise ValueError("Guide order domain must be a list of Book IDs")
    catalog_by_id = {
        book.get("book_id"): book
        for book in advisor_context.get("advisor_catalog", [])
        if isinstance(book, dict) and isinstance(book.get("book_id"), str)
    }
    disclosure_domains = _guide_feature_domains(advisor_context)
    if set(disclosure_domains) - set(guide_order_domain):
        raise ValueError("Guide disclosure domain contains an ineligible Book")

    eligible_books = []
    for book_id in guide_order_domain:
        book = catalog_by_id.get(book_id)
        if book is None:
            raise ValueError("Guide order domain references an unknown Book")
        claims = [
            _canonical_recommender_feature_claims(
                exposure.get("recommender_feature_claims", {})
            )
            for exposure in book.get("exposures", [])
        ]
        eligible_books.append({
            "book_id": book_id,
            "title": deepcopy(book.get("title")),
            "author": deepcopy(book.get("author")),
            "canonical_features": deepcopy(book.get("canonical_features", {})),
            "recommender_feature_claims": claims,
            "canonical_disclosures": deepcopy(
                book.get("canonical_disclosed_features", {})
            ),
            "user_incorporated_evidence": deepcopy(
                book.get("user_incorporated_evidence", {})
            ),
            "disclosure_feature_ids": deepcopy(
                disclosure_domains.get(book_id, [])
            ),
        })
    context = {
        "trigger": {
            "trigger_type": trigger_type,
            "request_reason": request_reason,
        },
        "planner_intent": deepcopy(planner_intent),
        "revealed_preferences": deepcopy(
            session.get("revealed_preferences", {})
        ),
        "constraints": deepcopy(session.get("constraints", {})),
        "current_process_queue": deepcopy(
            session.get("current_process_queue", [])
        ),
        "eligible_books": eligible_books,
    }
    assert_advisor_context(context)
    json.dumps(context, ensure_ascii=False)
    return context


def build_item_detail_specialist_context(advisor_context, *, book_id):
    """Return the single-Book public subset for a User ITEM_DETAIL request."""
    assert_advisor_context(advisor_context)
    if not isinstance(book_id, str) or not book_id:
        raise ValueError("ITEM_DETAIL specialist context requires a Book ID")
    book = next(
        (
            candidate for candidate in advisor_context.get("advisor_catalog", [])
            if candidate.get("book_id") == book_id
        ),
        None,
    )
    if book is None:
        raise ValueError(f"Unknown Book for ITEM_DETAIL: {book_id}")
    canonical_features = deepcopy(book.get("canonical_features", {}))
    disclosure = deepcopy(book.get("canonical_disclosed_features", {}))
    evidence = deepcopy(book.get("user_incorporated_evidence", {}))
    effective_feature_ids = [
        feature_id for feature_id in FEATURE_DOMAINS
        if feature_id not in disclosure
        and evidence.get(feature_id) != canonical_features.get(feature_id)
    ]
    context = {
        "requested_book": {"book_id": book_id},
        "book": {
            "book_id": book_id,
            "title": deepcopy(book.get("title")),
            "author": deepcopy(book.get("author")),
            "canonical_features": canonical_features,
            "user_incorporated_evidence": evidence,
            "canonical_disclosures": disclosure,
        },
        "revealed_preferences": deepcopy(
            advisor_context.get("session", {}).get("revealed_preferences", {})
        ),
        "effective_detail_feature_ids": effective_feature_ids,
    }
    assert_advisor_context(context)
    json.dumps(context, ensure_ascii=False)
    return context


def build_advisor_context(
    state,
    user,
    history=None,
    trigger_type=None,
    request_reason=None,
):
    """Return stable policy context without exposing User-private state."""
    if history is not None:
        assert_advisor_context({"interaction_history": history})
    catalog = _advisor_catalog(state, user)
    catalog_context = {"advisor_catalog": catalog}
    guide_order_domain = active_guide_book_ids(catalog_context)
    guided = list(state.get("guided_review_order") or [])
    guide_domain_set = set(guide_order_domain)
    current_process_queue = [
        book_id for book_id in guided if book_id in guide_domain_set
    ] + [
        book_id for book_id in guide_order_domain if book_id not in guided
    ]
    feedback = _session_feedback(state)
    processing_feasibility = _processing_feasibility(state)
    planning_facts = _planning_facts(state, user, feedback)
    context = {
        "session": {
            "current_query": state.get("current_query"),
            "query_history": list(dict.fromkeys(
                state.get("query_history", [])
            )),
            "constraints": deepcopy(state.get("query_constraints", {})),
            "revealed_preferences": deepcopy(user.revealed_preferences),
            "guide_order_domain": guide_order_domain,
            "current_process_queue": current_process_queue,
            "public_user_state": (
                request_reason if trigger_type == "USER_REQUEST" else None
            ),
            "user_transition": {
                "unseen_books_remaining": bool(guide_order_domain),
                "processing_feasibility": processing_feasibility,
            },
            "feedback": feedback,
            "action_outcomes": _action_outcomes(state),
            "planning_facts": planning_facts,
            "interaction_counts": {
                "user_turns": state.get("user_turns", 0),
                "effort_units": state.get("interaction_effort_units", 0),
                "processed_book_count": sum(
                    item["user_feedback"] != "UNPROCESSED"
                    for item in catalog
                ),
            },
        },
        "advisor_catalog": catalog,
        "action_cards": _action_cards(
            user,
            guide_order_domain,
            current_process_queue,
            catalog,
            processing_feasibility,
            trigger_type,
            request_reason,
            planning_facts["unincorporated_public_context"],
            bool(guided and current_process_queue),
        ),
    }
    expected_actions = tuple(
        action
        for action in SELECTOR_ACTIONS
        if action != "QUERY_REFORMULATION"
        or list(
            planning_facts["unincorporated_public_context"].get(
                "revealed_preferences", {}
            )
        )
    )
    if tuple(card["action"] for card in context["action_cards"]) != expected_actions:
        raise ValueError("Advisor Action Cards must contain each executable action once")
    assert_advisor_context(context)
    json.dumps(context, ensure_ascii=False)
    return context
