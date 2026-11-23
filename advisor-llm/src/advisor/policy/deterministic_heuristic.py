"""Transparent, public-context-only Advisor heuristic.

This policy is intentionally explicit rather than learned.  It receives the
same Advisor context as the LLM selector and uses only public facts exposed in
that context.  It does not change the action mask or inspect User-private
values.
"""

from feature_space import FEATURE_DOMAINS
from recommender_identity import recommender_sort_key
from .structural_parameters import structural_selection


HEURISTIC_ACTION_POLICY = "HEURISTIC_ACTION_POLICY"


def _selection(
    action,
    *,
    feature_id="",
    guide_order=None,
    guide_feature_ids=None,
    reason="",
):
    selection = {
        "action": action,
        "feature_id": feature_id,
        "guide_order": list(guide_order or []),
        "guide_feature_ids": dict(guide_feature_ids or {}),
        "reason": reason,
        "policy": HEURISTIC_ACTION_POLICY,
        "selection_origin": "HEURISTIC",
        "parameter_source": "HEURISTIC_RULE",
    }
    return selection


def _with_structural_parameters(action, advisor_context, selection):
    singleton = structural_selection(action, advisor_context)
    if singleton is None:
        return selection
    return {
        **selection,
        **singleton,
        "parameter_source": "STRUCTURAL_SINGLETON",
    }


def _card(advisor_context, action):
    return next(
        (
            card
            for card in advisor_context.get("action_cards", [])
            if card.get("action") == action
        ),
        None,
    )


def _query_feature_candidate(advisor_context):
    """Use the first exact public preference whose finite key was not sent."""
    session = advisor_context.get("session", {})
    planning = session.get("planning_facts", {})
    context = planning.get("unincorporated_public_context", {})
    pending = context.get("revealed_preferences", {})
    allowed = set(
        (_card(advisor_context, "QUERY_REFORMULATION") or {})
        .get("parameters", {})
        .get("feature_id", {})
        .get("allowed_values", [])
    )
    return next(
        (
            feature_id
            for feature_id in FEATURE_DOMAINS
            if feature_id in allowed and feature_id in pending
        ),
        None,
    )


def _preference_candidate(advisor_context):
    card = _card(advisor_context, "PREFERENCE_ELICITATION") or {}
    parameters = card.get("parameters", {})
    feature_parameters = parameters.get("feature_id", {})
    already_revealed = feature_parameters.get("already_revealed", {})
    projection = (card.get("consequence_projection") or {}).get(
        "response_groups_by_feature", {}
    )
    feature_order = [
        feature_id
        for feature_id in FEATURE_DOMAINS
        if feature_id in feature_parameters.get("allowed_values", [])
        and not already_revealed.get(feature_id, False)
    ]
    candidates = []
    for feature_id in feature_order:
        groups = projection.get(feature_id, {}).get(
            "matching_book_ids_by_answer", {}
        )
        nonempty_groups = sum(bool(book_ids) for book_ids in groups.values())
        if nonempty_groups >= 2:
            candidates.append((-nonempty_groups, feature_order.index(feature_id), feature_id))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][2]


def _exposure_rank(book):
    active = [
        exposure for exposure in book.get("exposures", [])
        if (
            exposure.get("active", False)
            and not exposure.get("processed", False)
        )
    ]
    if not active:
        return (float("inf"), "", "", "")
    return min(
        (
            exposure.get("rank")
            if isinstance(exposure.get("rank"), (int, float))
            else float("inf"),
            recommender_sort_key(exposure.get("recommender_id")),
            exposure.get("request_id", ""),
            exposure.get("exposure_id", ""),
        )
        for exposure in active
    )


def _guide_candidate(advisor_context):
    session = advisor_context.get("session", {})
    revealed = session.get("revealed_preferences", {})
    domain = list(session.get("guide_order_domain", []))
    current_queue = list(session.get("current_process_queue", []))
    catalog = {
        book.get("book_id"): book
        for book in advisor_context.get("advisor_catalog", [])
    }
    guide_projection = (
        _card(advisor_context, "GUIDED_REVIEW") or {}
    ).get("consequence_projection", {})
    feature_domains_by_book = guide_projection.get(
        "feature_domains_by_book", {}
    )
    scored = []
    for book_id in domain:
        book = catalog.get(book_id, {})
        canonical = book.get("canonical_features", {})
        match_count = sum(
            value in (revealed.get(feature, []) or [])
            for feature, value in canonical.items()
            if feature in revealed
        )
        new_fact_count = len(
            feature_domains_by_book.get(book_id, [])
        )
        rank = _exposure_rank(book)
        scored.append((
            -match_count,
            -new_fact_count,
            rank,
            book_id,
            book_id,
            new_fact_count,
        ))
    scored.sort()
    order = [item[4] for item in scored]
    has_new_facts = any(item[5] > 0 for item in scored)
    improves_next = bool(order) and order[0] != (current_queue[0] if current_queue else None)
    if not (improves_next or has_new_facts):
        return None
    feature_domains = (
        (_card(advisor_context, "GUIDED_REVIEW") or {})
        .get("parameters", {})
        .get("guide_feature_ids", {})
        .get("domains_by_book", {})
    )
    return order, {
        book_id: domain[0]
        for book_id, domain in feature_domains.items()
        if domain
    }


def select_heuristic_action(*, valid_actions, advisor_context=None, **_):
    """Choose an action using the confirmed transparent public rules."""
    if not valid_actions:
        raise ValueError("valid_actions must contain at least one action")
    # The transparent public rules predate ENDORSE_BOOK and do not use it.
    valid_actions = [
        action for action in valid_actions if action != "ENDORSE_BOOK"
    ] or list(valid_actions)
    context = advisor_context or {}
    session = context.get("session", {})
    feasibility = session.get("user_transition", {}).get(
        "processing_feasibility", {}
    )
    queue = list(session.get("current_process_queue", []))
    query_feature_id = _query_feature_candidate(context)
    query_possible = bool(
        feasibility.get("horizon_allows_query_then_processing", False)
    )

    if not queue:
        if (
            query_feature_id
            and query_possible
            and "QUERY_REFORMULATION" in valid_actions
        ):
            return _with_structural_parameters("QUERY_REFORMULATION", context, _selection(
                "QUERY_REFORMULATION",
                feature_id=query_feature_id,
                reason="Public context is unincorporated and a returned candidate could be processed.",
            ))
        return _selection(
            "STAY_SILENT" if "STAY_SILENT" in valid_actions else sorted(valid_actions)[0],
            reason="No public intervention can be used by the current queue state.",
        )

    feature_id = _preference_candidate(context)
    if feature_id and "PREFERENCE_ELICITATION" in valid_actions:
        return _with_structural_parameters("PREFERENCE_ELICITATION", context, _selection(
            "PREFERENCE_ELICITATION",
            feature_id=feature_id,
            reason="Ask the unrevealed feature that separates the most nonempty public groups.",
        ))

    guide_candidate = _guide_candidate(context)
    if guide_candidate is not None and "GUIDED_REVIEW" in valid_actions:
        guide_order, guide_feature_ids = guide_candidate
        return _with_structural_parameters("GUIDED_REVIEW", context, _selection(
            "GUIDED_REVIEW",
            guide_order=guide_order,
            guide_feature_ids=guide_feature_ids,
            reason="Apply a public-context order that changes the next book or reveals permitted facts.",
        ))

    if query_feature_id and query_possible and "QUERY_REFORMULATION" in valid_actions:
        return _with_structural_parameters("QUERY_REFORMULATION", context, _selection(
            "QUERY_REFORMULATION",
            feature_id=query_feature_id,
            reason="Use unincorporated public context when a returned candidate could be processed.",
        ))

    return _selection(
        "STAY_SILENT" if "STAY_SILENT" in valid_actions else sorted(valid_actions)[0],
        reason="No remaining public-context intervention has a defined immediate benefit.",
    )
