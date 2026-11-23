"""Deterministic baseline with a documented, non-adaptive action cycle."""

from feature_space import FEATURE_DOMAINS

from ..advisor_context import active_guide_book_ids
from ..selector_contract import SELECTOR_ACTIONS
from .structural_parameters import structural_selection


def _fixed_cycle():
    cycle = []
    for feature_id in FEATURE_DOMAINS:
        cycle.extend((
            ("PREFERENCE_ELICITATION", feature_id),
            ("GUIDED_REVIEW", ""),
            ("ENDORSE_BOOK", ""),
            ("STAY_SILENT", ""),
        ))
    cycle.extend((
        ("GUIDED_REVIEW", ""),
        ("ENDORSE_BOOK", ""),
        ("STAY_SILENT", ""),
    ))
    return tuple(cycle)


FIXED_SEQUENCE = _fixed_cycle()


def _fixed_cycle_cursor(interaction_history):
    """Reconstruct the Fixed cursor from completed, serializable decisions."""
    cursor = 0
    for item in interaction_history or []:
        if (
            item.get("actor") != "ADVISOR"
            or item.get("action") not in SELECTOR_ACTIONS
        ):
            continue
        consumed = item.get("fixed_cycle_positions_consumed", 1)
        if (
            not isinstance(consumed, int)
            or isinstance(consumed, bool)
            or consumed < 1
        ):
            raise ValueError("Fixed cycle consumption must be a positive integer")
        cursor += consumed
    return cursor


def _preference_feature_ids(advisor_context):
    for card in advisor_context.get("action_cards", []):
        if card.get("action") == "PREFERENCE_ELICITATION":
            return list(
                card.get("parameters", {})
                .get("feature_id", {})
                .get("allowed_values", [])
            )
    return []


def _query_feature_ids(advisor_context):
    for card in advisor_context.get("action_cards", []):
        if card.get("action") == "QUERY_REFORMULATION":
            return list(card.get("parameters", {}).get("feature_id", {}).get(
                "allowed_values", []
            ))
    return []


def _endorse_book_ids(advisor_context):
    for card in advisor_context.get("action_cards", []):
        if card.get("action") == "ENDORSE_BOOK":
            return list(card["parameters"]["book_id"]["allowed_values"])
    return []


def select_fixed_priority_action(
    *,
    valid_actions,
    advisor_context=None,
    interaction_history=None,
    **_,
):
    """Select the next entry in the fixed, non-adaptive sequence."""
    if not valid_actions:
        raise ValueError("valid_actions must contain at least one action")

    cursor = _fixed_cycle_cursor(interaction_history)
    skipped = []
    book_id = ""
    for offset in range(len(FIXED_SEQUENCE)):
        position = (cursor + offset) % len(FIXED_SEQUENCE)
        action, feature_id = FIXED_SEQUENCE[position]
        if action in valid_actions:
            break
        skipped.append({
            "cycle_position": position,
            "action": action,
            "feature_id": feature_id,
        })
    else:
        raise ValueError("Fixed sequence has no action in the current action menu")

    singleton = structural_selection(action, advisor_context or {})
    if singleton is not None:
        feature_id = singleton.get("feature_id", "")
        guide_order = singleton.get("guide_order", [])
        guide_feature_ids = singleton.get("guide_feature_ids", {})
        parameter_source = "STRUCTURAL_SINGLETON"
        structural_singleton_reason = singleton["structural_singleton_reason"]
    elif action == "PREFERENCE_ELICITATION":
        if feature_id not in _preference_feature_ids(advisor_context or {}):
            raise ValueError(
                "Fixed sequence feature is absent from the PREFERENCE_ELICITATION "
                "Action Card: "
                + feature_id
            )
        guide_order = []
        parameter_source = "FIXED_RULE"
        structural_singleton_reason = None
    elif action == "GUIDED_REVIEW":
        feature_id = ""
        guide_order = active_guide_book_ids(advisor_context or {})
        feature_domains = next((
            card.get("parameters", {}).get("guide_feature_ids", {}).get(
                "domains_by_book", {}
            )
            for card in (advisor_context or {}).get("action_cards", [])
            if card.get("action") == action
        ), {})
        guide_feature_ids = {
            book_id: domain[0]
            for book_id, domain in feature_domains.items()
            if domain
        }
        parameter_source = "FIXED_RULE"
        structural_singleton_reason = None
    elif action == "ENDORSE_BOOK":
        feature_id = ""
        guide_order = []
        guide_feature_ids = {}
        endorse_book_ids = _endorse_book_ids(advisor_context or {})
        if not endorse_book_ids:
            raise ValueError("ENDORSE_BOOK in valid_actions requires book_id values")
        book_id = endorse_book_ids[0]
        parameter_source = "FIXED_RULE"
        structural_singleton_reason = None
    elif action == "QUERY_REFORMULATION":
        query_features = _query_feature_ids(advisor_context or {})
        if not query_features:
            raise ValueError(
                "QUERY_REFORMULATION in valid_actions requires feature_id values"
            )
        feature_id = query_features[0]
        guide_order = []
        guide_feature_ids = {}
        parameter_source = "FIXED_RULE"
        structural_singleton_reason = None
    else:
        feature_id = ""
        guide_order = []
        guide_feature_ids = {}
        parameter_source = "FIXED_RULE"
        structural_singleton_reason = None

    if action == "PREFERENCE_ELICITATION":
        guide_feature_ids = {}

    return {
        "action": action,
        "feature_id": feature_id,
        "guide_order": guide_order,
        "guide_feature_ids": guide_feature_ids,
        "book_id": book_id,
        "policy": "FIXED_PRIORITY_POLICY",
        "selection_origin": "FIXED",
        "parameter_source": parameter_source,
        "structural_singleton_reason": structural_singleton_reason,
        "fixed_cycle_cursor_before": cursor,
        "fixed_cycle_positions_consumed": len(skipped) + 1,
        "fixed_skipped_unavailable": skipped,
    }
