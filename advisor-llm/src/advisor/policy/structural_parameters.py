"""Deterministic detection of structurally unique Advisor parameters."""

from ..advisor_context import active_guide_book_ids


def _action_card(advisor_context, action):
    return next(
        (
            card
            for card in (advisor_context or {}).get("action_cards", [])
            if card.get("action") == action
        ),
        None,
    )


def structural_feature_parameterization(feature_ids):
    """Classify a finite, ordered feature domain without making a policy choice."""
    if not isinstance(feature_ids, list) or not all(
        isinstance(feature_id, str) for feature_id in feature_ids
    ):
        raise ValueError("Structural feature domain must be a list of feature IDs")
    if len(feature_ids) != len(set(feature_ids)):
        raise ValueError("Structural feature domain must not repeat a feature ID")
    if not feature_ids:
        return {"status": "EMPTY_DOMAIN"}
    if len(feature_ids) == 1:
        return {
            "status": "UNIQUE_PARAMETERIZATION",
            "feature_id": feature_ids[0],
        }
    return {"status": "MULTIPLE_PARAMETERIZATIONS"}


def structural_parameterization(action, advisor_context):
    """Describe whether an action has zero, one, or many parameterizations.

    The result deliberately describes only the public Action Card.  It does
    not rank actions or choose between them, so every policy can apply the
    same structural shortcut without receiving policy advice.
    """
    card = _action_card(advisor_context, action)
    if card is None:
        raise ValueError(f"Missing Action Card for {action}")

    if action in {"PREFERENCE_ELICITATION", "QUERY_REFORMULATION"}:
        feature_ids = list(
            card.get("parameters", {})
            .get("feature_id", {})
            .get("allowed_values", [])
        )
        return structural_feature_parameterization(feature_ids)

    if action == "GUIDED_REVIEW":
        book_ids = list(active_guide_book_ids(advisor_context or {}))
        domains = (
            card.get("parameters", {})
            .get("guide_feature_ids", {})
            .get("domains_by_book", {})
        )
        if not book_ids:
            return {
                "status": "UNIQUE_PARAMETERIZATION",
                "guide_order": [],
                "guide_feature_ids": {},
                "reason": "EMPTY_DOMAIN",
            }
        if len(book_ids) == 1:
            book_id = book_ids[0]
            feature_ids = list(domains.get(book_id, []))
            if len(feature_ids) <= 1:
                return {
                    "status": "UNIQUE_PARAMETERIZATION",
                    "guide_order": [book_id],
                    "guide_feature_ids": (
                        {book_id: feature_ids[0]} if feature_ids else {}
                    ),
                    "reason": "UNIQUE_PARAMETERIZATION",
                }
        return {"status": "MULTIPLE_PARAMETERIZATIONS"}

    return {"status": "PARAMETERLESS"}


def structural_selection(action, advisor_context):
    """Return unique public parameters, or ``None`` when a policy must choose."""
    parameterization = structural_parameterization(action, advisor_context)
    if parameterization["status"] != "UNIQUE_PARAMETERIZATION":
        return None
    selection = {
        key: value
        for key, value in parameterization.items()
        if key not in {"status", "reason"}
    }
    return {
        **selection,
        "selection_origin": "STRUCTURAL_SINGLETON",
        "structural_singleton_reason": parameterization.get(
            "reason", "UNIQUE_PARAMETERIZATION",
        ),
    }
