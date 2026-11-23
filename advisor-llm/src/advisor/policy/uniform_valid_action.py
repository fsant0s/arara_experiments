"""Uniform baseline over action and parameter domains."""

from ..advisor_context import active_guide_book_ids
from .structural_parameters import structural_selection


def select_uniform_valid_action(*, rng, valid_actions, advisor_context=None, **_):
    """Sample an action, feature, or complete Guide permutation uniformly."""
    if not valid_actions:
        raise ValueError("valid_actions must contain at least one action")
    ordered_actions = sorted(valid_actions)
    if len(ordered_actions) == 1:
        action = ordered_actions[0]
        selection = {
            "action": action,
            "policy": "UNIFORM_ACTION_POLICY",
            "selection_origin": "UNIFORM",
            "parameter_source": "UNIFORM_DRAW",
            "selection_mode": "DETERMINISTIC_ONLY_VALID_ACTION",
        }
    else:
        action = rng.choice(ordered_actions)
        selection = {
            "action": action,
            "policy": "UNIFORM_ACTION_POLICY",
            "selection_origin": "UNIFORM",
            "parameter_source": "UNIFORM_DRAW",
        }
    selection["feature_id"] = ""
    selection["guide_order"] = []
    selection["guide_feature_ids"] = {}
    singleton = structural_selection(action, advisor_context or {})
    if singleton is not None:
        return {
            **selection,
            **singleton,
            "parameter_source": "STRUCTURAL_SINGLETON",
        }
    cards = (advisor_context or {}).get("action_cards", [])
    if action == "PREFERENCE_ELICITATION":
        feature_ids = next((
            list(card.get("parameters", {}).get("feature_id", {}).get(
                "allowed_values", []
            ))
            for card in cards
            if card.get("action") == action
        ), [])
        if not feature_ids:
            raise ValueError("PREFERENCE_ELICITATION requires feature_id values")
        selection["feature_id"] = (
            feature_ids[0]
            if len(feature_ids) == 1
            else rng.choice(feature_ids)
        )
    elif action == "GUIDED_REVIEW":
        guide_order = active_guide_book_ids(advisor_context or {})
        selection["guide_order"] = rng.sample(
            list(guide_order),
            k=len(guide_order),
        )
        feature_domains = next((
            card.get("parameters", {}).get("guide_feature_ids", {}).get(
                "domains_by_book", {}
            )
            for card in cards
            if card.get("action") == action
        ), {})
        selection["guide_feature_ids"] = {
            book_id: rng.choice(domain)
            for book_id, domain in feature_domains.items()
            if domain
        }
    elif action == "ENDORSE_BOOK":
        book_ids = next((
            list(card["parameters"]["book_id"]["allowed_values"])
            for card in cards if card.get("action") == action
        ), [])
        if not book_ids:
            raise ValueError("ENDORSE_BOOK in valid_actions requires book_id values")
        selection["book_id"] = rng.choice(book_ids)
    elif action == "QUERY_REFORMULATION":
        feature_ids = next((
            list(card.get("parameters", {}).get("feature_id", {}).get(
                "allowed_values", []
            ))
            for card in cards if card.get("action") == action
        ), [])
        if not feature_ids:
            raise ValueError(
                "QUERY_REFORMULATION in valid_actions requires feature_id values"
            )
        selection["feature_id"] = rng.choice(feature_ids)
    return selection
