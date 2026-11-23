"""Finite, deterministic recommender query keys."""

from feature_space import FEATURE_DOMAINS


def _exact_context_preferences(context):
    if not isinstance(context, dict):
        return {}
    preferences = context.get("revealed_preferences", {})
    if not isinstance(preferences, dict):
        return {}
    return {
        feature_id: values[0]
        for feature_id, values in preferences.items()
        if (
            feature_id in FEATURE_DOMAINS
            and isinstance(values, (list, tuple))
            and len(values) == 1
            and values[0] in FEATURE_DOMAINS[feature_id]
        )
    }


def unincorporated_query_context(
    user,
    query_constraints,
    emitted_query_keys=None,
    incorporated_query_context=None,
):
    """Return exact preferences whose finite Query key was not sent yet.

    Q0 incorporates every exact preference already expressed by the original
    request. Later exact preferences remain eligible until their own finite
    Q(feature=value) is emitted.
    """
    del query_constraints
    emitted = set(emitted_query_keys or [])
    exact = user.exact_revealed_preferences()
    q0_exact = _exact_context_preferences(incorporated_query_context)
    return {
        "constraints": {},
        "revealed_preferences": {
            feature_id: [value]
            for feature_id, value in exact.items()
            if (
                q0_exact.get(feature_id) != value
                and finite_query_key(feature_id, user) not in emitted
            )
        },
    }


def finite_query_feature_ids(
    user,
    incorporated_query_context=None,
    emitted_query_keys=None,
):
    """Public parameter domain for exact Q(feature=value) keys."""
    unincorporated = unincorporated_query_context(
        user,
        {},
        emitted_query_keys,
        incorporated_query_context,
    )
    return [
        feature_id
        for feature_id in FEATURE_DOMAINS
        if feature_id in unincorporated["revealed_preferences"]
    ]


def finite_query_key(feature_id, user):
    """Return a stable public key; Q0 is the initially prepared request."""
    if not feature_id:
        return "Q0"
    value = user.exact_revealed_preferences().get(feature_id)
    if value is None:
        raise ValueError("Query feature must have one exact public value")
    return f"PREFERENCE:{feature_id}={value}"


def run_query_reformulation(
    current_query,
    query_constraints,
    user,
    incorporated_query_context=None,
    previous_queries=None,
    model=None,
    feature_id="",
):
    """Build Q0 for preparation or one Q(feature=public value), with no LLM call.

    The old free-form reformulation and semantic correction loop deliberately do
    not exist here: each episode has one prepared Q0 and at most one key for
    each of the twelve publicly revealed preference domains.
    """
    del incorporated_query_context, previous_queries, model
    if not isinstance(current_query, str) or not current_query.strip():
        raise ValueError("current_query must be a non-empty string")
    if feature_id:
        key = finite_query_key(feature_id, user)
        value = user.exact_revealed_preferences()[feature_id]
        query = (
            current_query.strip()
            + f"\n\nWhen possible, prefer books with {feature_id}="
            + str(value)
            + "."
        )
    else:
        key = "Q0"
        query = current_query.strip()
    return {
        "query": query,
        "query_key": key,
        "query_history": [query],
        "response": "NONE",
        "accepted": bool(feature_id),
        "redundant": False,
        "user_turns": 0,
        "interaction_effort_units": 1,
    }
