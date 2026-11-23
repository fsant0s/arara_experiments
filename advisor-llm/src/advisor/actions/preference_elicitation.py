"""One pure public preference question selected by the Advisor."""

from feature_space import FEATURE_DOMAINS
from user.policy import answer_preference


def run_preference_elicitation(user, feature_id, print_fn=print):
    """Record one preference without exposing or changing any Book fact."""
    if feature_id not in FEATURE_DOMAINS:
        raise ValueError("PREFERENCE_ELICITATION requires a canonical feature_id")
    domain = list(FEATURE_DOMAINS[feature_id])
    response = answer_preference(
        user,
        feature_id,
        domain,
        print_fn=print_fn,
    )
    return {
        "status": "COMPLETED",
        "feature_id": feature_id,
        "available_values": domain,
        "answer": response["selected_value"],
        "preference_was_new": response["preference_was_new"],
        "redundant": not response["preference_was_new"],
        "revealed_preferences": dict(user.revealed_preferences),
        "decision_progress": response["preference_was_new"],
        "user_turns": 1,
        "interaction_effort_units": 1,
    }
