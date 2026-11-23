from .selector_contract import SELECTOR_ACTIONS
from .actions.query_reformulation import finite_query_feature_ids
from .actions.guided_review import active_guide_book_ids
from .actions.endorse_book import endorse_book_domain


ADVISOR_ACTIONS = SELECTOR_ACTIONS

TRIGGER_TYPES = (
    "USER_REQUEST",
    "RECOMMENDER_RESPONSE",
    "PREFERENCE_RESPONSE",
)


def get_valid_actions(
    books,
    user,
    query_constraints,
    trigger_type,
    request_reason=None,
    critic_state=None,
    exposures=None,
    **_,
):
    """Return the full action menu for a structurally valid Advisor turn."""
    if trigger_type not in TRIGGER_TYPES:
        raise ValueError(f"Invalid trigger_type: {trigger_type}")
    if request_reason not in (
        None,
        "USER_PAUSED",
        "USER_STUCK",
        "CHOICE_FAILED",
    ):
        raise ValueError(f"Invalid request_reason: {request_reason}")
    if request_reason in {
        "USER_PAUSED",
        "USER_STUCK",
        "CHOICE_FAILED",
    } and trigger_type != "USER_REQUEST":
        raise ValueError(f"{request_reason} requires trigger_type USER_REQUEST")
    actions = list(ADVISOR_ACTIONS)
    # Q0 is prepared by the environment, not selected by an Advisor policy.
    # A policy Query therefore exists only when it can name one exact public
    # preference in its finite parameter domain.
    query_state = critic_state if isinstance(critic_state, dict) else {}
    if user is None or not finite_query_feature_ids(
        user,
        query_state.get("incorporated_query_context"),
        query_state.get("emitted_query_keys", []),
    ):
        actions.remove("QUERY_REFORMULATION")
    claims_by_book = {}
    for exposure in exposures or []:
        claims_by_book.setdefault(exposure.get("book_id"), []).append(
            exposure.get("visible_features") or {}
        )
    if not endorse_book_domain(
        active_guide_book_ids(books, exposures or []),
        query_state.get("canonical_disclosures", {}),
        claims_by_book,
        user.revealed_preferences if user is not None else {},
    ):
        actions.remove("ENDORSE_BOOK")
    return actions
