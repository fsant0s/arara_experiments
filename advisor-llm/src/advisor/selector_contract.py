"""Advisor-context and internal-deliberation contracts for the Advisor."""

SELECTOR_ACTIONS = (
    "STAY_SILENT",
    "PREFERENCE_ELICITATION",
    "GUIDED_REVIEW",
    "QUERY_REFORMULATION",
    "ENDORSE_BOOK",
)

# Audit-only Guide vocabulary. Intent exists only to communicate a high-level
# objective to the Guide specialist; it never contains a Book, feature, or
# order. All executable Guide parameters remain in the specialist's domain.
GUIDE_INTENT_OBJECTIVES = (
    "CHANGE_NEXT_BOOK",
    "REVEAL_NEW_FACTS",
    "CORRECT_RECOMMENDER_CLAIMS",
)
# A contingency is an audit-only observation after the visible action. It is
# neither an Advisor trigger nor an action queue. Guide, Query, and silence
# return initiative to the User; a later Advisor opportunity can therefore
# arise only through one of these User request reasons. A new preference answer
# is the sole immediate reentry trigger.
PLANNER_CONTINGENCY_OBSERVATIONS_BY_ACTION = {
    "STAY_SILENT": ("USER_PAUSED", "USER_STUCK", "CHOICE_FAILED"),
    "PREFERENCE_ELICITATION": ("PREFERENCE_RESPONSE",),
    "GUIDED_REVIEW": ("USER_PAUSED", "USER_STUCK", "CHOICE_FAILED"),
    "QUERY_REFORMULATION": ("USER_PAUSED", "USER_STUCK", "CHOICE_FAILED"),
    "ENDORSE_BOOK": ("USER_PAUSED", "USER_STUCK", "CHOICE_FAILED"),
}
PLANNER_CONTINGENCY_OBSERVATIONS = tuple(dict.fromkeys(
    observation
    for observations in PLANNER_CONTINGENCY_OBSERVATIONS_BY_ACTION.values()
    for observation in observations
))

# The Planner is internal to one Advisor decision.  It may inspect the same
# Advisor-visible context, but never mutates session state.
INTERNAL_DELIBERATION_ROLES = (
    "PLANNER",
)
INTERNAL_DELIBERATION_STAGES = (
    "PROPOSAL",
    "FINAL_SELECTION",
)
DELIBERATION_RECORD_SCOPE = "EPISODE"
DELIBERATION_USES_TRAINING = False

ENVIRONMENT_OPERATIONS = (
    "CONSTRAINT_FILTER",
    "RECOMMENDER_RESPONSE_INTEGRATION",
    "APPLY_REVEALED_PREFERENCES",
)

PUBLIC_USER_FEEDBACK = (
    "PROCESSED",
    "SHORTLISTED",
    "SET_ASIDE",
    "CHOSEN",
)

FORBIDDEN_ADVISOR_CONTEXT_FIELDS = frozenset({
    "latent_preferences",
    "latent_constraints",
    "perceived_utility",
    "complete_utility",
    "preference_beliefs",
    "preference_uncertainty",
    "preference_uncertainty_by_feature",
    "search_willingness",
    "choice_acceptance_reserve",
    "acceptance_reserve",
    "choice_acceptance_k",
    "acceptance_k",
    "K",
    "p",
    "P",
    "S",
    "U_min",
    "U_max",
    "set_aside_cause",
    "choice_rejection_cause",
    "perceived_utility_score",
    "draw",
    "seed",
    "user_realization_key",
    "initial_latent_preferences",
    "initial_preference_beliefs",
    "preference_initialization",
    "historical_books",
    "historical_statistics",
    "book_states",
    "feature_evidence",
    "supplemental_knowledge",
    "processing_decision_state",
    # Model 1 private attention realization and its random streams.
    "modeled_choice_overload",
    "process_probability",
    "attention_budget_quantile",
    "attention_budget",
    "cognitive_units",
    "search_willingness",
    "continuation_draw",
    "continuation_index",
    "abandonment_draw",
    "abandonment_index",
    "private_random_draw_history",
    "recommender_response_cache",
    "current_query_key",
    "ledger_scope",
})

# Exact symbolic names are deliberately banned as well as the descriptive
# names above.  They appear in the Model-1 specification and must never become
# a convenient alias for a private realization in a new context builder.
_FORBIDDEN_SYMBOLIC_PRIVATE_FIELDS = frozenset({
    "B",
    "W",
    "K",
    "lambda",
    "λ",
    "pi",
    "π",
    "unarticulated_lambda",
    "non_articulated_lambda",
    "lambda_unarticulated",
    "unarticulated_prior",
    "unarticulated_pi",
    "unarticulated_probability",
})
_FORBIDDEN_PRIVATE_KEY_FRAGMENTS = (
    "quantile",
    "stream",
    "draw",
)
_PUBLIC_ADVISOR_CONTEXT_INDEX_FIELDS = frozenset({
    # This is an Action Card's public, deterministic position, not a User RNG
    # ledger index. All other index-bearing fields are rejected by default.
    "next_book_after_parameter_index",
})
_FORBIDDEN_PRIVATE_INDEX_FIELDS = frozenset({
    "continuation_index",
    "abandonment_index",
    "private_index",
    "random_index",
    "stream_index",
    "draw_index",
})
_FORBIDDEN_PRIVATE_STREAM_VALUES = frozenset({
    "process_continuation:v1",
    "abandonment:v1",
})


def is_forbidden_advisor_context_key(key):
    """Whether a field name denotes private Model-1 state.

    Quantiles, random-stream identifiers, draws, and their indexes remain
    private irrespective of a future context builder's exact spelling.
    """
    if not isinstance(key, str):
        return False
    normalized = key.casefold()
    return (
        key in FORBIDDEN_ADVISOR_CONTEXT_FIELDS
        or key in _FORBIDDEN_SYMBOLIC_PRIVATE_FIELDS
        or normalized in _FORBIDDEN_SYMBOLIC_PRIVATE_FIELDS
        or normalized in _FORBIDDEN_PRIVATE_INDEX_FIELDS
        or any(fragment in normalized for fragment in _FORBIDDEN_PRIVATE_KEY_FRAGMENTS)
        or (
            "index" in normalized
            and normalized not in _PUBLIC_ADVISOR_CONTEXT_INDEX_FIELDS
        )
    )


def is_forbidden_advisor_context_value(value):
    """Whether a scalar exposes a named private random stream."""
    return isinstance(value, str) and value in _FORBIDDEN_PRIVATE_STREAM_VALUES


def assert_advisor_context(context):
    """Reject an Advisor context containing a prohibited User-private field."""
    if not isinstance(context, dict):
        raise ValueError("Advisor context must be an object")

    forbidden_paths = []

    def visit(value, path):
        if isinstance(value, dict):
            for key, nested in value.items():
                nested_path = (*path, key)
                if is_forbidden_advisor_context_key(key):
                    forbidden_paths.append(".".join(nested_path))
                visit(nested, nested_path)
        elif isinstance(value, list):
            for index, nested in enumerate(value):
                visit(nested, (*path, str(index)))
        elif is_forbidden_advisor_context_value(value):
            forbidden_paths.append(".".join(path))

    visit(context, ())
    if forbidden_paths:
        raise ValueError(
            "Advisor context contains forbidden private fields: "
            + ", ".join(sorted(set(forbidden_paths)))
        )


def assert_internal_deliberation_context(context, *, role):
    """Apply the Advisor privacy boundary to an internal deliberation role."""
    if role not in INTERNAL_DELIBERATION_ROLES:
        raise ValueError(
            "Unknown internal deliberation role: "
            f"{role!r}; expected one of {INTERNAL_DELIBERATION_ROLES}"
        )
    assert_advisor_context(context)
