"""Pure private utility intervals for the Model-1 User architecture.

Scores use the existing exact unit of 1 / (FEATURE_COUNT ** 2).  This module
has no User/session dependency: M1 deliberately does not alter transitions.
"""

from feature_space import FEATURE_DOMAINS


UNKNOWN_EVIDENCE_VALUES = frozenset({None, "unknown", "unresolved"})


def architecture_a_scores(
    latent_preferences,
    visible_book_features,
    articulated_feature_ids,
):
    """Return integer lower, upper, and expected scores for one book.

    A known value in an articulated dimension is an exact match or mismatch.
    Every other dimension remains uncertain for robust choice and contributes
    the uniform domain prior to expected utility.  In particular, seeing a
    book value alone does not make an unarticulated preference usable.
    """
    if not isinstance(latent_preferences, dict):
        raise ValueError("latent_preferences must be an object")
    if not isinstance(visible_book_features, dict):
        raise ValueError("visible_book_features must be an object")
    if not isinstance(articulated_feature_ids, (set, frozenset, tuple, list)):
        raise ValueError("articulated_feature_ids must be a collection")

    feature_count = len(FEATURE_DOMAINS)
    articulated = frozenset(articulated_feature_ids)
    unknown_articulated = articulated - set(FEATURE_DOMAINS)
    if unknown_articulated:
        raise ValueError(
            "Unknown articulated feature(s): " + ", ".join(sorted(unknown_articulated))
        )
    unexpected_evidence = set(visible_book_features) - set(FEATURE_DOMAINS)
    if unexpected_evidence:
        raise ValueError(
            "Unknown visible feature(s): " + ", ".join(sorted(unexpected_evidence))
        )

    lower_score = 0
    upper_score = 0
    expected_score = 0
    exact_feature_ids = []
    uncertain_feature_ids = []

    for feature, domain in FEATURE_DOMAINS.items():
        preference = latent_preferences.get(feature)
        if preference not in domain:
            raise ValueError(f"Missing or invalid latent preference for {feature}")
        value = visible_book_features.get(feature)
        if value not in UNKNOWN_EVIDENCE_VALUES and value not in domain:
            raise ValueError(f"Invalid visible feature: {feature}={value}")

        exact = feature in articulated and value not in UNKNOWN_EVIDENCE_VALUES
        if exact:
            contribution = feature_count * int(value == preference)
            lower_score += contribution
            upper_score += contribution
            expected_score += contribution
            exact_feature_ids.append(feature)
            continue

        # A preference not yet articulated cannot be used merely because the
        # canonical book value happens to be visible.  Its expected match
        # probability is uniform over the feature domain.
        lower_score += 0
        upper_score += feature_count
        expected_score += feature_count // len(domain)
        uncertain_feature_ids.append(feature)

    return {
        "S_L": lower_score,
        "S_U": upper_score,
        "S_E": expected_score,
        "exact_feature_ids": tuple(exact_feature_ids),
        "uncertain_feature_ids": tuple(uncertain_feature_ids),
    }
