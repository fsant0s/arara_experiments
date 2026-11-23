"""Canonical Book facts disclosed by the Advisor during one episode.

Recommender claims are observations about a recommendation. They are not User
evidence. This module keeps the distinct public record of canonical facts that
the Advisor has actually disclosed for each Book.
"""

from feature_space import FEATURE_DOMAINS


def disclosed_features(disclosures, book_id):
    """Return Δ(book_id), the canonical facts already disclosed for a Book."""
    values = disclosures.get(book_id, {})
    if not isinstance(values, dict):
        raise ValueError("Canonical disclosure record must be an object")
    return dict(values)


def undisclosed_feature_ids(disclosures, book_id):
    """Return D(book_id): canonical feature domains not yet disclosed."""
    disclosed = disclosed_features(disclosures, book_id)
    return [feature for feature in FEATURE_DOMAINS if feature not in disclosed]


def effective_detail_feature_ids(book, visible_features, disclosures):
    """Return D_eff(Book), in canonical feature order.

    A detail is useful only when its canonical value would change the User's
    currently effective evidence. Recommender claims therefore exclude a
    feature only when the effective value already equals the canonical value.
    Facts in Delta were already presented by the Advisor and are never offered
    again through ITEM_DETAIL.
    """
    if not isinstance(book, dict) or not isinstance(book.get("book_id"), str):
        raise ValueError("D_eff requires a Book with a book_id")
    canonical = book.get("features")
    if not isinstance(canonical, dict) or set(canonical) != set(FEATURE_DOMAINS):
        raise ValueError("D_eff requires a complete canonical Book profile")
    if not isinstance(visible_features, dict):
        raise ValueError("D_eff requires User-visible feature evidence")
    disclosed = disclosed_features(disclosures, book["book_id"])
    return [
        feature
        for feature in FEATURE_DOMAINS
        if feature not in disclosed
        and visible_features.get(feature) != canonical[feature]
    ]


def disclose_canonical_features(disclosures, book_id, facts):
    """Record canonical facts once and return the newly disclosed subset."""
    if not isinstance(disclosures, dict):
        raise ValueError("Canonical disclosures must be a mutable object")
    if not isinstance(book_id, str) or not book_id:
        raise ValueError("Canonical disclosure requires a Book id")
    if not isinstance(facts, dict):
        raise ValueError("Canonical disclosure facts must be an object")

    known = disclosures.setdefault(book_id, {})
    if not isinstance(known, dict):
        raise ValueError("Canonical disclosure record must be an object")
    new_facts = {}
    for feature, value in facts.items():
        if feature not in FEATURE_DOMAINS:
            raise ValueError(f"Unknown canonical feature: {feature}")
        if value not in FEATURE_DOMAINS[feature]:
            raise ValueError(
                f"Invalid canonical disclosure: {feature}={value}"
            )
        previous = known.get(feature)
        if previous is not None and previous != value:
            raise ValueError(
                "Conflicting canonical disclosure for "
                f"{book_id}.{feature}: {previous!r} != {value!r}"
            )
        if previous is None:
            known[feature] = value
            new_facts[feature] = value
    return new_facts
