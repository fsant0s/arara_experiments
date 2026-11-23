"""Deterministic, Advisor-visible Book comparisons for the LLM roles."""

from copy import deepcopy
from fractions import Fraction

from feature_space import FEATURE_DOMAINS
from ..selector_contract import assert_advisor_context

# A single public leader matching at most this many revealed preferences is
# weak: in the development runs every robust choice reached its Guide with a
# leader matching two or more, and no single one-match leader produced one.
# Questions may then separate the leader from the next tier of Books.
WEAK_LEADER_MAX_MATCHES = 1


def _book_projection(books, revealed_preferences):
    """Summarize public compatibility without deriving a policy decision.

    The Advisor already receives canonical Book facts in its role contexts and
    the User's explicitly revealed preferences.  This module only counts and
    groups those supplied facts; it never receives a User realization or
    predicts a choice.
    """
    if not isinstance(revealed_preferences, dict):
        raise ValueError("Public projection requires revealed preferences")
    revealed = {}
    for feature_id, values in revealed_preferences.items():
        if (
            not isinstance(feature_id, str)
            or not isinstance(values, (list, tuple))
            or not all(isinstance(value, str) for value in values)
        ):
            raise ValueError(
                "Public projection requires string preference values in a list or tuple"
            )
        revealed[feature_id] = set(values)
    rows = []
    for book in books:
        book_id = book.get("book_id")
        features = book.get("canonical_features", {})
        if not isinstance(book_id, str) or not isinstance(features, dict):
            raise ValueError("Public projection requires Books with features")
        matching_feature_ids = []
        nonmatching_feature_ids = []
        for feature_id in sorted(revealed):
            value = features.get(feature_id)
            if not isinstance(value, str):
                continue
            if value in revealed[feature_id]:
                matching_feature_ids.append(feature_id)
            else:
                nonmatching_feature_ids.append(feature_id)
        rows.append({
            "book_id": book_id,
            "matching_revealed_preference_count": len(matching_feature_ids),
            "matching_revealed_feature_ids": matching_feature_ids,
            "nonmatching_revealed_feature_ids": nonmatching_feature_ids,
        })

    greatest_count = max(
        (row["matching_revealed_preference_count"] for row in rows),
        default=None,
    )
    leader_book_ids = [
        row["book_id"] for row in rows
        if row["matching_revealed_preference_count"] == greatest_count
    ]
    weak_leader = (
        len(leader_book_ids) == 1
        and greatest_count is not None
        and greatest_count <= WEAK_LEADER_MAX_MATCHES
    )
    contender_ids = {
        row["book_id"] for row in rows
        if row["matching_revealed_preference_count"] >= (
            greatest_count - 1 if weak_leader else greatest_count
        )
    } if rows else set()
    leader_books = [book for book in books if book.get("book_id") in contender_ids]
    response_groups = []
    for feature_id in sorted({
        feature_id
        for book in leader_books
        for feature_id, value in book.get("canonical_features", {}).items()
        if isinstance(feature_id, str) and isinstance(value, str)
    } - set(revealed)):
        book_ids_by_value = {}
        for book in leader_books:
            value = book["canonical_features"].get(feature_id)
            if isinstance(value, str):
                book_ids_by_value.setdefault(value, []).append(book["book_id"])
        if len(book_ids_by_value) > 1:
            response_groups.append({
                "feature_id": feature_id,
                "leader_book_ids_by_value": {
                    value: book_ids_by_value[value]
                    for value in sorted(book_ids_by_value)
                },
            })
    def leader_count(preferences):
        counts = []
        for book in books:
            features = book["canonical_features"]
            counts.append(sum(
                features.get(feature_id) in values
                for feature_id, values in preferences.items()
            ))
        greatest = max(counts, default=None)
        return sum(count == greatest for count in counts)

    split_candidates = []
    feature_positions = {
        feature_id: position
        for position, feature_id in enumerate(FEATURE_DOMAINS)
    }
    for group in response_groups:
        feature_id = group["feature_id"]
        domain = FEATURE_DOMAINS.get(feature_id)
        if not domain:
            continue
        leader_counts = []
        for value in domain:
            hypothetical_preferences = dict(revealed)
            hypothetical_preferences[feature_id] = {value}
            leader_counts.append(leader_count(hypothetical_preferences))
        split_candidates.append((
            max(leader_counts),
            Fraction(sum(leader_counts), len(leader_counts)),
            feature_positions[feature_id],
            feature_id,
        ))
    leader_split_feature_id = (
        min(split_candidates)[-1] if split_candidates else None
    )
    return {
        "eligible_book_ids": [row["book_id"] for row in rows],
        "revealed_feature_ids": sorted(revealed),
        "books": rows,
        "leader_book_ids": leader_book_ids,
        "weak_leader": weak_leader,
        "split_contender_book_ids": [
            row["book_id"] for row in rows if row["book_id"] in contender_ids
        ],
        "unrevealed_leader_response_groups": response_groups,
        "leader_split_feature_id": leader_split_feature_id,
    }


def with_planner_public_projection(planner_context):
    """Return a Planner-only context augmented with public comparisons."""
    context = deepcopy(planner_context)
    session = context.get("session", {})
    eligible_ids = session.get("guide_order_domain", [])
    catalog_by_id = {
        book.get("book_id"): book
        for book in context.get("advisor_catalog", [])
        if isinstance(book, dict) and isinstance(book.get("book_id"), str)
    }
    if (
        not isinstance(eligible_ids, list)
        or len(eligible_ids) != len(set(eligible_ids))
    ):
        raise ValueError("Planner public projection requires a unique Guide domain")
    try:
        eligible_books = [catalog_by_id[book_id] for book_id in eligible_ids]
    except KeyError as error:
        raise ValueError("Planner Guide domain references an unknown Book") from error
    context["public_book_projection"] = _book_projection(
        eligible_books,
        session.get("revealed_preferences", {}),
    )
    assert_advisor_context(context)
    return context


def with_guide_public_projection(guide_context):
    """Return a Guide-only context augmented with the same public facts."""
    context = deepcopy(guide_context)
    books = context.get("eligible_books", [])
    if not isinstance(books, list):
        raise ValueError("Guide public projection requires eligible Books")
    book_ids = [book.get("book_id") for book in books if isinstance(book, dict)]
    if len(book_ids) != len(books) or len(book_ids) != len(set(book_ids)):
        raise ValueError("Guide public projection requires unique Book IDs")
    context["public_book_projection"] = _book_projection(
        books,
        context.get("revealed_preferences", {}),
    )
    assert_advisor_context(context)
    return context
