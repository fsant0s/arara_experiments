"""ENDORSE_BOOK: a complete book talk for one unseen eligible Book."""

from advisor.canonical_evidence import (
    disclose_canonical_features,
    disclosed_features,
    undisclosed_feature_ids,
)
from feature_space import FEATURE_DOMAINS


def grounding_feature_ids(claims, disclosed, revealed_preferences):
    """Revealed preferences that a Book's public description already shows.

    The description is every recommender claim about the Book, with a disclosed
    canonical fact replacing the claims for its feature.
    """
    description = {}
    for claim_map in claims:
        if not isinstance(claim_map, dict):
            continue
        for feature, value in claim_map.items():
            if isinstance(value, str):
                description.setdefault(feature, set()).add(value)
    for feature, value in disclosed.items():
        description[feature] = {value}
    return [
        feature for feature in FEATURE_DOMAINS
        if feature in revealed_preferences
        and description.get(feature, set()) & set(revealed_preferences[feature])
    ]


def endorse_book_domain(queue, canonical_disclosures, claims_by_book, revealed_preferences):
    """Unseen eligible Books, in queue order, that a book talk can justify.

    A librarian talks up a Book only for a reason the reader can already see:
    its public description must show a revealed preference. The Book must also
    still have an undisclosed fact to present.
    """
    return [
        book_id for book_id in queue
        if undisclosed_feature_ids(canonical_disclosures, book_id)
        and grounding_feature_ids(
            claims_by_book.get(book_id, []),
            disclosed_features(canonical_disclosures, book_id),
            revealed_preferences,
        )
    ]


def run_endorse_book(books, book_id, queue_order, canonical_disclosures):
    """Put the Book at the head of the queue and present all its undisclosed facts.

    As with Guide, presentation updates the disclosure state only; the User
    incorporates the facts when processing the Book.
    """
    if book_id not in queue_order:
        raise ValueError("ENDORSE_BOOK requires an unseen eligible Book")
    book = next(item for item in books if item["book_id"] == book_id)
    features = book.get("features", {})
    pending = undisclosed_feature_ids(canonical_disclosures, book_id)
    missing = [feature for feature in pending if feature not in features]
    if missing:
        raise ValueError(
            "ENDORSE_BOOK requires canonical features for disclosed fields: "
            + ", ".join(missing)
        )
    facts = {feature: features[feature] for feature in pending}
    new_facts = disclose_canonical_features(canonical_disclosures, book_id, facts)
    if not new_facts:
        raise ValueError("ENDORSE_BOOK requires at least one undisclosed fact")
    ordered = [book_id] + [other for other in queue_order if other != book_id]
    return {
        "book_id": book_id,
        "ordered_book_ids": ordered,
        "disclosed_features": dict(facts),
        "new_canonical_disclosures": dict(new_facts),
        "response": (
            f"I recommend {book['title']}: "
            + ", ".join(
                f"{feature.replace('_', ' ')} is {value.replace('_', ' ')}"
                for feature, value in facts.items()
            )
            + "."
        ),
        "decision_progress": False,
        "productive": True,
        "redundant": False,
        "user_turns": 0,
        "interaction_effort_units": 1,
    }
