"""Apply a policy-selected order to the active review queue."""

from advisor.canonical_evidence import (
    disclose_canonical_features,
    undisclosed_feature_ids,
)
from user.policy import exposure_order


def active_guide_book_ids(books, exposures):
    """Return the structurally eligible Guide domain in canonical queue order."""
    books_by_id = {book["book_id"]: book for book in books}
    first_exposure = {}
    for exposure in exposures:
        book = books_by_id.get(exposure.get("book_id"))
        if (
            book is None
            or book.get("advisor_constraint_violations")
            or not exposure.get("active", False)
            or exposure.get("seen", False)
        ):
            continue
        book_id = book["book_id"]
        first_exposure[book_id] = min(
            first_exposure.get(book_id, exposure_order(exposure)),
            exposure_order(exposure),
        )
    return [
        book_id
        for book_id, _ in sorted(
            first_exposure.items(),
            key=lambda item: (item[1], item[0]),
        )
    ]


def _disclosed_book_features(book, feature_ids):
    features = book.get("features", {})
    missing = [feature for feature in feature_ids if feature not in features]
    if missing:
        raise ValueError(
            "GUIDED_REVIEW requires canonical features for disclosed fields: "
            + ", ".join(missing)
        )
    return {feature: features[feature] for feature in feature_ids}


def run_guided_review(
    books,
    user,
    exposures,
    guide_order,
    guide_feature_ids=None,
    previous_order=None,
    canonical_disclosures=None,
):
    """Apply an order and record canonical facts disclosed to the User.

    Guide presentation updates Δ(Book), never the User's incorporated
    evidence. Incorporation occurs only when that Book is processed.
    """
    if canonical_disclosures is None:
        canonical_disclosures = {}
    eligible_book_ids = active_guide_book_ids(books, exposures)
    if (
        not isinstance(guide_order, list)
        or len(guide_order) != len(eligible_book_ids)
        or len(set(guide_order)) != len(guide_order)
        or set(guide_order) != set(eligible_book_ids)
    ):
        raise ValueError(
            "GUIDED_REVIEW requires guide_order to be a duplicate-free "
            "permutation of active Books"
        )
    books_by_id = {book["book_id"]: book for book in books}
    if not isinstance(guide_feature_ids, dict):
        raise ValueError("GUIDED_REVIEW requires guide_feature_ids by Book")
    expected_feature_book_ids = {
        book_id
        for book_id in eligible_book_ids
        if undisclosed_feature_ids(canonical_disclosures, book_id)
    }
    if set(guide_feature_ids) != expected_feature_book_ids:
        raise ValueError(
            "GUIDED_REVIEW requires one undisclosed feature for every "
            "eligible Book with a non-empty disclosure domain"
        )
    for book_id, feature_id in guide_feature_ids.items():
        if feature_id not in undisclosed_feature_ids(
            canonical_disclosures, book_id
        ):
            raise ValueError(
                "GUIDED_REVIEW feature must belong to the Book disclosure "
                f"domain: {book_id}.{feature_id!r}"
            )
    # Validate every fact before mutating Δ. A malformed canonical profile must
    # never leave a partially applied Guide in the episode state.
    selected_facts = {
        book_id: _disclosed_book_features(
            books_by_id[book_id], (feature_id,)
        )
        for book_id, feature_id in guide_feature_ids.items()
    }

    disclosures = []
    response_lines = ["Guided review order:"]
    new_disclosure_book_ids = []

    for index, book_id in enumerate(guide_order, start=1):
        book = books_by_id[book_id]
        feature_id = guide_feature_ids.get(book_id)
        disclosed_features = selected_facts.get(book_id, {})
        new_disclosures = disclose_canonical_features(
            canonical_disclosures,
            book_id,
            disclosed_features,
        )
        if new_disclosures:
            new_disclosure_book_ids.append(book_id)
        disclosures.append({
            "book_id": book_id,
            "title": book["title"],
            "feature_id": feature_id,
            "disclosed_features": disclosed_features,
            "new_canonical_disclosures": new_disclosures,
            "user_incorporated_evidence": dict(
                user.book_states.get(book_id, {}).get("visible_features", {})
            ),
        })
        facts = ", ".join(
            f"{feature}={value}"
            for feature, value in disclosed_features.items()
        )
        response_lines.append(
            f"{index}. {book['title']}"
            + (f": {facts}." if facts else ".")
        )

    if previous_order is None:
        queue_order_before = list(eligible_book_ids)
    else:
        eligible_set = set(eligible_book_ids)
        queue_order_before = [
            book_id for book_id in previous_order
            if book_id in eligible_set
        ] + [
            book_id for book_id in eligible_book_ids
            if book_id not in previous_order
        ]
    previous_next_book_id = (
        queue_order_before[0] if queue_order_before else None
    )
    next_book_id = guide_order[0] if guide_order else None
    disclosure_progress = bool(new_disclosure_book_ids)
    evidence_progress = False
    queue_progress = queue_order_before != list(guide_order)
    next_book_progress = previous_next_book_id != next_book_id
    status_progress = False
    first_orientation = previous_order is None
    cosmetic = not any(
        (
            disclosure_progress,
            queue_progress,
            next_book_progress,
            status_progress,
            first_orientation,
        )
    )
    productive = any(
        (disclosure_progress, next_book_progress, status_progress, first_orientation)
    )

    return {
        "ordered_book_ids": list(guide_order),
        "guide_feature_ids": dict(guide_feature_ids),
        "queue_order_before": queue_order_before,
        "previous_next_book_id": previous_next_book_id,
        "next_book_id": next_book_id,
        "disclosures": disclosures,
        "new_canonical_disclosure_book_ids": new_disclosure_book_ids,
        "response": "\n".join(response_lines),
        "evidence_progress": evidence_progress,
        "disclosure_progress": disclosure_progress,
        "queue_progress": queue_progress,
        "next_book_progress": next_book_progress,
        "status_progress": status_progress,
        "first_orientation": first_orientation,
        "cosmetic": cosmetic,
        # Guide does not itself incorporate evidence or reset a prior choice.
        "decision_progress": False,
        "productive": productive,
        "redundant": cosmetic,
        "evidence_redundant": not evidence_progress,
        "queue_redundant": not queue_progress,
        "user_turns": 0,
        "interaction_effort_units": 1,
    }
