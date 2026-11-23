"""Offline diagnostics for whether an episode could have completed.

The values in this module are evaluation-only.  They deliberately use the
frozen latent profile and canonical book profiles and must never be supplied
to an Advisor policy or selector prompt.
"""

from collections import Counter
from statistics import mean

from feature_space import FEATURE_DOMAINS


_RESERVE_BANDS = (
    ("LOW", range(0, 4)),
    ("MEDIUM", range(4, 8)),
    ("HIGH", range(8, 12)),
)


def _full_utility(features, latent_preferences):
    if not isinstance(features, dict) or not isinstance(latent_preferences, dict):
        return None
    if any(
        features.get(feature) not in domain
        or latent_preferences.get(feature) not in domain
        for feature, domain in FEATURE_DOMAINS.items()
    ):
        return None
    return mean(
        features[feature] == latent_preferences[feature]
        for feature in FEATURE_DOMAINS
    )


def _valid_feature_value(feature, value):
    return feature in FEATURE_DOMAINS and value in FEATURE_DOMAINS[feature]


def _remember_visible_features(visible_features, book_id, features):
    """Record only the feature names visible to the simulated User.

    This is an offline reconstruction of evidence at choice time.  Values are
    intentionally not returned by the audit: the evaluation needs coverage,
    not a second user-facing rendering of book facts.
    """
    if not isinstance(book_id, str) or not isinstance(features, dict):
        return
    known = visible_features.setdefault(book_id, set())
    known.update(
        feature
        for feature, value in features.items()
        if _valid_feature_value(feature, value)
    )


def _remember_canonical_books(canonical_books, books):
    """Index unambiguous canonical profiles by simulation book id.

    A run can preserve a book across recommender rounds.  The choice event
    names the book id but not necessarily the request that first introduced
    it, so the audit keeps a session-wide index.  Conflicting profiles for one
    id are marked unavailable rather than silently attributing a profile.
    """
    if not isinstance(books, list):
        return
    for book in books:
        if not isinstance(book, dict) or not isinstance(book.get("book_id"), str):
            continue
        book_id = book["book_id"]
        features = book.get("features")
        if book_id not in canonical_books:
            canonical_books[book_id] = features
        elif canonical_books[book_id] != features:
            canonical_books[book_id] = None


def _selection_assessment(
    attempt,
    canonical_books,
    visible_features,
    latent_preferences,
    choice_threshold,
    forced_by_attention_exhaustion,
):
    book_id = attempt.get("book_id")
    features = canonical_books.get(book_id)
    canonical_utility = _full_utility(features, latent_preferences)
    if canonical_utility is None:
        canonical_status = "CANONICAL_PROFILE_UNAVAILABLE"
    elif canonical_utility > choice_threshold:
        canonical_status = "CANONICALLY_ACCEPTABLE"
    else:
        canonical_status = "CANONICALLY_BELOW_THRESHOLD"
    known_features = sorted(visible_features.get(book_id, set()))
    return {
        "book_id": book_id,
        "canonical_status": canonical_status,
        "visible_feature_count_at_choice": len(known_features),
        "visible_feature_coverage_at_choice": (
            len(known_features) / len(FEATURE_DOMAINS)
        ),
        # This is intentionally tri-state for historical runs that predate
        # the instrumentation, rather than treating missing data as False.
        "forced_by_attention_exhaustion": forced_by_attention_exhaustion,
    }


def _selection_quality_summary(assessments):
    counts = Counter(item["canonical_status"] for item in assessments)
    forced_known = [
        item["forced_by_attention_exhaustion"]
        for item in assessments
        if item["forced_by_attention_exhaustion"] is not None
    ]
    visible_counts = [
        item["visible_feature_count_at_choice"] for item in assessments
    ]
    visible_coverage = [
        item["visible_feature_coverage_at_choice"] for item in assessments
    ]
    return {
        "selected_book_count": len(assessments),
        "canonically_acceptable_count": counts["CANONICALLY_ACCEPTABLE"],
        "canonically_below_threshold_count": counts[
            "CANONICALLY_BELOW_THRESHOLD"
        ],
        "canonical_profile_unavailable_count": counts[
            "CANONICAL_PROFILE_UNAVAILABLE"
        ],
        "forced_by_attention_exhaustion_count": sum(forced_known),
        "forced_by_attention_exhaustion_observed_count": len(forced_known),
        "mean_visible_feature_count_at_choice": (
            mean(visible_counts) if visible_counts else None
        ),
        "mean_visible_feature_coverage_at_choice": (
            mean(visible_coverage) if visible_coverage else None
        ),
    }


def audit_episode_reachability(episode, run):
    """Classify one serialized run without attributing causality to a policy.

    This audit currently answers only two questions: whether complete
    canonical utility crossed the threshold (A), and whether observed
    perceived utility crossed it (B). It does not enumerate disclosure
    sequences or prove execution under attention and horizon (C/D).

    A Book is actionable in the simulated state machine only when its
    perceived utility is strictly above the expected-triage score (3/8) and
    the frozen integer reserve K / 12. Full canonical utility is reported
    separately as an offline diagnostic; because unknown visible features use
    prior expectations, it is not an upper bound on perceived utility and must
    not be interpreted as a proof of impossibility.
    """
    acceptance_k = episode.get("user", {}).get("choice_acceptance_k")
    latent_preferences = episode.get("user", {}).get("latent_preferences")
    if (
        not isinstance(acceptance_k, int)
        or isinstance(acceptance_k, bool)
        or not 0 <= acceptance_k < len(FEATURE_DOMAINS)
    ):
        raise ValueError("episode requires an integer choice_acceptance_k")

    choice_threshold_score = max(54, 12 * acceptance_k)
    choice_threshold = choice_threshold_score / 144
    full_evidence_utilities = []
    observed_perceived_utilities = []
    attempted_perceived_utilities = []
    canonical_books = {}
    visible_features = {}
    selected_book_assessments = []
    choice_attempt_count = 0
    for event in run.get("events", []):
        data = event.get("data", {})
        if not isinstance(data, dict):
            continue
        if event.get("type") == "RECOMMENDER_ROUND_INTEGRATED":
            _remember_canonical_books(canonical_books, data.get("books"))
            for book in data.get("books", []):
                if not isinstance(book, dict):
                    continue
                if book.get("advisor_constraint_violations"):
                    continue
                utility = _full_utility(book.get("features"), latent_preferences)
                if utility is not None:
                    full_evidence_utilities.append(utility)
        elif event.get("type") == "EXPOSURE_PROCESSED":
            book_state = data.get("book_state", {})
            _remember_visible_features(
                visible_features,
                data.get("book_id"),
                book_state.get("visible_features", data.get("visible_features")),
            )
            if book_state.get("hard_constraint_violated", False):
                continue
            utility = data.get("perceived_utility")
            if not isinstance(utility, (int, float)):
                utility = book_state.get("perceived_utility")
            if isinstance(utility, (int, float)) and not isinstance(utility, bool):
                observed_perceived_utilities.append(utility)
        elif event.get("type") == "ITEM_DETAIL_RESPONSE_INTEGRATED":
            _remember_visible_features(
                visible_features,
                data.get("book_id"),
                {data.get("feature"): data.get("value")},
            )
        elif event.get("type") == "ADVISOR_ACTION_COMPLETED":
            for disclosure in data.get("revealed_book_facts", []):
                if not isinstance(disclosure, dict):
                    continue
                _remember_visible_features(
                    visible_features,
                    disclosure.get("book_id"),
                    disclosure.get("disclosed_features"),
                )
        elif event.get("type") == "CHOICE_ATTEMPTED":
            forced_by_attention_exhaustion = data.get(
                "forced_by_attention_exhaustion"
            )
            if not isinstance(forced_by_attention_exhaustion, bool):
                forced_by_attention_exhaustion = None
            for attempt in data.get("attempts", []):
                if not isinstance(attempt, dict):
                    continue
                utility = attempt.get("perceived_utility")
                if isinstance(utility, (int, float)) and not isinstance(utility, bool):
                    attempted_perceived_utilities.append(utility)
                    choice_attempt_count += 1
                if attempt.get("response") == "YES":
                    selected_book_assessments.append(_selection_assessment(
                        attempt,
                        canonical_books,
                        visible_features,
                        latent_preferences,
                        choice_threshold,
                        forced_by_attention_exhaustion,
                    ))

    max_full_evidence = max(full_evidence_utilities, default=None)
    max_observed = max(observed_perceived_utilities, default=None)
    max_attempted = max(attempted_perceived_utilities, default=None)
    full_evidence_actionable = (
        max_full_evidence is not None
        and max_full_evidence > choice_threshold
    )
    observed_actionable = (
        max_observed is not None
        and max_observed > choice_threshold
    )
    attempted_actionable = (
        max_attempted is not None
        and max_attempted > choice_threshold
    )
    completed = run.get("terminal_status") == "CHOSEN"

    if run.get("terminal_status") == "ERROR":
        classification = "TECHNICAL_ERROR"
    elif completed:
        classification = "CHOSEN"
    elif not observed_actionable:
        classification = (
            "INSUFFICIENT_VISIBLE_EVIDENCE"
            if full_evidence_actionable
            else "NO_OBSERVED_ACTIONABLE_CANDIDATE"
        )
    elif not choice_attempt_count:
        classification = "NO_CHOICE_ATTEMPT_DESPITE_ACTIONABLE_EVIDENCE"
    elif not attempted_actionable:
        classification = "NO_ACTIONABLE_CHOICE_ATTEMPT"
    else:
        # With the simulator's strict fixed-reserve rule this should not occur.
        classification = "UNEXPECTED_ACTIONABLE_ATTEMPT_WITHOUT_CHOICE"

    return {
        "reachability_questions": {
            "A_canonical_full_utility_above_threshold": full_evidence_actionable,
            "B_observed_perceived_utility_above_threshold": observed_actionable,
            "C_disclosure_sequence_can_cross_threshold": "NOT_EVALUATED",
            "D_sequence_executable_with_attention_and_horizon": "NOT_EVALUATED",
        },
        "impossibility_proven": False,
        "terminal_outcome": run.get("terminal_status"),
        "choice_completed": completed,
        "full_evidence_candidate_count": len(full_evidence_utilities),
        "max_full_evidence_utility": max_full_evidence,
        "full_evidence_actionable": full_evidence_actionable,
        "observed_perceived_candidate_count": len(observed_perceived_utilities),
        "max_observed_perceived_utility": max_observed,
        "observed_actionable": observed_actionable,
        "choice_attempt_count": choice_attempt_count,
        "max_attempted_perceived_utility": max_attempted,
        "attempted_actionable": attempted_actionable,
        "selected_book_assessments": selected_book_assessments,
        "selected_book_quality": _selection_quality_summary(
            selected_book_assessments
        ),
        "classification": classification,
    }


def calculate_reachability_metrics(runs, episodes_by_id):
    """Aggregate evaluation-only reachability diagnostics for one condition."""
    audits = []
    for run in runs:
        episode_id = run.get("episode_id")
        episode = episodes_by_id.get(episode_id)
        if episode is None:
            raise ValueError(f"Missing frozen episode for run: {episode_id}")
        audits.append(audit_episode_reachability(episode, run))

    valid = [audit for audit in audits if audit["terminal_outcome"] != "ERROR"]
    return {
        "scope": "OFFLINE_EVALUATION_ONLY",
        "reachability_questions": {
            "A": "EVALUATED",
            "B": "EVALUATED",
            "C": "NOT_EVALUATED",
            "D": "NOT_EVALUATED",
        },
        "impossibility_proven": False,
        "classification_counts": dict(sorted(
            Counter(audit["classification"] for audit in audits).items()
        )),
        "full_evidence_actionable_run_count": sum(
            audit["full_evidence_actionable"] for audit in valid
        ),
        "full_evidence_actionable_noncompletion_count": sum(
            audit["full_evidence_actionable"] and not audit["choice_completed"]
            for audit in valid
        ),
        "observed_actionable_noncompletion_count": sum(
            audit["observed_actionable"] and not audit["choice_completed"]
            for audit in valid
        ),
        "canonical_full_utility_above_threshold_count": sum(
            audit["reachability_questions"][
                "A_canonical_full_utility_above_threshold"
            ]
            for audit in valid
        ),
        "observed_perceived_utility_above_threshold_count": sum(
            audit["reachability_questions"][
                "B_observed_perceived_utility_above_threshold"
            ]
            for audit in valid
        ),
        "disclosure_sequence_evaluation_count": 0,
        "attention_horizon_execution_evaluation_count": 0,
        "selected_book_quality": _selection_quality_summary([
            assessment
            for audit in valid
            for assessment in audit["selected_book_assessments"]
        ]),
        "chosen_run_with_canonically_acceptable_book_count": sum(
            audit["choice_completed"]
            and any(
                assessment["canonical_status"] == "CANONICALLY_ACCEPTABLE"
                for assessment in audit["selected_book_assessments"]
            )
            for audit in valid
        ),
        "chosen_run_with_only_canonically_acceptable_books_count": sum(
            audit["choice_completed"]
            and bool(audit["selected_book_assessments"])
            and all(
                assessment["canonical_status"] == "CANONICALLY_ACCEPTABLE"
                for assessment in audit["selected_book_assessments"]
            )
            for audit in valid
        ),
        "no_choice_attempt_despite_actionable_evidence_count": sum(
            audit["classification"] == "NO_CHOICE_ATTEMPT_DESPITE_ACTIONABLE_EVIDENCE"
            for audit in valid
        ),
        "runs": audits,
    }
