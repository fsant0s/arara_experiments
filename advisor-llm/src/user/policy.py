from config import user_behavior_parameters
from recommender_identity import exposure_order as canonical_exposure_order
from .user import FEATURE_COUNT


def answer_preference(
    user,
    feature,
    available_values,
    print_fn=print,
):
    resolution = user.preference_resolution(feature)
    selected = user.latent_preferences[feature]
    previous_answer = user.revealed_preferences.get(feature)
    user.reveal_preference(feature, selected)

    if user.debug:
        print_fn("\nLATENT PREFERENCE RESOLUTION")
        print_fn(f"user_id: {user.user_id}")
        print_fn(f"seed: {resolution['seed']}")
        print_fn(f"feature: {feature}")
        print_fn(f"source: {resolution['source']}")
        print_fn(f"active values: {list(available_values)}")
        for book in resolution["historical_books"]:
            print_fn(
                f"historical book: {book['title']} | "
                f"{feature}={book['value']}"
            )
        if resolution["counts"]:
            print_fn(f"historical counts: {resolution['counts']}")
        if resolution["probabilities"]:
            print_fn(f"probabilities: {resolution['probabilities']}")
        print_fn(f"sampled value: {selected}")
        print_fn(f"preference_was_new: {previous_answer != (selected,)}")
        print_fn(f"revealed: {feature}={selected}")

    return {
        "selected_value": selected,
        "preference_was_new": previous_answer != (selected,),
    }


def exposure_order(exposure):
    return canonical_exposure_order(exposure)


def active_shortlist(user, exposures):
    active_book_ids = {
        exposure["book_id"]
        for exposure in exposures
        if exposure["active"]
    }
    return [
        book_id
        for book_id, book_state in user.book_states.items()
        if book_state["status"] == "SHORTLISTED"
        and book_id in active_book_ids
    ]


def ordered_shortlist(user, exposures):
    first_exposure = {}
    for exposure in sorted(exposures, key=exposure_order):
        if exposure["active"] and exposure["book_id"] not in first_exposure:
            first_exposure[exposure["book_id"]] = exposure_order(exposure)
    return sorted(
        active_shortlist(user, exposures),
        key=lambda book_id: (
            -user.book_states[book_id]["perceived_utility"],
            first_exposure[book_id],
        ),
    )


def choice_utility_bounds(user, book_id):
    """Return the decision interval implied by currently visible book facts.

    Known features contribute their exact match outcome. Every unknown or
    unresolved feature can still be either a match or a mismatch, so its
    contribution ranges from zero to one. The interval is private User state:
    it is used only for User decisions and offline evaluation.
    """
    book_state = user.book_states.get(book_id)
    if book_state is None:
        raise ValueError(f"Unknown Book for choice bounds: {book_id}")
    scores = user.architecture_a_scores(
        book_state.get("visible_features", {})
    )
    lower_score = scores["S_L"]
    upper_score = scores["S_U"]
    return {
        "matches": lower_score // FEATURE_COUNT,
        "unknown_count": (upper_score - lower_score) // FEATURE_COUNT,
        "lower_score": lower_score,
        "upper_score": upper_score,
        "expected_score": scores["S_E"],
        "unknown_features": list(scores["uncertain_feature_ids"]),
    }


def _choice_status(lower_score, upper_score, acceptance_k):
    if lower_score > FEATURE_COUNT * acceptance_k:
        return "ROBUST_ACCEPT"
    if upper_score <= FEATURE_COUNT * acceptance_k:
        return "ROBUST_REJECT"
    return "UNCERTAIN"


def _evidence_status(user, book_id, acceptance_k):
    bounds = choice_utility_bounds(user, book_id)
    status = _choice_status(
        bounds["lower_score"],
        bounds["upper_score"],
        acceptance_k,
    )
    return {"status": status, **bounds}


def _choice_evidence_status(user, book_id):
    return _evidence_status(
        user,
        book_id,
        user.choice_acceptance_k,
    )


def item_detail_request(books, book_id):
    """Create a generic User request; the Advisor policy chooses its feature."""
    book = next(
        (
            candidate
            for candidate in books
            if candidate["book_id"] == book_id
        ),
        None,
    )
    if book is None:
        raise ValueError(f"Unknown Book: {book_id}")

    author = book.get("author") or "Unknown author"
    return {
        "action": "ITEM_DETAIL_REQUEST",
        "book_id": book_id,
        "title": book["title"],
        "author": author,
        "recipient": "ADVISOR",
        "question": f"Could you tell me more about {book['title']} by {author}?",
        "progress": None,
        "user_steps": 1,
        "interaction_effort_units": 0,
    }


def reveal_preferences_from_effective_evidence(user, evidence):
    """Reveal preferences only for newly incorporated exact feature values.

    The same rule is used by PROCESS, CHOOSE opening, and ITEM_DETAIL.  A
    conflicting value is represented as ``unresolved`` and cannot reveal a
    preference.
    """
    return user.articulate_evidence(evidence)


def processing_decision_state(user, exposures, behavior_parameters=None):
    active_book_ids = sorted({
        exposure["book_id"]
        for exposure in exposures
        if exposure.get("active", True)
    })
    active_book_statuses = {
        book_id: user.book_states.get(
            book_id,
            {"status": "UNPROCESSED"},
        )["status"]
        for book_id in active_book_ids
    }
    active_book_status_counts = {
        status: sum(
            1
            for current_status in active_book_statuses.values()
            if current_status == status
        )
        for status in sorted(set(active_book_statuses.values()))
    }
    unprocessed_book_ids = sorted({
        exposure["book_id"]
        for exposure in exposures
        if exposure.get("active", True)
        and not exposure.get("seen", False)
        and active_book_statuses[exposure["book_id"]] == "UNPROCESSED"
    })
    processed_book_ids = [
        book_id
        for book_id, status in active_book_statuses.items()
        if status != "UNPROCESSED"
    ]
    unprocessed_book_count = len(unprocessed_book_ids)
    return {
        "active_book_ids": active_book_ids,
        "active_book_status_counts": active_book_status_counts,
        "processed_book_ids": processed_book_ids,
        "processed_book_count": len(processed_book_ids),
        "unprocessed_book_ids": unprocessed_book_ids,
        "unprocessed_book_count": unprocessed_book_count,
    }


def decide_process(
    user,
    exposures,
    rng,
    search_willingness=1.0,
    behavior_parameters=None,
):
    state = processing_decision_state(user, exposures, behavior_parameters)
    if not any(
        exposure["active"] and not exposure["seen"]
        for exposure in exposures
    ):
        raise ValueError("PROCESS requires an active unseen Exposure")
    if not 0.0 <= search_willingness <= 1.0:
        raise ValueError("search_willingness must be between zero and one")

    # A positive disposition guarantees the first observation of a block.
    probability = 1.0 if search_willingness > 0.0 else 0.0
    deterministic = True
    draw = None
    process_selected = search_willingness > 0.0
    return {
        **state,
        "search_willingness": search_willingness,
        "modeled_fatigue": 1 - search_willingness,
        "probability": probability,
        "draw": draw,
        "response": "YES" if process_selected else "NO",
        "deterministic": deterministic,
    }


def process(
    user,
    books,
    exposures,
    search_willingness,
    behavior_parameters=None,
    preferred_book_ids=None,
    canonical_disclosures=None,
):
    user_behavior_parameters(behavior_parameters)
    if search_willingness <= 0.0:
        raise ValueError("PROCESS requires positive search_willingness")
    preferred_book_ids = list(preferred_book_ids or [])
    canonical_disclosures = canonical_disclosures or {}
    preferred_order = {
        book_id: index for index, book_id in enumerate(preferred_book_ids)
    }
    eligible = sorted(
        (
            exposure
            for exposure in exposures
            if exposure["active"] and not exposure["seen"]
        ),
        key=lambda exposure: (
            preferred_order.get(exposure["book_id"], len(preferred_order)),
            exposure_order(exposure),
        ),
    )
    if not eligible:
        raise ValueError("PROCESS requires an active unseen Exposure")

    books_by_id = {book["book_id"]: book for book in books}
    exposure = eligible[0]
    exposure["seen"] = True
    book_id = exposure["book_id"]
    if book_id not in books_by_id:
        raise ValueError(f"Unknown Book for Exposure: {book_id}")
    previous_book_state = user.book_states.get(book_id, {})
    previous_hard_constraint = previous_book_state.get(
        "hard_constraint_violated", False
    )
    previous_status = previous_book_state.get("status", "UNPROCESSED")
    previous_visible_features = dict(
        previous_book_state.get("visible_features", {})
    )
    recommender_claims = dict(exposure.get("visible_features", {}))
    disclosed_features = dict(canonical_disclosures.get(book_id, {}))
    user.update_book_evidence(
        book_id,
        recommender_claims,
        hard_constraint_violated=(
            True if exposure.get("violated_constraints") else None
        ),
        reference=False,
        reevaluate=False,
        articulate=False,
    )
    user.update_book_evidence(
        book_id,
        disclosed_features,
        reference=True,
        reevaluate=False,
        articulate=False,
    )
    current_book_state = user.book_states[book_id]
    new_evidence = {
        feature: value
        for feature, value in current_book_state["visible_features"].items()
        if previous_visible_features.get(feature) != value
    }
    hard_constraint_changed = (
        previous_hard_constraint
        != user.book_states[book_id]["hard_constraint_violated"]
    )
    first_book_processing = previous_status == "UNPROCESSED"
    revealed_by_exposure = reveal_preferences_from_effective_evidence(
        user,
        new_evidence,
    )
    # PROCESS feedback articulates an effective feature before triage.  This
    # order is material: the same observation must influence the current
    # Book's expected score, not only a later decision.
    if first_book_processing or new_evidence or hard_constraint_changed:
        user.evaluate_book(book_id)
    cognitive_processing = (
        first_book_processing or bool(new_evidence) or hard_constraint_changed
    )
    book = books_by_id[book_id]
    book_state = user.book_states[book_id]
    processed_exposure = {
        "exposure_id": exposure["exposure_id"],
        "book_id": book_id,
        "title": book["title"],
        "author": book["author"],
        "recommender_id": exposure["recommender_id"],
        "rank": exposure["rank"],
        "recommender_feature_claims": dict(
            exposure.get("visible_features", {})
        ),
        "canonical_disclosed_features": disclosed_features,
        "violated_constraints": list(exposure.get("violated_constraints", [])),
        "new_visible_evidence": new_evidence,
        "perceived_utility": book_state["perceived_utility"],
        "hard_constraint_violated": book_state["hard_constraint_violated"],
        "status": book_state["status"],
        "first_book_evaluation": first_book_processing,
        "newly_revealed_preferences": revealed_by_exposure,
        "cognitive_processing": cognitive_processing,
        "cognitive_units": 1 if cognitive_processing else 0,
    }

    return {
        "action": "PROCESS",
        "processed_exposures": [processed_exposure],
        "processed_exposure_ids": [exposure["exposure_id"]],
        "processed_book_ids": [book_id] if first_book_processing else [],
        "new_evidence_book_ids": [book_id] if new_evidence or hard_constraint_changed else [],
        "newly_revealed_preferences": revealed_by_exposure,
        "progress": bool(first_book_processing or new_evidence or revealed_by_exposure),
        "cognitive_processing": cognitive_processing,
        "cognitive_units": 1 if cognitive_processing else 0,
        "search_willingness": search_willingness,
        "modeled_fatigue": 1 - search_willingness,
        "continue_decisions": [],
        "user_steps": 1,
    }


def decide_continue_processing(user, exposures, rng, search_willingness):
    if not any(
        exposure["active"] and not exposure["seen"]
        for exposure in exposures
    ):
        return None
    if search_willingness <= 0.0:
        return {
            "action": "PROCESS_CONTINUATION",
            "search_willingness": search_willingness,
            "modeled_fatigue": 1 - search_willingness,
            "probability": 0.0,
            "continuation_draw": None,
            "response": "NO",
            "deterministic": True,
        }
    draw = rng.random()
    return {
        "action": "PROCESS_CONTINUATION",
        "search_willingness": search_willingness,
        "modeled_fatigue": 1 - search_willingness,
        "probability": search_willingness,
        "continuation_draw": draw,
        "response": "YES" if draw < search_willingness else "NO",
        "deterministic": False,
    }


def attempt_choose(
    user,
    exposures,
    terminal=True,
    only_book_id=None,
    force_uncertain_decision=False,
    forced_decision_reason="ATTENTION_EXHAUSTION",
):
    if forced_decision_reason not in {
        "ATTENTION_EXHAUSTION",
        "NO_CHANNEL",
        "UNANSWERED",
    }:
        raise ValueError("Unknown forced choice decision reason")
    shortlist = set(active_shortlist(user, exposures))
    if not shortlist:
        raise ValueError("ATTEMPT_CHOOSE requires an active shortlisted Book")
    if only_book_id is not None:
        if only_book_id not in shortlist:
            raise ValueError("ATTEMPT_CHOOSE Book must be actively shortlisted")
        book_ids = [only_book_id]
    else:
        book_ids = ordered_shortlist(user, exposures)
    attempts = []
    chosen_book_ids = []

    for book_id in book_ids:
        utility = user.book_states[book_id]["perceived_utility"]
        utility_score = user.perceived_utility_score(
            user.book_states[book_id]["visible_features"]
        )
        choice_state = _choice_evidence_status(user, book_id)
        if choice_state["status"] == "ROBUST_ACCEPT":
            chosen = True
            response = "YES"
            choice_state["status"] = "ROBUST"
        elif choice_state["status"] == "ROBUST_REJECT":
            chosen = False
            response = "NO"
            user.set_choice_rejection(book_id)
            choice_state["status"] = "ROBUST"
        elif force_uncertain_decision:
            chosen = utility_score > FEATURE_COUNT * user.choice_acceptance_k
            response = "YES" if chosen else "NO"
            forced_status = (
                "W0"
                if forced_decision_reason == "ATTENTION_EXHAUSTION"
                else (
                    "NO_CHANNEL"
                    if forced_decision_reason == "NO_CHANNEL"
                    else "UNANSWERED"
                )
            )
            choice_state["status"] = f"FORCED_{forced_status}"
            if not chosen:
                user.set_choice_rejection(book_id, forced=True)
        else:
            chosen = False
            response = "UNCERTAIN"
        attempts.append({
            "book_id": book_id,
            "perceived_utility": utility,
            "perceived_utility_score": utility_score,
            "acceptance_k": user.choice_acceptance_k,
            "choice_evidence_status": choice_state["status"],
            "forced_decision_reason": (
                forced_decision_reason
                if choice_state["status"].startswith("FORCED_")
                else None
            ),
            "response": response,
        })
        if chosen:
            chosen_book_ids.append(book_id)

    for book_id in chosen_book_ids:
        user.book_states[book_id]["status"] = "CHOSEN"

    return {
        "action": "ATTEMPT_CHOOSE",
        "choice_acceptance_k": user.choice_acceptance_k,
        "attempts": attempts,
        "chosen_book_ids": chosen_book_ids,
        "response": "YES" if chosen_book_ids else "NO",
        "progress": bool(chosen_book_ids),
        "terminal_status": "CHOSEN" if terminal and chosen_book_ids else None,
        "user_steps": 1,
    }


def stuck_decision(
    user,
    exposures,
    user_steps,
    unproductive_steps,
    rng,
    advisor_available=True,
    abandonment_reason=None,
    behavior_parameters=None,
):
    behavior = user_behavior_parameters(behavior_parameters)
    if not advisor_available:
        return {
            "action": "ABANDON",
            "terminal_status": "ABANDONED",
            "abandonment_reason": abandonment_reason,
            "user_steps": 0,
        }

    shortlist = active_shortlist(user, exposures)
    quality = max(
        (
            user.book_states[book_id]["perceived_utility"]
            for book_id in shortlist
        ),
        default=0.0,
    )
    difficulty = 1 - quality
    probability = min(
        1.0,
        behavior["abandonment_scale"]
        * (unproductive_steps / behavior["abandonment_reference_steps"])
        * difficulty,
    )
    draw = rng.random()
    abandon = draw < probability

    return {
        "action": "ABANDON" if abandon else "ASK_ADVISOR",
        "quality": quality,
        "difficulty": difficulty,
        "probability": probability,
        "abandonment_draw": draw,
        "terminal_status": "ABANDONED" if abandon else None,
        "abandonment_reason": (
            abandonment_reason or "USER_DISENGAGED"
            if abandon
            else None
        ),
        "user_steps": 0 if abandon else 1,
    }


def attention_exhaustion_decision():
    """End the session when the User cannot initiate another observation."""
    return {
        "action": "ABANDON",
        "terminal_status": "ABANDONED",
        "abandonment_reason": "USER_ATTENTION_EXHAUSTED",
        "user_steps": 0,
        "interaction_effort_units": 0,
    }


def question_fatigue_reached(consecutive_questions, behavior_parameters=None):
    limit = user_behavior_parameters(behavior_parameters).get(
        "max_consecutive_preference_questions"
    )
    return limit is not None and consecutive_questions >= limit


def browsing_patience_reached(unproductive_books, behavior_parameters=None):
    limit = user_behavior_parameters(behavior_parameters).get(
        "max_consecutive_unproductive_books"
    )
    return limit is not None and unproductive_books >= limit


def impatience_abandonment_decision(abandonment_reason):
    """End the session when an exploratory impatience limit is reached."""
    return {
        "action": "ABANDON",
        "terminal_status": "ABANDONED",
        "abandonment_reason": abandonment_reason,
        "user_steps": 0,
        "interaction_effort_units": 0,
    }


def next_user_action(
    user,
    exposures,
    user_steps,
    processing_block_active=False,
    processing_opportunity_available=True,
    processing_resume_pending=False,
    choice_sequence_active=False,
    choice_current_book_id=None,
    choice_candidate_book_ids=None,
    choice_failed_pending=False,
    has_reconsiderable_shortlist=None,
    item_detail_sequence_active=False,
    has_pending_item_detail=False,
    search_willingness=1.0,
    behavior_parameters=None,
):
    behavior = user_behavior_parameters(behavior_parameters)
    if not 0.0 <= search_willingness <= 1.0:
        raise ValueError("search_willingness must be between zero and one")
    if user_steps >= behavior["episode_horizon_steps"]:
        return "HORIZON_END"
    choice_candidate_book_ids = list(choice_candidate_book_ids or [])
    if has_reconsiderable_shortlist is None:
        has_reconsiderable_shortlist = bool(active_shortlist(user, exposures))
    # At zero willingness, no new evidence may be requested or incorporated.
    # The only remaining User operation is a forced decision over a shortlist
    # whose currently incorporated evidence already exists.
    if search_willingness == 0.0:
        if (
            choice_current_book_id is not None
            or choice_candidate_book_ids
            or (has_reconsiderable_shortlist and not choice_sequence_active)
        ):
            return "ATTEMPT_CHOOSE"
        return "USER_ATTENTION_EXHAUSTED"
    if item_detail_sequence_active:
        if has_pending_item_detail:
            return "ITEM_DETAIL_REQUEST"
    if choice_failed_pending:
        return "CHOICE_FAILED"
    if choice_sequence_active and (
        choice_current_book_id is not None or choice_candidate_book_ids
    ):
        return "ATTEMPT_CHOOSE"
    if processing_block_active:
        return "PROCESS_CONTINUATION"
    if (
        processing_resume_pending
        and processing_opportunity_available
        and any(
            exposure["active"] and not exposure["seen"]
            for exposure in exposures
        )
    ):
        return "PROCESS"
    if has_reconsiderable_shortlist and not choice_sequence_active:
        return "ATTEMPT_CHOOSE"
    if (
        processing_opportunity_available
        and any(
            exposure["active"] and not exposure["seen"]
            for exposure in exposures
        )
    ):
        return "PROCESS"
    if any(exposure["active"] and not exposure["seen"] for exposure in exposures):
        # Processing stopped by the continuation decision, but unread Books
        # and attention remain.  This is a pause, not a lack of candidates.
        return "USER_PAUSED"
    return "USER_STUCK"
