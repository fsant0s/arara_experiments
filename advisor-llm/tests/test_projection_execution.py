import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_space import FEATURE_DOMAINS
from advisor.advisor_context import build_advisor_context
from session import (
    _current_queue_order,
    _initial_session_state,
    _book_key,
    _send_reformulated_request,
    run_advisor_decision,
    run_recommender_round,
    run_user_decisions,
)
from user import User


def make_user(preferences=None, revealed=None):
    latent = {
        feature: values[0]
        for feature, values in FEATURE_DOMAINS.items()
    }
    latent.update(preferences or {})
    result = User(latent)
    result.start_session(revealed or {})
    return result


def make_book(book_id, title, feature_values=None):
    features = {
        feature: values[0]
        for feature, values in FEATURE_DOMAINS.items()
    }
    features.update(feature_values or {})
    return {
        "book_id": book_id,
        "title": title,
        "author": "Author",
        "features": features,
        "advisor_constraint_violations": [],
    }


def make_exposure(book_id, rank, *, seen=False, exposure_id=None,
                  request_id="Q01", visible_features=None):
    return {
        "exposure_id": exposure_id or f"E{rank:02d}",
        "book_id": book_id,
        "recommender_id": "R1",
        "rank": rank,
        "request_id": request_id,
        "active": True,
        "seen": seen,
        "visible_features": dict(visible_features or {}),
        "violated_constraints": [],
    }


def guide_feature_ids_from_context(context):
    card = next(
        card for card in context["action_cards"]
        if card["action"] == "GUIDED_REVIEW"
    )
    return {
        book_id: domain[0]
        for book_id, domain in card["parameters"]["guide_feature_ids"][
            "domains_by_book"
        ].items()
        if domain
    }


class ProjectionExecutionTests(unittest.TestCase):
    def test_b1_reexposed_processed_guide_book_precedes_remaining_queue(self):
        """B1.1/B1.2: Query Cards disclose reexposure-driven reordering.

        A prior Guide can still have an unprocessed Book B01 while its first
        Book B04 was already processed.  A Query that reexposes B04 makes that
        fresh exposure eligible again, and the existing Guide order places it
        before B01.  The Card must expose that this can change the next Book.
        """
        pace = FEATURE_DOMAINS["pace"][0]
        processed_book = make_book("B04", "Processed", {"pace": pace})
        remaining_book = make_book("B01", "Remaining", {"pace": pace})
        user = make_user()
        state = _initial_session_state("Original query", {}, user)
        # Pace becomes public after Q0, so it is a valid finite Query key.
        user.reveal_preference("pace", pace)
        user.update_book_evidence("B04", {"pace": pace})
        state.update({
            "initiative": "ADVISOR",
            "books": [processed_book, remaining_book],
            "exposures": [
                make_exposure("B04", 1, seen=True, visible_features={"pace": pace}),
                make_exposure("B01", 2, visible_features={"pace": pace}),
            ],
            "guided_review_order": ["B04", "B01"],
            "recommender_round": 1,
            "current_request_id": "Q01",
            "current_request_query": "Original query",
            "semantic_book_memory": {
                _book_key(processed_book): "B04",
                _book_key(remaining_book): "B01",
            },
            "next_semantic_book_id": 5,
        })
        observed = []

        def query_policy(**kwargs):
            observed.append(kwargs["advisor_context"])
            return {
                "action": "QUERY_REFORMULATION",
                "feature_id": "pace",
                "guide_order": [],
            }

        query_result = {
            "query": "Original query, preferably fast-paced",
            "query_key": f"PREFERENCE:pace={pace}",
            "query_history": ["Original query", "Original query, preferably fast-paced"],
            "accepted": True,
            "redundant": False,
            "user_turns": 0,
            "interaction_effort_units": 1,
        }
        with patch("session.run_query_reformulation", return_value=query_result):
            run_advisor_decision(
                state,
                user,
                "RECOMMENDER_RESPONSE",
                advisor_policy=query_policy,
                print_fn=lambda _: None,
            )

        query_card = next(
            card for card in observed[0]["action_cards"]
            if card["action"] == "QUERY_REFORMULATION"
        )
        self.assertEqual(
            query_card["consequence_projection"]["queue_after"][
                "next_book_after_query"
            ],
            "may_change_if_reexposures_or_candidates_return",
        )
        self.assertEqual(
            query_card["consequence_projection"]["queue_after"][
                "reexposed_books"
            ],
            "may_reenter_active_guide_order",
        )
        certain_effects = query_card["prediction_boundary"]["certain_effects"]
        self.assertTrue(any(
            "reexposed Book may reenter an active Guide order" in effect
            for effect in certain_effects
        ))

        state["initiative"] = "USER"
        _send_reformulated_request(state)
        reexposed_processed_book = {
            **processed_book,
            "exposures": [make_exposure(
                "B04", 1, request_id="Q02", exposure_id="E03",
                visible_features={"pace": pace},
            )],
        }
        new_book = {
            **make_book("B05", "New", {"pace": pace}),
            "exposures": [make_exposure(
                "B05", 2, request_id="Q02", exposure_id="E04",
            )],
        }
        with (
            patch("session.run_recommenders", return_value=[{
                "recommender_id": "R1", "model": "test", "response": "Candidates",
            }]),
            patch("session.extract_recommendation_batch", return_value={
                "books": [reexposed_processed_book, new_book],
            }),
            patch("session._profile_books", side_effect=lambda books, *args, **kwargs: books),
        ):
            run_recommender_round(state, user)

        context_after_query = build_advisor_context(state, user)
        self.assertEqual(
            context_after_query["session"]["current_process_queue"][:2],
            ["B04", "B01"],
        )
        self.assertNotEqual(
            context_after_query["session"]["current_process_queue"][0],
            query_card["consequence_projection"]["queue_before"][0],
        )

    def test_query_without_guide_merges_high_rank_candidate_before_existing_queue(self):
        pace = FEATURE_DOMAINS["pace"][0]
        existing_book = make_book("B01", "Existing", {"pace": pace})
        user = make_user()
        state = _initial_session_state("Original query", {}, user)
        user.reveal_preference("pace", pace)
        state.update({
            "initiative": "ADVISOR",
            "books": [existing_book],
            "exposures": [make_exposure("B01", 2, visible_features={"pace": pace})],
            "guided_review_order": None,
            "recommender_round": 1,
            "current_request_id": "Q01",
            "current_request_query": "Original query",
            "semantic_book_memory": {_book_key(existing_book): "B01"},
            "next_semantic_book_id": 2,
        })
        observed = []

        def query_policy(**kwargs):
            observed.append(kwargs["advisor_context"])
            return {
                "action": "QUERY_REFORMULATION",
                "feature_id": "pace",
                "guide_order": [],
            }

        query_result = {
            "query": "Original query, preferably fast-paced",
            "query_key": f"PREFERENCE:pace={pace}",
            "query_history": ["Original query", "Original query, preferably fast-paced"],
            "accepted": True,
            "redundant": False,
            "user_turns": 0,
            "interaction_effort_units": 1,
        }
        with patch("session.run_query_reformulation", return_value=query_result):
            run_advisor_decision(
                state,
                user,
                "RECOMMENDER_RESPONSE",
                advisor_policy=query_policy,
                print_fn=lambda _: None,
            )

        query_card = next(
            card for card in observed[0]["action_cards"]
            if card["action"] == "QUERY_REFORMULATION"
        )
        self.assertEqual(query_card["consequence_projection"]["queue_after"], {
            "existing_queue": "preserved",
            "new_candidates": "merged_by_ranking_if_returned",
            "next_book_after_query": "may_change_if_candidates_return",
        })

        state["initiative"] = "USER"
        _send_reformulated_request(state)
        high_rank_book = {
            **make_book("B02", "High rank", {"pace": pace}),
            "exposures": [make_exposure(
                "B02", 1, request_id="Q02", exposure_id="E03",
                visible_features={"pace": pace},
            )],
        }
        with (
            patch("session.run_recommenders", return_value=[{
                "recommender_id": "R1", "model": "test", "response": "Candidate",
            }]),
            patch("session.extract_recommendation_batch", return_value={
                "books": [high_rank_book],
            }),
            patch("session._profile_books", side_effect=lambda books, *args, **kwargs: books),
        ):
            run_recommender_round(state, user)

        self.assertEqual(_current_queue_order(state), ["B02", "B01"])

    def test_guide_projection_matches_event_and_order_persists_until_process(self):
        books = [
            make_book("B01", "A", {"pace": "slow"}),
            make_book("B02", "B", {"pace": "fast"}),
            make_book("B03", "Already seen", {"pace": "moderate"}),
        ]
        exposures = [
            make_exposure("B01", 1),
            make_exposure("B02", 2),
            make_exposure("B03", 3, seen=True),
        ]
        user = make_user(revealed={"pace": ["fast"]})
        state = _initial_session_state("A book", {}, user)
        state.update({
            "initiative": "ADVISOR",
            "books": books,
            "exposures": exposures,
            "guided_review_order": ["B01", "B03", "B02"],
            "recommender_round": 1,
            "current_request_id": "Q01",
            "current_request_query": "A book",
        })
        observed = []

        def guide_policy(**kwargs):
            observed.append(kwargs["advisor_context"])
            return {
                "action": "GUIDED_REVIEW",
                "feature_id": "",
                "guide_order": ["B02", "B01"],
                "guide_feature_ids": guide_feature_ids_from_context(
                    kwargs["advisor_context"]
                ),
            }

        run_advisor_decision(
            state,
            user,
            "RECOMMENDER_RESPONSE",
            advisor_policy=guide_policy,
            print_fn=lambda _: None,
        )
        card = next(
            card for card in observed[0]["action_cards"]
            if card["action"] == "GUIDED_REVIEW"
        )
        projection = card["consequence_projection"]
        self.assertEqual(observed[0]["session"]["guide_order_domain"], [
            "B01", "B02",
        ])
        self.assertEqual(set(projection["feature_domains_by_book"]), {
            "B01", "B02",
        })
        self.assertIn(
            "does not itself grant processing permission",
            " ".join(card["prediction_boundary"]["certain_effects"]),
        )

        completed = next(
            event["data"] for event in state["evaluation_events"]
            if event["type"] == "ADVISOR_ACTION_COMPLETED"
        )
        actual_new_features = {
            item["book_id"]: sorted(item["new_canonical_disclosures"])
            for item in completed["revealed_book_facts"]
        }
        self.assertEqual(
            {
                book_id: [feature_id]
                for book_id, feature_id in
                completed["guide_feature_ids"].items()
            },
            actual_new_features,
        )
        self.assertEqual(completed["guide_order"], ["B02", "B01"])
        self.assertEqual(completed["queue_order_after"], ["B02", "B01"])
        self.assertEqual(completed["next_book_after"], "B02")
        diagnostic = completed["guide_first_book_diagnostic"]
        self.assertEqual(diagnostic["before"]["book_id"], "B01")
        self.assertEqual(diagnostic["after"]["book_id"], "B02")
        self.assertEqual(
            diagnostic["before"]["diagnostic_match_count"], 0,
        )
        self.assertEqual(
            diagnostic["after"]["diagnostic_match_count"], 1,
        )
        self.assertTrue(diagnostic["next_book_changed"])
        self.assertIsNone(diagnostic["next_book_processed_after_guide"])
        self.assertTrue(diagnostic["diagnostic_only"])
        self.assertNotIn("perceived_utility", str(diagnostic))
        self.assertFalse(any(
            event["type"] == "EXPOSURE_PROCESSED"
            for event in state["evaluation_events"]
        ))

        state = run_user_decisions(state, user, advisor_enabled=False)
        application = next(
            event["data"] for event in state["evaluation_events"]
            if event["type"] == "GUIDED_REVIEW_ORDER_APPLIED"
        )
        self.assertEqual(application["ordered_book_ids"], ["B02", "B01"])
        self.assertEqual(application["first_processed_book_id"], "B02")
        completed_after_process = next(
            event["data"] for event in state["evaluation_events"]
            if event["type"] == "ADVISOR_ACTION_COMPLETED"
        )
        self.assertTrue(
            completed_after_process["guide_first_book_diagnostic"][
                "next_book_processed_after_guide"
            ]
        )

    def test_guide_projection_uses_incorporated_evidence_and_reference_semantics(self):
        slow, fast = (
            FEATURE_DOMAINS["pace"][0],
            FEATURE_DOMAINS["pace"][-1],
        )
        books = [
            make_book("B01", "Conflicted", {"pace": slow}),
            make_book("B02", "Only presented", {"pace": fast}),
        ]
        exposures = [
            make_exposure(
                "B01",
                1,
                seen=True,
                exposure_id="E01",
                visible_features={"pace": slow},
            ),
            make_exposure(
                "B01",
                2,
                seen=True,
                exposure_id="E02",
                visible_features={"pace": fast},
            ),
            make_exposure("B01", 3, exposure_id="E03"),
            make_exposure(
                "B02",
                4,
                exposure_id="E04",
                visible_features={"pace": fast},
            ),
        ]
        user = make_user(revealed={"pace": [slow]})
        user.update_book_evidence("B01", {"pace": slow})
        user.update_book_evidence("B01", {"pace": fast})
        self.assertEqual(
            user.book_states["B01"]["visible_features"],
            {"pace": "unresolved"},
        )
        state = _initial_session_state("A book", {}, user)
        state.update({
            "initiative": "ADVISOR",
            "books": books,
            "exposures": exposures,
            "recommender_round": 1,
            "current_request_id": "Q01",
            "current_request_query": "A book",
        })
        observed = []

        def guide_policy(**kwargs):
            if not observed:
                self.assertEqual(
                    user.book_states["B01"]["visible_features"],
                    {"pace": "unresolved"},
                )
                self.assertNotIn("B02", user.book_states)
            observed.append(kwargs["advisor_context"])
            return {
                "action": "GUIDED_REVIEW",
                "feature_id": "",
                "guide_order": ["B01", "B02"],
                "guide_feature_ids": guide_feature_ids_from_context(
                    kwargs["advisor_context"]
                ),
            }

        run_advisor_decision(
            state,
            user,
            "RECOMMENDER_RESPONSE",
            advisor_policy=guide_policy,
            print_fn=lambda _: None,
        )

        catalog = {
            book["book_id"]: book
            for book in observed[0]["advisor_catalog"]
        }
        self.assertEqual(
            [
                exposure["recommender_feature_claims"]
                for exposure in catalog["B01"]["exposures"]
            ],
            [{"pace": slow}, {"pace": fast}, {}],
        )
        self.assertEqual(
            [exposure["processed"] for exposure in catalog["B01"]["exposures"]],
            [True, True, False],
        )
        self.assertEqual(
            catalog["B01"]["user_incorporated_evidence"],
            {"pace": "unresolved"},
        )
        self.assertEqual(catalog["B01"]["advisor_reference_corrections"], {})
        self.assertEqual(
            catalog["B02"]["exposures"][0]["recommender_feature_claims"],
            {"pace": fast},
        )
        self.assertFalse(catalog["B02"]["exposures"][0]["processed"])
        self.assertEqual(catalog["B02"]["user_incorporated_evidence"], {})

        projection = next(
            card["consequence_projection"]
            for card in observed[0]["action_cards"]
            if card["action"] == "GUIDED_REVIEW"
        )
        self.assertEqual(
            projection["feature_domains_by_book"],
            {"B01": list(FEATURE_DOMAINS), "B02": list(FEATURE_DOMAINS)},
        )
        completed = next(
            event["data"] for event in state["evaluation_events"]
            if event["type"] == "ADVISOR_ACTION_COMPLETED"
        )
        self.assertEqual(
            {
                disclosure["book_id"]: disclosure["new_canonical_disclosures"]
                for disclosure in completed["revealed_book_facts"]
            },
            {"B01": {"pace": slow}, "B02": {"pace": fast}},
        )

        state["initiative"] = "ADVISOR"
        run_advisor_decision(
            state,
            user,
            "RECOMMENDER_RESPONSE",
            advisor_policy=guide_policy,
            print_fn=lambda _: None,
        )
        repeated_projection = next(
            card["consequence_projection"]
            for card in observed[1]["action_cards"]
            if card["action"] == "GUIDED_REVIEW"
        )
        self.assertEqual(
            repeated_projection["feature_domains_by_book"],
            {
                "B01": [feature for feature in FEATURE_DOMAINS if feature != "pace"],
                "B02": [feature for feature in FEATURE_DOMAINS if feature != "pace"],
            },
        )
        completed_guides = [
            event["data"] for event in state["evaluation_events"]
            if event["type"] == "ADVISOR_ACTION_COMPLETED"
            and event["data"]["action"] == "GUIDED_REVIEW"
        ]
        self.assertEqual(
            [
                disclosure["new_canonical_disclosures"]
                for disclosure in completed_guides[-1]["revealed_book_facts"]
            ],
            [
                {"characterization": books[0]["features"]["characterization"]},
                {"characterization": books[1]["features"]["characterization"]},
            ],
        )
        repeated_catalog = {
            book["book_id"]: book
            for book in observed[1]["advisor_catalog"]
        }
        self.assertEqual(
            repeated_catalog["B01"]["advisor_reference_corrections"],
            {},
        )
        self.assertEqual(
            repeated_catalog["B02"]["advisor_reference_corrections"],
            {},
        )

    def test_preference_projection_covers_each_possible_answer_and_actual_reply(self):
        pace_values = list(FEATURE_DOMAINS["pace"])
        books = [
            make_book(f"B{index:02d}", f"Book {index}", {"pace": value})
            for index, value in enumerate(pace_values, start=1)
        ]
        exposures = [
            make_exposure(book["book_id"], index)
            for index, book in enumerate(books, start=1)
        ]
        expected_by_answer = {
            value: [book["book_id"] for book in books
                    if book["features"]["pace"] == value]
            for value in pace_values
        }

        for answer in pace_values:
            with self.subTest(answer=answer):
                user = make_user(preferences={"pace": answer})
                state = _initial_session_state("A book", {}, user)
                state.update({
                    "initiative": "ADVISOR",
                    "books": books,
                    "exposures": exposures,
                    "recommender_round": 1,
                    "current_request_id": "Q01",
                    "current_request_query": "A book",
                })
                observed = []

                def preference_policy(**kwargs):
                    observed.append(kwargs["advisor_context"])
                    return {
                        "action": "PREFERENCE_ELICITATION",
                        "feature_id": "pace",
                        "guide_order": [],
                    }

                run_advisor_decision(
                    state,
                    user,
                    "RECOMMENDER_RESPONSE",
                    advisor_policy=preference_policy,
                    print_fn=lambda _: None,
                )
                card = next(
                    card for card in observed[0]["action_cards"]
                    if card["action"] == "PREFERENCE_ELICITATION"
                )
                projection = card["consequence_projection"]
                groups = projection["response_groups_by_feature"]["pace"]
                actual_group = groups["matching_book_ids_by_answer"].get(
                    answer, [],
                )
                self.assertEqual(actual_group, expected_by_answer[answer])

                completed = next(
                    event["data"] for event in state["evaluation_events"]
                    if event["type"] == "ADVISOR_ACTION_COMPLETED"
                )
                self.assertEqual(completed["result"]["answer"], answer)
                self.assertEqual(
                    completed["queue_order_before"],
                    completed["queue_order_after"],
                )
                self.assertEqual(completed["interaction_effort_units"], 1)
                self.assertEqual(user.book_states, {})
                self.assertNotIn(
                    "EVIDENCE_VERSION_ADVANCED",
                    [event["type"] for event in state["evaluation_events"]],
                )

    def test_query_projection_matches_repeated_and_new_candidate_events(self):
        pace = FEATURE_DOMAINS["pace"][0]
        existing_book = make_book("B01", "Existing", {"pace": pace})
        existing_exposure = make_exposure(
            "B01", 1, visible_features={"pace": pace},
        )
        user = make_user()
        state = _initial_session_state("Original query", {}, user)
        # The finite Query is eligible only because pace became public after
        # Q0; a Q0-explicit pace preference is already incorporated.
        user.reveal_preference("pace", pace)
        user.update_book_evidence("B01", {"pace": pace})
        state.update({
            "initiative": "ADVISOR",
            "books": [existing_book],
            "exposures": [existing_exposure],
            "guided_review_order": ["B01"],
            "recommender_round": 1,
            "current_request_id": "Q01",
            "current_request_query": "Original query",
            "semantic_book_memory": {_book_key(existing_book): "B01"},
            "next_semantic_book_id": 2,
        })
        observed = []

        def query_policy(**kwargs):
            observed.append(kwargs["advisor_context"])
            return {
                "action": "QUERY_REFORMULATION",
                "feature_id": "pace",
                "guide_order": [],
            }

        query_result = {
            "query": "Original query, preferably fast-paced",
            "query_key": f"PREFERENCE:pace={pace}",
            "query_history": ["Original query", "Original query, preferably fast-paced"],
            "accepted": True,
            "redundant": False,
            "user_turns": 0,
            "interaction_effort_units": 1,
        }
        with patch("session.run_query_reformulation", return_value=query_result):
            run_advisor_decision(
                state,
                user,
                "RECOMMENDER_RESPONSE",
                advisor_policy=query_policy,
                print_fn=lambda _: None,
            )
        projection = next(
            card["consequence_projection"]
            for card in observed[0]["action_cards"]
            if card["action"] == "QUERY_REFORMULATION"
        )
        self.assertEqual(projection["queue_ref"], "session.current_process_queue")
        self.assertEqual(projection["existing_queue_after"], "preserved")
        self.assertEqual(projection["queue_after"], {
            "existing_queue": "preserved",
            "new_candidates": "appended_after_active_guide_order_if_returned",
            "reexposed_books": "may_reenter_active_guide_order",
            "next_book_after_query": "may_change_if_reexposures_or_candidates_return",
        })
        completed = next(
            event["data"] for event in state["evaluation_events"]
            if event["type"] == "ADVISOR_ACTION_COMPLETED"
        )
        self.assertEqual(completed["queue_order_before"], ["B01"])
        self.assertEqual(completed["queue_order_after"], ["B01"])
        self.assertEqual(
            state["initiative"], "USER_SEND_REFORMULATED_REQUEST",
        )

        state["initiative"] = "USER"
        _send_reformulated_request(state)
        duplicate_book = {
            **existing_book,
            "exposures": [make_exposure(
                "B01", 1, request_id="Q02", exposure_id="E02",
                visible_features={"pace": pace},
            )],
        }
        new_book = {
            **make_book("B02", "New candidate", {"pace": pace}),
            "exposures": [make_exposure(
                "B02", 2, request_id="Q02", exposure_id="E03",
            )],
        }
        with (
            patch("session.run_recommenders", return_value=[{
                "recommender_id": "R1", "model": "test", "response": "Two candidates",
            }]),
            patch("session.extract_recommendation_batch", return_value={
                "books": [duplicate_book, new_book],
            }),
            patch("session._profile_books", side_effect=lambda books, *args, **kwargs: books),
        ):
            run_recommender_round(state, user)

        continuity = next(
            event["data"] for event in state["evaluation_events"]
            if event["type"] == "REFORMULATION_CONTINUITY"
        )
        self.assertEqual(
            continuity["repeated_book_ids_without_effective_evidence"], ["B01"],
        )
        self.assertEqual(continuity["new_catalog_book_ids"], ["B02"])
        self.assertEqual(state["guided_review_order"], ["B01", "B02"])
        integrated = next(
            event["data"] for event in reversed(state["evaluation_events"])
            if event["type"] == "RECOMMENDER_ROUND_INTEGRATED"
        )
        self.assertEqual(
            [exposure["book_id"] for exposure in integrated["exposures"]],
            ["B01", "B01", "B02"],
        )


if __name__ == "__main__":
    unittest.main()
