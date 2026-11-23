import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.advisor_context import (
    _selection_event_for_completion,
    _silence_transition_projection,
    build_advisor_context,
)
from advisor.policy.deterministic_heuristic import select_heuristic_action
from feature_space import FEATURE_DOMAINS
from user import User


class AdvisorContextTests(unittest.TestCase):
    def test_completion_without_explicit_selection_link_has_no_trace_fallback(self):
        events = [
            {
                "event_id": 1,
                "type": "ADVISOR_ACTION_SELECTED",
                "data": {"action": "GUIDED_REVIEW"},
            },
            {
                "event_id": 2,
                "type": "ADVISOR_ACTION_COMPLETED",
                "data": {"action": "GUIDED_REVIEW"},
            },
        ]

        self.assertIsNone(_selection_event_for_completion(events, 1))

    def test_paused_silence_projection_resumes_without_a_stuck_decline(self):
        projection = _silence_transition_projection(
            "USER_REQUEST",
            "USER_PAUSED",
            ["B01"],
        )

        immediate = projection["immediate_transition"]
        self.assertEqual(
            immediate["processing_resume_source"],
            "conditional_on_user_state",
        )
        self.assertFalse(immediate["advisor_declined_state_recorded"])
        self.assertNotIn("same_state_reask", projection)

    def test_choice_failed_context_hides_attention_derived_resumption(self):
        latent = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}
        contexts = []
        for willingness, resume_pending in ((0.0, False), (0.5, True)):
            user = User(latent_preferences=latent, choice_acceptance_k=4)
            user.start_session()
            state = {
                "current_query": "x",
                "query_history": ["x"],
                "query_constraints": {},
                "user_turns": 0,
                "interaction_effort_units": 0,
                "search_willingness": willingness,
                "processing_resume_pending": resume_pending,
                "books": [{
                    "book_id": "B01",
                    "title": "Book",
                    "features": dict(latent),
                }],
                "exposures": [{
                    "book_id": "B01",
                    "recommender_id": "R1",
                    "rank": 1,
                    "active": True,
                    "seen": False,
                    "visible_features": {},
                }],
                "evaluation_events": [],
            }
            contexts.append(build_advisor_context(
                state,
                user,
                trigger_type="USER_REQUEST",
                request_reason="CHOICE_FAILED",
            ))

        self.assertEqual(contexts[0], contexts[1])
        self.assertNotIn(
            "processing_resume_pending",
            contexts[0]["session"]["user_transition"],
        )
        self.assertEqual(
            select_heuristic_action(
                valid_actions=["STAY_SILENT"], advisor_context=contexts[0],
            ),
            select_heuristic_action(
                valid_actions=["STAY_SILENT"], advisor_context=contexts[1],
            ),
        )

    def test_choice_failed_silence_projection_matches_public_transition(self):
        with_unseen = _silence_transition_projection(
            "USER_REQUEST", "CHOICE_FAILED", ["B01"],
        )
        without_unseen = _silence_transition_projection(
            "USER_REQUEST", "CHOICE_FAILED", [],
        )
        self.assertEqual(
            with_unseen["immediate_transition"]["status"], "CONDITIONAL",
        )
        self.assertEqual(
            without_unseen["immediate_transition"]["status"], "ABANDONED",
        )

    def test_context_reports_observed_consequence_of_last_intervention(self):
        user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
        user.start_session()
        state = {
            "current_query": "x", "query_history": ["x"],
            "query_constraints": {}, "user_turns": 0,
            "interaction_effort_units": 0, "books": [], "exposures": [],
            "evaluation_events": [
                {"type": "ADVISOR_ACTION_COMPLETED", "data": {
                    "action": "GUIDED_REVIEW",
                    "guide_order": ["B02", "B01"],
                    "queue_order_before": ["B01", "B02"],
                    "queue_order_after": ["B02", "B01"],
                    "next_book_before": "B01", "next_book_after": "B02",
                    "guide_productivity": {"next_book_progress": True},
                    "revealed_book_facts": [],
                }},
                {"type": "GUIDED_REVIEW_ORDER_APPLIED", "data": {
                    "first_processed_book_id": "B02",
                    "processed_exposure_ids": ["E02"],
                }},
                {"type": "EXPOSURE_PROCESSED", "data": {"book_id": "B02"}},
                {"type": "CHOICE_ATTEMPTED", "data": {
                    "attempts": [{"book_id": "B02", "response": "NO"}],
                }},
            ],
        }

        outcome = build_advisor_context(state, user, [])["session"][
            "planning_facts"
        ]["last_intervention"]

        self.assertEqual(
            outcome["observed_after_action"]["processed_book_ids"], ["B02"]
        )
        self.assertEqual(
            outcome["observed_after_action"]["choice_attempts"],
            [{"book_id": "B02", "response": "NO"}],
        )
        self.assertEqual(
            outcome["observed_after_action"]["guide_order_application"],
            {"first_processed_book_id": "B02", "processed_exposure_count": 1},
        )

    def test_context_links_prediction_to_factual_intervention_outcome(self):
        user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
        user.start_session()
        state = {
            "current_query": "x", "query_history": ["x"],
            "query_constraints": {}, "user_turns": 0,
            "interaction_effort_units": 0, "books": [], "exposures": [],
            "evaluation_events": [
                {"event_id": 10, "type": "ADVISOR_ACTION_SELECTED", "data": {
                    "action": "GUIDED_REVIEW",
                    "policy_decision_context": {"advisor_context": {
                        "action_cards": [{
                            "action": "GUIDED_REVIEW",
                            "consequence_projection": {
                                "feature_domains_by_book": {
                                    "B03": ["mood"],
                                },
                            },
                        }],
                    }},
                }},
                {"event_id": 11, "type": "ADVISOR_ACTION_COMPLETED", "data": {
                    "selection_event_id": 10,
                    "action": "GUIDED_REVIEW",
                    "guide_instance_id": "GUIDE-11",
                    "guide_order": ["B03", "B02", "B01"],
                    "queue_order_before": ["B01", "B02", "B03"],
                    "queue_order_after": ["B03", "B02", "B01"],
                    "next_book_before": "B01", "next_book_after": "B03",
                    "revealed_book_facts": [], "guide_productivity": {},
                }},
                {"event_id": 12, "type": "GUIDED_REVIEW_ORDER_APPLIED", "data": {
                    "guide_instance_id": "GUIDE-11",
                    "first_processed_book_id": "B03",
                    "processed_exposure_ids": ["E03"],
                }},
                {"event_id": 13, "type": "EXPOSURE_PROCESSED", "data": {
                    "book_id": "B03", "new_visible_evidence": {},
                }},
                {"event_id": 14, "type": "CHOICE_ATTEMPTED", "data": {
                    "attempts": [{"book_id": "B03", "response": "NO"}],
                }},
                {"event_id": 15, "type": "USER_PREFERENCES_REVEALED", "data": {
                    "preferences": {"mood": "dark"},
                }},
                {"event_id": 16, "type": "SESSION_ENDED", "data": {
                    "status": "ABANDONED",
                }},
            ],
        }

        record = build_advisor_context(state, user, [])["session"][
            "planning_facts"
        ]["last_intervention"]

        self.assertEqual(record["selection_event_id"], 10)
        self.assertEqual(record["completion_event_id"], 11)
        self.assertTrue(record["intended_effect"]["is_prediction"])
        self.assertEqual(record["intended_effect"]["next_book_after"], "B03")
        self.assertEqual(record["observed_effect"]["next_book_after"], "B03")
        self.assertEqual(
            record["outcome_since_intervention"]["processed_book_ids"],
            ["B03"],
        )
        self.assertEqual(
            record["outcome_since_intervention"]["choice_outcome"],
            "NO_CHOICE_AFTER_ATTEMPT",
        )
        self.assertEqual(
            record["information_new_since"]["revealed_preferences"],
            {"mood": "dark"},
        )
        self.assertEqual(
            record["outcome_since_intervention"]["window_end"],
            "EPISODE_ENDED",
        )
        serialized = json.dumps(record)
        for private_field in (
            "latent_preferences", "choice_acceptance_reserve", "choice_acceptance_k",
            "perceived_utility", "draw", "seed", "search_willingness",
            "attention_budget_origin", "attention_cost_units", "current_query_key",
            "recommender_response_cache", "ledger_scope", "U_min", "U_max",
        ):
            self.assertNotIn(private_field, serialized)

    def test_context_exposes_exact_guide_domain_and_remaining_queue(self):
        user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
        user.start_session()
        features = {
            feature: values[0] for feature, values in FEATURE_DOMAINS.items()
        }
        state = {
            "current_query": "x", "query_history": ["x"],
            "query_constraints": {}, "user_turns": 0,
            "interaction_effort_units": 0,
            "books": [
                {"book_id": "B01", "title": "A", "features": features},
                {"book_id": "B02", "title": "B", "features": features},
            ],
            "exposures": [
                {"book_id": "B01", "recommender_id": "R1", "rank": 1,
                 "active": True, "seen": False, "visible_features": {}},
                {"book_id": "B02", "recommender_id": "R1", "rank": 2,
                 "active": True, "seen": False, "visible_features": {}},
            ],
            "guided_review_order": ["B02", "B01"],
            "evaluation_events": [],
        }

        context = build_advisor_context(state, user, [])

        self.assertEqual(
            context["session"]["guide_order_domain"], ["B01", "B02"]
        )
        self.assertEqual(
            context["session"]["current_process_queue"], ["B02", "B01"]
        )
        guide = context["action_cards"][2]
        self.assertEqual(
            guide["parameters"]["guide_order"]["domain_reference"],
            "session.guide_order_domain",
        )

    def test_context_contains_catalog_and_user_evidence_separately_and_is_stable(self):
        user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
        user.start_session({"pace": ["slow"]})
        user.update_book_evidence("B01", {"pace": "slow"})
        user.evaluate_book("B01")
        state = {
            "current_query": "Recommend a quiet novel.",
            "query_history": ["Recommend a quiet novel."],
            "query_constraints": {"genre": "fiction"},
            "user_turns": 2,
            "interaction_effort_units": 2,
            "books": [{
                "book_id": "B01", "title": "Visible Book", "author": "Author",
                "features": {
                    feature: values[0]
                    for feature, values in FEATURE_DOMAINS.items()
                },
            }],
            "exposures": [{
                "book_id": "B01", "recommender_id": "R1", "rank": 1,
                "request_id": "Q01", "active": True, "seen": True,
                "visible_features": {"pace": "slow"},
            }],
            "evaluation_events": [],
        }
        first = build_advisor_context(state, user, [])
        second = build_advisor_context(state, user, [])

        self.assertEqual(first, second)
        self.assertEqual(
            set(first), {"session", "advisor_catalog", "action_cards"}
        )
        self.assertEqual(first["session"]["current_query"], "Recommend a quiet novel.")
        catalog_book = first["advisor_catalog"][0]
        self.assertEqual(
            catalog_book["user_incorporated_evidence"],
            {"pace": "slow"},
        )
        self.assertEqual(
            catalog_book["exposures"][0]["recommender_feature_claims"],
            {"pace": "slow"},
        )
        self.assertTrue(catalog_book["exposures"][0]["processed"])
        self.assertEqual(catalog_book["advisor_reference_corrections"], {})
        self.assertEqual(
            set(catalog_book["canonical_features"]), set(FEATURE_DOMAINS)
        )
        self.assertIn(
            catalog_book["user_feedback"],
            {"SHORTLISTED", "SET_ASIDE"},
        )
        self.assertNotEqual(
            catalog_book["canonical_features"],
            catalog_book["user_incorporated_evidence"],
        )
        self.assertEqual(
            [card["action"] for card in first["action_cards"]],
            [
                "STAY_SILENT",
                "PREFERENCE_ELICITATION",
                "GUIDED_REVIEW",
                "QUERY_REFORMULATION",
                "ENDORSE_BOOK",
            ],
        )
        preference = first["action_cards"][1]
        self.assertEqual(
            preference["parameters"]["feature_id"]["allowed_values"],
            list(FEATURE_DOMAINS),
        )
        self.assertEqual(
            set(preference["parameters"]["feature_id"]["domains"]),
            set(FEATURE_DOMAINS),
        )
        guide = first["action_cards"][2]
        self.assertEqual(
            guide["parameters"]["guide_order"],
            {
                "must_be_permutation_of_active_book_ids": True,
                "domain_reference": "session.guide_order_domain",
            },
        )
        self.assertEqual(first["session"]["guide_order_domain"], [])
        self.assertEqual(first["session"]["current_process_queue"], [])
        self.assertNotIn("interaction_history", first["session"])
        serialized = json.dumps(first, ensure_ascii=False)
        self.assertNotIn("normalized_entropy", serialized)
        self.assertNotIn("branch_books", serialized)
        self.assertNotIn("ordered_book_ids", serialized)
        json.dumps(first, ensure_ascii=False)

    def test_action_cards_separate_certain_conditional_and_unknown_effects(self):
        user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
        user.start_session({"pace": [FEATURE_DOMAINS["pace"][0]]})
        context = build_advisor_context({
            "current_query": "Recommend a book.",
            "query_history": ["Recommend a book."],
            "query_constraints": {},
            "books": [{
                "book_id": "B01",
                "title": "Example",
                "features": {
                    feature: values[0]
                    for feature, values in FEATURE_DOMAINS.items()
                },
            }],
            "exposures": [{
                "book_id": "B01", "recommender_id": "R1", "rank": 1,
                "active": True, "seen": False, "visible_features": {},
            }],
            "evaluation_events": [],
            "user_turns": 0,
            "interaction_effort_units": 0,
        }, user, [])

        cards = {
            card["action"]: card
            for card in context["action_cards"]
        }
        for action, card in cards.items():
            with self.subTest(action=action):
                boundary = card["prediction_boundary"]
                self.assertEqual(
                    set(boundary),
                    {"certain_effects", "conditional_effects", "unknown_results"},
                )
                self.assertTrue(all(
                    isinstance(boundary[key], list)
                    and all(isinstance(item, str) for item in boundary[key])
                    for key in boundary
                ))

        preference = cards["PREFERENCE_ELICITATION"]["prediction_boundary"]
        self.assertTrue(any("1 interaction effort unit" in item
                            for item in preference["certain_effects"]))
        self.assertTrue(any("answer value" in item
                            for item in preference["unknown_results"]))
        self.assertTrue(any("without revealing a Book fact" in item
                            for item in preference["certain_effects"]))

        guide = cards["GUIDED_REVIEW"]["prediction_boundary"]
        self.assertTrue(any("selected valid order" in item
                            for item in guide["certain_effects"]))
        self.assertTrue(any("may process the first eligible Book" in item
                            for item in guide["conditional_effects"]))
        self.assertTrue(any("Whether the User processes" in item
                            for item in guide["unknown_results"]))

        query = cards["QUERY_REFORMULATION"]
        query_boundary = query["prediction_boundary"]
        self.assertTrue(any("retains existing Books" in item
                            for item in query_boundary["certain_effects"]))
        self.assertTrue(any(
            "reexposed Book may reenter an active Guide order" in item
            for item in query_boundary["certain_effects"]
        ))
        self.assertTrue(any("may add candidates" in item
                            for item in query_boundary["conditional_effects"]))
        self.assertTrue(any("identities, number, or content" in item
                            for item in query_boundary["unknown_results"]))
        self.assertFalse(any("transition" in card for card in cards.values()))

        serialized_cards = json.dumps(cards, sort_keys=True).lower()
        for private_field in (
            "attention_budget", "search_willingness", "choice_acceptance_k",
            "latent_preferences", "perceived_utility", "continuation_draw",
            "abandonment_draw",
        ):
            self.assertNotIn(private_field, serialized_cards)

        silence = cards["STAY_SILENT"]["prediction_boundary"]
        self.assertTrue(any("Preserves the current processing queue" in item
                            for item in silence["certain_effects"]))
        self.assertTrue(any("CHOICE_FAILED with no unseen Books" in item
                            for item in silence["conditional_effects"]))
        self.assertTrue(any("within its horizon" in item
                            for item in preference["conditional_effects"]))
        self.assertTrue(any(
            "Q(feature=exact public preference)" in item
            for item in query_boundary["certain_effects"]
        ))
        self.assertTrue(any(
            "Returns initiative to the User" in item
            for item in query_boundary["certain_effects"]
        ))
        self.assertFalse(any(
            "Automatically sends the request" in item
            for item in query_boundary["certain_effects"]
        ))

    def test_action_consequence_projections_use_only_public_catalog_and_state(self):
        preferences = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        preferences["pace"] = "fast"
        user = User(preferences)
        user.start_session()
        user.reveal_preference("pace", "fast")
        user.update_book_evidence("B01", {"pace": "slow"})
        features = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        books = [
            {"book_id": "B01", "title": "Slow", "features": {
                **features, "pace": "slow",
            }},
            {"book_id": "B02", "title": "Fast", "features": {
                **features, "pace": "fast",
            }},
        ]
        state = {
            "current_query": "Recommend a book.",
            "query_history": ["Recommend a book."],
            "query_constraints": {"genre": "fantasy"},
            "incorporated_query_context": {
                "constraints": {}, "revealed_preferences": {},
            },
            "user_turns": 0,
            "interaction_effort_units": 0,
            "books": books,
            "exposures": [{
                "book_id": book_id, "recommender_id": "R1", "rank": rank,
                "active": True, "seen": False, "visible_features": {},
            } for rank, book_id in enumerate(("B01", "B02"), start=1)],
            "guided_review_order": ["B02", "B01"],
            "evaluation_events": [],
        }

        context = build_advisor_context(
            state,
            user,
            trigger_type="USER_REQUEST",
            request_reason="USER_STUCK",
        )
        cards = {
            card["action"]: card
            for card in context["action_cards"]
        }

        preference_projection = cards["PREFERENCE_ELICITATION"][
            "consequence_projection"
        ]
        self.assertEqual(
            preference_projection["queue_ref"],
            "session.current_process_queue",
        )
        pace_projection = preference_projection[
            "response_groups_by_feature"
        ]["pace"]
        self.assertEqual(
            pace_projection["matching_book_ids_by_answer"],
            {"fast": ["B02"]},
        )
        self.assertEqual(pace_projection["unresolved_book_ids"], [])

        guide_projection = cards["GUIDED_REVIEW"]["consequence_projection"]
        self.assertEqual(
            guide_projection["queue_ref"], "session.current_process_queue",
        )
        self.assertEqual(
            guide_projection["next_book_before_ref"],
            "session.current_process_queue[0]",
        )
        self.assertEqual(
            guide_projection["order_after_parameter"], "guide_order",
        )
        self.assertEqual(
            guide_projection["next_book_after_parameter_index"], 0,
        )
        self.assertEqual(
            guide_projection["feature_domains_by_book"]["B01"],
            list(FEATURE_DOMAINS),
        )
        self.assertEqual(
            guide_projection["feature_domains_by_book"]["B02"],
            list(FEATURE_DOMAINS),
        )
        self.assertNotIn("fast", json.dumps(guide_projection))
        self.assertNotIn("slow", json.dumps(guide_projection))

        query_projection = cards["QUERY_REFORMULATION"][
            "consequence_projection"
        ]
        self.assertEqual(
            query_projection["unincorporated_context_ref"],
            "session.planning_facts.unincorporated_public_context",
        )
        self.assertEqual(
            query_projection["queue_ref"], "session.current_process_queue",
        )
        self.assertEqual(
            query_projection["queue_before"], ["B02", "B01"],
        )
        self.assertEqual(query_projection["existing_queue_after"], "preserved")
        self.assertEqual(
            query_projection["queue_after"], {
                "existing_queue": "preserved",
                "new_candidates": "appended_after_active_guide_order_if_returned",
                "reexposed_books": "may_reenter_active_guide_order",
                "next_book_after_query": "may_change_if_reexposures_or_candidates_return",
            },
        )
        self.assertEqual(preference_projection["user_turns"], 1)
        self.assertTrue(any(
            "Consumes 1 User turn" in item
            for item in cards["PREFERENCE_ELICITATION"]["prediction_boundary"]
            ["certain_effects"]
        ))
        self.assertTrue(query_projection["public_context_available"])
        self.assertEqual(query_projection["costs"], {
            "advisor_action_effort_units": 1,
            "request_send_effort_units": 1,
            "total_effort_units": 2,
        })
        self.assertTrue(
            query_projection["processing_if_candidate_arrives"][
                "requires_candidate_arrival"
            ]
        )
        self.assertEqual(
            query_projection["new_candidates"], {
                "status": "unknown",
                "identities": "unknown",
                "count": "unknown",
                "content": "unknown",
            },
        )
        self.assertEqual(
            query_projection["candidate_addition"],
            {
                "status": "conditional",
                "details": "response details unknown",
            },
        )

        silence_projection = cards["STAY_SILENT"]["consequence_projection"]
        self.assertEqual(
            silence_projection["immediate_transition"]["initiative"], "USER",
        )
        self.assertTrue(
            silence_projection["immediate_transition"][
                "advisor_declined_state_recorded"
            ]
        )
        self.assertEqual(
            silence_projection["same_state_reask"]["result_if_attempted"],
            "ABANDONED",
        )
        self.assertNotIn("queue_before", silence_projection)
        self.assertNotIn("queue_after", silence_projection)

        serialized = json.dumps(context, ensure_ascii=False)
        for private_field in (
            "latent_preferences", "choice_acceptance_reserve", "choice_acceptance_k", "draw", "seed",
            "user_realization_key",
            "search_willingness", "attention_budget_origin", "attention_cost_units",
            "current_query_key", "recommender_response_cache", "ledger_scope",
        ):
            self.assertNotIn(private_field, serialized)
        self.assertNotIn("action_score", serialized)

    def test_private_values_are_rejected_recursively(self):
        user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
        user.start_session()
        state = {
            "current_query": "x", "query_history": ["x"], "query_constraints": {},
            "user_turns": 0, "interaction_effort_units": 0, "books": [],
            "exposures": [], "evaluation_events": [],
        }
        with self.assertRaisesRegex(ValueError, "forbidden private fields"):
            build_advisor_context(
                state, user, [{"nested": {"draw": 0.5}}]
            )

    def test_action_outcomes_are_public_facts_not_an_action_mask(self):
        user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
        user.start_session()
        user.revealed_preferences["pace"] = ("fast",)
        state = {
            "current_query": "Need a fast thriller.",
            "query_history": ["Need a fast thriller."],
            "query_constraints": {},
            "incorporated_query_context": {
                "constraints": {},
                "revealed_preferences": {},
            },
            "user_turns": 0,
            "interaction_effort_units": 0,
            "books": [],
            "exposures": [],
            "evaluation_events": [
                {
                    "type": "ADVISOR_ACTION_COMPLETED",
                    "data": {
                        "action": "GUIDED_REVIEW",
                        "guide_order": ["B02", "B01"],
                        "guide_productivity": {
                            "disclosure_progress": True,
                            "next_book_progress": True,
                        },
                        "productive": True,
                        "result": {
                            "new_canonical_disclosure_book_ids": ["B02"]
                        },
                    },
                },
                {
                    "type": "ADVISOR_ACTION_COMPLETED",
                    "data": {
                        "action": "GUIDED_REVIEW",
                        "guide_order": ["B02", "B01"],
                        "guide_productivity": {
                            "disclosure_progress": False,
                            "next_book_progress": False,
                        },
                        "productive": False,
                        "result": {},
                    },
                },
                {
                    "type": "ADVISOR_ACTION_COMPLETED",
                    "data": {
                        "action": "GUIDED_REVIEW",
                        "guide_order": ["B02", "B01"],
                        "guide_productivity": {
                            "disclosure_progress": False,
                            "next_book_progress": False,
                        },
                        "productive": False,
                        "result": {},
                    },
                },
                {
                    "type": "ADVISOR_ACTION_COMPLETED",
                    "data": {
                        "action": "PREFERENCE_ELICITATION",
                        "feature_id": "pace",
                        "productive": True,
                        "result": {"preference_was_new": True},
                    },
                },
                {
                    "type": "ADVISOR_ACTION_COMPLETED",
                    "data": {
                        "action": "PREFERENCE_ELICITATION",
                        "feature_id": "pace",
                        "productive": False,
                        "result": {"preference_was_new": False},
                    },
                },
                {
                    "type": "ADVISOR_ACTION_COMPLETED",
                    "data": {
                        "action": "QUERY_REFORMULATION",
                        "query_outcome": "NEW",
                        "productive": True,
                        "result": {"accepted": True},
                    },
                },
                {
                    "type": "ADVISOR_ACTION_COMPLETED",
                    "data": {
                        "action": "QUERY_REFORMULATION",
                        "query_outcome": "REDUNDANT",
                        "productive": False,
                        "result": {"accepted": False},
                    },
                },
            ],
        }

        context = build_advisor_context(state, user, [])
        outcomes = context["session"]["action_outcomes"]

        self.assertEqual(set(outcomes), {
            "STAY_SILENT",
            "PREFERENCE_ELICITATION",
            "GUIDED_REVIEW",
            "QUERY_REFORMULATION",
        })
        self.assertEqual(outcomes["GUIDED_REVIEW"], {
            "times_selected": 3,
            "times_with_new_canonical_disclosures": 1,
            "times_queue_changed": 0,
            "times_next_book_changed": 1,
            "times_status_changed": 0,
            "times_first_orientation": 0,
            "times_queue_applied": 0,
            "consecutive_no_progress": 2,
            "last_parameters": {
                "guide_order": ["B02", "B01"],
                "guide_feature_ids": {},
            },
        })
        self.assertEqual(outcomes["PREFERENCE_ELICITATION"]["asked_features"], ["pace"])
        self.assertEqual(
            outcomes["PREFERENCE_ELICITATION"]["repeated_question_count"], 1
        )
        self.assertEqual(outcomes["QUERY_REFORMULATION"]["new_count"], 1)
        self.assertEqual(outcomes["QUERY_REFORMULATION"]["redundant_count"], 1)
        planning_facts = context["session"]["planning_facts"]
        self.assertEqual(
            planning_facts["unincorporated_public_context"],
            {"constraints": {}, "revealed_preferences": {"pace": ["fast"]}},
        )
        self.assertEqual(
            planning_facts["advisor_actions_since_last_processed_book"],
            7,
        )
        self.assertIsNone(planning_facts["last_user_action"])
        self.assertIsNone(planning_facts["last_guided_review_application"])
        self.assertEqual(
            [card["action"] for card in context["action_cards"]],
            [
                "STAY_SILENT",
                "PREFERENCE_ELICITATION",
                "GUIDED_REVIEW",
                "QUERY_REFORMULATION",
                "ENDORSE_BOOK",
            ],
        )
        self.assertNotIn("recommended_action", json.dumps(outcomes))
        self.assertNotIn("latent_preferences", json.dumps(outcomes))

    def test_next_book_progress_resets_guide_no_progress_counter(self):
        user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
        user.start_session()
        state = {
            "current_query": "x", "query_history": ["x"],
            "query_constraints": {}, "user_turns": 0,
            "interaction_effort_units": 0, "books": [], "exposures": [],
            "evaluation_events": [
                {"type": "ADVISOR_ACTION_COMPLETED", "data": {
                    "action": "GUIDED_REVIEW", "guide_order": ["B01"],
                    "guide_productivity": {"next_book_progress": True},
                    "result": {},
                }},
                {"type": "ADVISOR_ACTION_COMPLETED", "data": {
                    "action": "GUIDED_REVIEW", "guide_order": ["B01"],
                    "guide_productivity": {"next_book_progress": False},
                    "result": {},
                }},
            ],
        }

        outcomes = build_advisor_context(state, user, [])["session"][
            "action_outcomes"
        ]["GUIDED_REVIEW"]

        self.assertEqual(outcomes["times_next_book_changed"], 1)
        self.assertEqual(outcomes["consecutive_no_progress"], 1)

    def test_planning_facts_are_public_observations_not_policy_advice(self):
        user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
        user.start_session({"pace": ["fast"]})
        features = {
            feature: values[0] for feature, values in FEATURE_DOMAINS.items()
        }
        state = {
            "current_query": "Recommend a thriller.",
            "query_history": ["Recommend a thriller."],
            "query_constraints": {},
            "incorporated_query_context": {
                "constraints": {}, "revealed_preferences": {},
            },
            "user_turns": 1,
            "interaction_effort_units": 1,
            "books": [{"book_id": "B01", "title": "A", "features": features}],
            "exposures": [{
                "book_id": "B01", "recommender_id": "R1", "rank": 1,
                "active": True, "seen": False, "visible_features": {},
            }],
            "evaluation_events": [
                {"type": "EXPOSURE_PROCESSED", "data": {"book_id": "B01"}},
                {"type": "USER_ACTION_COMPLETED", "data": {"action": "PROCESS"}},
                {"type": "ADVISOR_ACTION_COMPLETED", "data": {
                    "action": "GUIDED_REVIEW", "guide_order": ["B01"],
                    "queue_order_before": ["B01"], "queue_order_after": ["B01"],
                    "revealed_book_facts": [], "guide_productivity": {},
                }},
                {"type": "GUIDED_REVIEW_ORDER_APPLIED", "data": {
                    "ordered_book_ids": ["B01"], "first_processed_book_id": "B01",
                    "processed_exposure_ids": ["E01"], "new_evidence": {},
                }},
            ],
        }

        facts = build_advisor_context(state, user, [])["session"]["planning_facts"]

        self.assertEqual(facts["last_user_action"], "PROCESS")
        self.assertEqual(facts["advisor_actions_since_last_processed_book"], 1)
        self.assertEqual(facts["last_guided_review_application"], {
            "first_processed_book_id": "B01", "processed_exposure_count": 1,
        })
        serialized = json.dumps(facts)
        self.assertNotIn("latent_preferences", serialized)
        self.assertNotIn("perceived_utility", serialized)
        self.assertNotIn("recommended_action", serialized)

    def test_context_keeps_queue_provenance_causal_and_hides_numeric_fatigue(self):
        user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
        user.start_session()
        state = {
            "current_query": "x", "query_history": ["x"],
            "query_constraints": {}, "user_turns": 0,
            "interaction_effort_units": 0, "books": [], "exposures": [],
            "search_willingness": 0.01,
            "evaluation_events": [
                {"type": "ADVISOR_ACTION_COMPLETED", "data": {
                    "action": "GUIDED_REVIEW", "guide_instance_id": "GUIDE-1",
                    "guide_order": ["B01"], "revealed_book_facts": [],
                }},
                {"type": "ADVISOR_ACTION_COMPLETED", "data": {
                    "action": "STAY_SILENT", "guide_order": [],
                    "revealed_book_facts": [],
                }},
                {"type": "GUIDED_REVIEW_ORDER_APPLIED", "data": {
                    "guide_instance_id": "GUIDE-1",
                    "first_processed_book_id": "B01",
                    "processed_exposure_ids": ["E01"],
                }},
            ],
        }

        context = build_advisor_context(state, user, [])
        facts = context["session"]["planning_facts"]
        feasibility = context["session"]["user_transition"][
            "processing_feasibility"
        ]

        self.assertEqual(facts["last_intervention"]["action"], "STAY_SILENT")
        self.assertIsNone(
            facts["last_intervention"]["observed_after_action"][
                "guide_order_application"
            ]
        )
        self.assertNotIn("can_process_now", feasibility)
        self.assertNotIn("has_processing_attention", feasibility)
        serialized = json.dumps(context)
        self.assertNotIn("search_willingness", serialized)

    def test_processing_feasibility_distinguishes_queue_attention_and_query_capacity(self):
        features = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        cases = [
            {
                "name": "empty_queue_with_attention",
                "user_turns": 0,
                "search_willingness": 1.0,
                "has_unseen_books": False,
                "horizon_allows_query_then_processing": True,
            },
            {
                "name": "empty_queue_without_attention",
                "user_turns": 0,
                "search_willingness": 0.01,
                "has_unseen_books": False,
                "horizon_allows_query_then_processing": True,
            },
            {
                "name": "queue_with_exhausted_attention",
                "user_turns": 0,
                "search_willingness": 0.0,
                "has_unseen_books": True,
                "horizon_allows_query_then_processing": True,
            },
            {
                "name": "horizon_without_two_steps",
                "user_turns": 44,
                "search_willingness": 1.0,
                "has_unseen_books": False,
                "horizon_allows_query_then_processing": False,
            },
        ]

        for case in cases:
            with self.subTest(case=case["name"]):
                user = User({
                    feature: values[0]
                    for feature, values in FEATURE_DOMAINS.items()
                })
                user.start_session()
                state = {
                    "current_query": "x",
                    "query_history": ["x"],
                    "query_constraints": {},
                    "user_turns": case["user_turns"],
                    "interaction_effort_units": 0,
                    "search_willingness": case["search_willingness"],
                    "books": ([{
                        "book_id": "B01",
                        "title": "A",
                        "features": features,
                    }] if case["has_unseen_books"] else []),
                    "exposures": ([{
                        "book_id": "B01",
                        "recommender_id": "R1",
                        "rank": 1,
                        "active": True,
                        "seen": False,
                        "visible_features": {},
                    }] if case["has_unseen_books"] else []),
                    "evaluation_events": [],
                }
                context = build_advisor_context(state, user, [])
                feasibility = context["session"]["user_transition"][
                    "processing_feasibility"
                ]
                for field in (
                    "has_unseen_books",
                    "horizon_allows_query_then_processing",
                ):
                    self.assertEqual(
                        feasibility[field],
                        case[field],
                        field,
                    )
                self.assertEqual(
                    feasibility["query_capacity"]["total_effort_units"],
                    2,
                )
                serialized = json.dumps(context)
                self.assertNotIn("search_willingness", serialized)
                self.assertNotIn("attention_cost", serialized)

    def test_query_projection_on_empty_queue_is_conditional_and_non_promissory(self):
        user = User({
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        })
        user.start_session({"pace": [FEATURE_DOMAINS["pace"][0]]})
        user.reveal_preference("mood", FEATURE_DOMAINS["mood"][0])
        state = {
            "current_query": "x",
            "query_history": ["x"],
            "query_constraints": {},
            "incorporated_query_context": {
                "revealed_preferences": {
                    "pace": [FEATURE_DOMAINS["pace"][0]],
                },
            },
            "emitted_query_keys": [
                f"PREFERENCE:pace={FEATURE_DOMAINS['pace'][0]}"
            ],
            "user_turns": 0,
            "interaction_effort_units": 0,
            "search_willingness": 1.0,
            "books": [],
            "exposures": [],
            # A prior Guide can remain recorded even after all of its Books
            # leave the effective queue. A new Query candidate then becomes
            # the next Book; there is no remaining Guide order to preserve.
            "guided_review_order": ["B01"],
            "evaluation_events": [],
        }

        cards = {
            card["action"]: card
            for card in build_advisor_context(state, user, [])[
                "action_cards"
            ]
        }
        projection = cards["QUERY_REFORMULATION"]["consequence_projection"]

        self.assertTrue(projection["public_context_available"])
        self.assertEqual(projection["queue_before"], [])
        self.assertEqual(projection["queue_after"], {
            "existing_queue": "preserved",
            "new_candidates": "merged_by_ranking_if_returned",
            "next_book_after_query": "may_change_if_candidates_return",
        })
        self.assertTrue(
            projection["processing_if_candidate_arrives"]["possible"]
        )
        self.assertEqual(
            projection["new_candidates"]["status"],
            "unknown",
        )
