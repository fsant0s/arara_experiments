import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.action_mask import get_valid_actions
from advisor.actions.guided_review import (
    active_guide_book_ids,
    run_guided_review,
)
from advisor.canonical_evidence import undisclosed_feature_ids
from advisor.advisor_context import build_advisor_context
from feature_space import FEATURE_DOMAINS
from session import (
    _extend_guided_review_order,
    _reconsiderable_shortlist,
    run_advisor_decision,
    run_user_decisions,
)
from user import User, process


def make_user():
    user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
    user.start_session()
    return user


def fixture():
    books = [
        {
            "book_id": book_id,
            "title": title,
            "author": "Author",
            "features": {
                feature: values[0]
                for feature, values in FEATURE_DOMAINS.items()
            },
            "advisor_constraint_violations": [],
        }
        for book_id, title in (("B01", "Default Book"), ("B02", "Visible Book"))
    ]
    exposures = [
        {
            "exposure_id": "E01",
            "book_id": "B01",
            "recommender_id": "R1",
            "rank": 1,
            "active": True,
            "seen": False,
            "visible_features": {"pace": "slow"},
        },
        {
            "exposure_id": "E02",
            "book_id": "B02",
            "recommender_id": "R1",
            "rank": 2,
            "active": True,
            "seen": False,
            "visible_features": {
                feature: values[0]
                for feature, values in FEATURE_DOMAINS.items()
            },
        },
        {
            "exposure_id": "E03",
            "book_id": "B02",
            "recommender_id": "R2",
            "rank": 3,
            "active": True,
            "seen": False,
            "visible_features": {"pace": "fast"},
        },
    ]
    return books, exposures


def factual_guide_fixture():
    base_features = {
        feature: values[0]
        for feature, values in FEATURE_DOMAINS.items()
    }
    books = []
    for book_id, title, pace, mood in (
        ("B01", "A", "slow", "dark"),
        ("B02", "B", "fast", "light"),
        ("B03", "C", "fast", "dark"),
    ):
        books.append({
            "book_id": book_id,
            "title": title,
            "author": "Author",
            "features": {**base_features, "pace": pace, "mood": mood},
            "advisor_constraint_violations": [],
        })
    exposures = [
        {
            "exposure_id": f"E{index:02d}",
            "book_id": book_id,
            "recommender_id": "R1",
            "rank": index,
            "active": True,
            "seen": False,
            "visible_features": {},
        }
        for index, book_id in enumerate(("B01", "B02", "B03"), start=1)
    ]
    return books, exposures


def guide_order_from_context(context):
    book_ids = [
        book["book_id"]
        for book in context["advisor_context"]["advisor_catalog"]
        if not book["hard_constraint_violations"]
        and any(
            exposure["active"] and not exposure["processed"]
            for exposure in book["exposures"]
        )
    ]
    return [*book_ids[1:2], *book_ids[:1], *book_ids[2:]]


def guide_features(books, exposures, disclosures=None):
    disclosures = disclosures or {}
    return {
        book_id: undisclosed_feature_ids(disclosures, book_id)[0]
        for book_id in active_guide_book_ids(books, exposures)
        if undisclosed_feature_ids(disclosures, book_id)
    }


def guide_features_from_context(context):
    for card in context["advisor_context"]["action_cards"]:
        if card["action"] == "GUIDED_REVIEW":
            return {
                book_id: domain[0]
                for book_id, domain in card["parameters"]["guide_feature_ids"][
                    "domains_by_book"
                ].items()
                if domain
            }
    raise AssertionError("Missing GUIDED_REVIEW Action Card")


class GuidedReviewTests(unittest.TestCase):
    def test_reconsiderable_shortlist_uses_the_user_status(self):
        _, exposures = fixture()
        user = make_user()
        user.update_book_evidence("B01", {"pace": "slow"})
        user.book_states["B01"]["status"] = "SHORTLISTED"
        state = {
            "exposures": exposures,
        }

        self.assertEqual(_reconsiderable_shortlist(state, user), ["B01"])
        user.set_choice_rejection("B01")
        self.assertEqual(_reconsiderable_shortlist(state, user), [])

    def test_review_compares_only_the_remaining_queue(self):
        books, exposures = fixture()
        exposures[0]["seen"] = True
        result = run_guided_review(
            books,
            make_user(),
            exposures,
            ["B02"],
            guide_feature_ids=guide_features(books, exposures),
            previous_order=["B01", "B02"],
        )

        self.assertEqual(result["queue_order_before"], ["B02"])
        self.assertFalse(result["queue_progress"])
        self.assertFalse(result["next_book_progress"])

    def test_review_rejects_invalid_order_permutations(self):
        books, exposures = fixture()
        user = make_user()
        for guide_order in (
            ["B01", "B01"],
            ["B01"],
            ["B01", "B99"],
        ):
            with self.subTest(guide_order=guide_order):
                with self.assertRaisesRegex(ValueError, "guide_order"):
                    run_guided_review(
                        books,
                        user,
                        exposures,
                        guide_order=guide_order,
                    )
        self.assertEqual(user.book_states, {})

    def test_invalid_feature_map_is_rejected_before_any_disclosure(self):
        books, exposures = fixture()
        disclosures = {}

        with self.assertRaisesRegex(ValueError, "feature must belong"):
            run_guided_review(
                books,
                make_user(),
                exposures,
                guide_order=["B01", "B02"],
                guide_feature_ids={"B01": "pace", "B02": "not_a_feature"},
                canonical_disclosures=disclosures,
            )

        self.assertEqual(disclosures, {})

    def test_missing_feature_map_entry_is_rejected_before_any_disclosure(self):
        books, exposures = fixture()
        disclosures = {}

        with self.assertRaisesRegex(ValueError, "one undisclosed feature"):
            run_guided_review(
                books,
                make_user(),
                exposures,
                guide_order=["B01", "B02"],
                guide_feature_ids={"B01": "pace"},
                canonical_disclosures=disclosures,
            )

        self.assertEqual(disclosures, {})

    def test_review_discloses_one_policy_selected_canonical_fact_per_book(self):
        books, exposures = factual_guide_fixture()
        preferences = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        preferences.update({"pace": "fast", "mood": "dark"})
        user = User(preferences)
        user.start_session()
        user.reveal_preference("pace", "fast")
        user.reveal_preference("mood", "dark")
        disclosures = {}

        result = run_guided_review(
            books,
            user,
            exposures,
            guide_order=["B03", "B02", "B01"],
            guide_feature_ids={"B03": "pace", "B02": "mood", "B01": "frame"},
            canonical_disclosures=disclosures,
        )

        self.assertEqual(result["ordered_book_ids"], ["B03", "B02", "B01"])
        self.assertNotIn("opens_process_opportunity", result)
        self.assertFalse(result["decision_progress"])
        self.assertFalse(result["evidence_progress"])
        self.assertTrue(result["disclosure_progress"])
        self.assertTrue(result["queue_progress"])
        self.assertTrue(result["next_book_progress"])
        self.assertTrue(result["first_orientation"])
        self.assertFalse(result["cosmetic"])
        self.assertEqual(
            result["new_canonical_disclosure_book_ids"],
            ["B03", "B02", "B01"],
        )
        self.assertEqual(
            result["disclosures"][0]["disclosed_features"],
            {"pace": "fast"},
        )
        self.assertNotIn("B03", user.book_states)
        self.assertEqual(
            disclosures["B03"], {"pace": "fast"}
        )
        self.assertIn("1. C: pace=fast.", result["response"])
        self.assertIn("3. A: frame=realistic.", result["response"])
        self.assertNotIn("latent_preferences", str(result))
        self.assertNotIn("choice_acceptance_reserve", str(result))

        repeated = run_guided_review(
            books,
            user,
            exposures,
            guide_order=["B03", "B02", "B01"],
            guide_feature_ids={"B03": "mood", "B02": "pace", "B01": "mood"},
            previous_order=result["ordered_book_ids"],
            canonical_disclosures=disclosures,
        )

        self.assertFalse(repeated["decision_progress"])
        self.assertFalse(repeated["cosmetic"])
        self.assertTrue(repeated["disclosure_progress"])
        self.assertTrue(repeated["evidence_redundant"])
        self.assertTrue(repeated["queue_redundant"])
        self.assertEqual(repeated["interaction_effort_units"], 1)
        self.assertEqual(
            repeated["new_canonical_disclosure_book_ids"], ["B03", "B02", "B01"]
        )
        self.assertTrue(all(
            disclosure["new_canonical_disclosures"]
            for disclosure in repeated["disclosures"]
        ))

        processed = process(
            user,
            books,
            exposures,
            search_willingness=1.0,
            preferred_book_ids=result["ordered_book_ids"],
            canonical_disclosures=disclosures,
        )
        self.assertEqual(processed["processed_book_ids"][0], "B03")
        self.assertEqual(
            user.book_states["B03"]["visible_features"],
            {"pace": "fast", "mood": "dark"},
        )

    def test_queue_persists_through_silence_and_is_revised_after_new_evidence(self):
        user = make_user()
        user.latent_preferences["pace"] = "fast"
        user.reveal_preference("pace", "fast")
        books = [
            {
                "book_id": book_id,
                "title": title,
                "author": "Author",
                "features": {
                    feature: values[0]
                    for feature, values in FEATURE_DOMAINS.items()
                },
                "advisor_constraint_violations": [],
            }
            for book_id, title in (
                ("B01", "A"), ("B02", "B"), ("B03", "C"),
            )
        ]
        exposures = [
            {
                "exposure_id": exposure_id,
                "book_id": book_id,
                "recommender_id": "R1",
                "rank": rank,
                "active": True,
                "seen": False,
                "visible_features": {"pace": pace},
                "violated_constraints": [],
            }
            for exposure_id, book_id, rank, pace in (
                ("E01", "B01", 1, "slow"),
                ("E02", "B02", 2, "fast"),
                ("E03", "B03", 3, "slow"),
            )
        ]
        state = {
            "status": "RUNNING",
            "initiative": "ADVISOR",
            "books": books,
            "exposures": exposures,
            "query_constraints": {},
            "current_query": "A book request",
            "query_history": ["A book request"],
            "incorporated_query_context": {
                "constraints": {}, "revealed_preferences": {},
            },
            "advisor_state": None,
            "user_turns": 0,
            "progress": [],
            "unproductive_steps": 0,
            "evaluation_events": [],
            "evidence_version": 1,
        }

        def guide(**context):
            book_ids = guide_order_from_context(context)
            if "B05" in book_ids:
                book_ids = ["B05", "B01", "B03", "B04"]
            return {
                "action": "GUIDED_REVIEW",
                "feature_id": "",
                "guide_order": book_ids,
                "guide_feature_ids": guide_features_from_context(context),
            }

        state = run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE", advisor_policy=guide,
        )
        self.assertEqual(state["guided_review_order"], ["B02", "B01", "B03"])

        user.continuation_rng.random = lambda: 1.0
        processed = process(
            user,
            books,
            exposures,
            search_willingness=1.0,
            preferred_book_ids=state["guided_review_order"],
        )
        self.assertEqual(processed["processed_book_ids"], ["B02"])

        user.update_book_evidence("B01", {"pace": "slow"})
        state["evidence_version"] = 2
        state["initiative"] = "ADVISOR"

        def stay_silent(**context):
            self.assertIn("GUIDED_REVIEW", context["valid_actions"])
            return {
                "action": "STAY_SILENT",
                "feature_id": "",
                "guide_order": [],
            }

        state = run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE", advisor_policy=stay_silent,
        )
        self.assertEqual(state["guided_review_order"], ["B02", "B01", "B03"])

        new_books = [
            {
                "book_id": book_id,
                "title": title,
                "author": "Author",
                "features": {
                    feature: values[0]
                    for feature, values in FEATURE_DOMAINS.items()
                },
                "advisor_constraint_violations": [],
            }
            for book_id, title in (("B04", "D"), ("B05", "E"))
        ]
        new_exposures = [
            {
                "exposure_id": exposure_id,
                "book_id": book_id,
                "recommender_id": "R1",
                "rank": rank,
                "active": True,
                "seen": False,
                "visible_features": {"pace": pace},
                "violated_constraints": [],
            }
            for exposure_id, book_id, rank, pace in (
                ("E04", "B04", 4, "slow"),
                ("E05", "B05", 5, "fast"),
            )
        ]
        state["books"].extend(new_books)
        state["exposures"].extend(new_exposures)
        _extend_guided_review_order(state, new_exposures)
        self.assertEqual(
            state["guided_review_order"],
            ["B02", "B01", "B03", "B04", "B05"],
        )

        state["evidence_version"] = 3
        state["initiative"] = "ADVISOR"
        state = run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE", advisor_policy=guide,
        )
        self.assertEqual(
            state["guided_review_order"],
            ["B05", "B01", "B03", "B04"],
        )

    def test_review_orders_all_active_books_and_can_repeat_unchanged_order(self):
        books, exposures = fixture()
        user = make_user()
        disclosures = {
            book["book_id"]: dict(book["features"])
            for book in books
        }
        result = run_guided_review(
            books,
            user,
            exposures,
            guide_order=["B02", "B01"],
            guide_feature_ids={},
            canonical_disclosures=disclosures,
        )
        repeated_result = run_guided_review(
            books,
            user,
            exposures,
            guide_order=["B02", "B01"],
            guide_feature_ids={},
            previous_order=result["ordered_book_ids"],
            canonical_disclosures=disclosures,
        )
        self.assertFalse(result["decision_progress"])
        self.assertTrue(result["next_book_progress"])
        self.assertFalse(result["cosmetic"])
        self.assertFalse(repeated_result["decision_progress"])
        self.assertTrue(repeated_result["cosmetic"])
        self.assertEqual(result["ordered_book_ids"][:2], ["B02", "B01"])
        self.assertEqual(
            result["ordered_book_ids"], repeated_result["ordered_book_ids"]
        )
        self.assertIn("1. Visible Book.", result["response"])
        self.assertIn("2. Default Book.", result["response"])
        state = {"guided_review_order": result["ordered_book_ids"]}
        actions = get_valid_actions(
            books, user, {}, "RECOMMENDER_RESPONSE", exposures=exposures,
            critic_state=state,
        )
        self.assertIn("GUIDED_REVIEW", actions)

    def test_review_is_available_without_public_evidence_changes(self):
        books, exposures = fixture()
        user = make_user()
        state = {
            "evidence_version": 2,
            "guided_review_order": ["B02", "B01"],
        }

        unchanged_actions = get_valid_actions(
            books,
            user,
            {},
            "RECOMMENDER_RESPONSE",
            exposures=exposures,
            critic_state=state,
        )
        self.assertIn("GUIDED_REVIEW", unchanged_actions)

        state["evidence_version"] = 3
        changed_actions = get_valid_actions(
            books,
            user,
            {},
            "RECOMMENDER_RESPONSE",
            exposures=exposures,
            critic_state=state,
        )
        self.assertIn("GUIDED_REVIEW", changed_actions)

    def test_stay_silent_preserves_the_existing_guided_order(self):
        books, exposures = fixture()
        user = make_user()
        state = {
            "status": "RUNNING",
            "initiative": "ADVISOR",
            "books": books,
            "exposures": exposures,
            "query_constraints": {},
            "current_query": "A book request",
            "query_history": ["A book request"],
            "incorporated_query_context": {
                "constraints": {}, "revealed_preferences": {},
            },
            "advisor_state": None,
            "user_turns": 0,
            "progress": [],
            "unproductive_steps": 0,
            "guided_review_order": ["B02", "B01"],
            "evidence_version": 2,
        }

        def policy(**_):
            return {
                "action": "STAY_SILENT",
                "feature_id": "",
                "guide_order": [],
            }

        result = run_advisor_decision(
            state,
            user,
            "RECOMMENDER_RESPONSE",
            advisor_policy=policy,
        )

        self.assertEqual(result["guided_review_order"], ["B02", "B01"])

    def test_new_preference_response_returns_one_advisor_opportunity(self):
        books, exposures = fixture()
        books[1]["features"]["pace"] = "fast"
        exposures[0]["visible_features"]["characterization"] = (
            "character_driven"
        )
        user = make_user()
        user.latent_preferences["pace"] = "fast"
        state = {
            "status": "RUNNING",
            "initiative": "ADVISOR",
            "books": books,
            "exposures": exposures,
            "query_constraints": {},
            "current_query": "A book request",
            "query_history": ["A book request"],
            "incorporated_query_context": {
                "constraints": {}, "revealed_preferences": {},
            },
            "advisor_state": None,
            "user_turns": 0,
            "progress": [],
            "unproductive_steps": 0,
            "evidence_version": 0,
            "guided_review_order": ["B02", "B01"],
        }

        observed = []

        def ask_preference(**context):
            observed.append(context)
            return {
                "action": "PREFERENCE_ELICITATION",
                "feature_id": "pace",
                "guide_order": [],
            }

        state = run_advisor_decision(
            state,
            user,
            "RECOMMENDER_RESPONSE",
            advisor_policy=ask_preference,
        )

        self.assertEqual(state["initiative"], "ADVISOR")
        self.assertEqual(
            state["pending_advisor_trigger"], "PREFERENCE_RESPONSE"
        )
        self.assertEqual(state["user_turns"], 1)
        self.assertEqual(state["interaction_effort_units"], 1)
        self.assertAlmostEqual(
            state["search_willingness"],
            1 - 1 / state["attention_budget"],
        )
        self.assertEqual(state["current_query"], "A book request")
        self.assertEqual(state["query_history"], ["A book request"])
        self.assertEqual(state["guided_review_order"], ["B02", "B01"])
        self.assertEqual(state["evidence_version"], 0)
        self.assertEqual(user.book_states, {})
        question_messages = [
            event["data"]["text"]
            for event in state["evaluation_events"]
            if event["type"] == "VISIBLE_MESSAGE"
            and event["data"]["message_type"] == "PREFERENCE_ELICITATION_QUESTION"
        ]
        self.assertEqual(len(question_messages), 1)
        self.assertNotIn("Default Book", question_messages[0])
        self.assertNotIn("Visible Book", question_messages[0])
        self.assertTrue(any(
            event["type"] == "VISIBLE_MESSAGE"
            and event["data"]["sender"] == "USER"
            and event["data"]["recipient"] == "ADVISOR"
            and event["data"]["message_type"] == "PREFERENCE_ELICITATION_ANSWER"
            for event in state["evaluation_events"]
        ))

        state = run_advisor_decision(
            state,
            user,
            "PREFERENCE_RESPONSE",
            advisor_policy=ask_preference,
        )

        self.assertFalse(state["last_action_result"]["preference_was_new"])
        self.assertTrue(state["last_action_result"]["redundant"])
        self.assertEqual(state["current_query"], "A book request")
        self.assertEqual(state["query_history"], ["A book request"])
        self.assertEqual(state["guided_review_order"], ["B02", "B01"])
        self.assertEqual(state["evidence_version"], 0)
        self.assertEqual(user.book_states, {})
        self.assertEqual(state["user_turns"], 2)
        self.assertEqual(state["interaction_effort_units"], 2)
        self.assertAlmostEqual(
            state["search_willingness"],
            1 - 2 / state["attention_budget"],
        )
        self.assertEqual(state["initiative"], "USER")
        self.assertNotIn("pending_advisor_trigger", state)
        self.assertIn("GUIDED_REVIEW", observed[1]["valid_actions"])
        self.assertIn("QUERY_REFORMULATION", observed[1]["valid_actions"])
        self.assertNotIn("latent_preferences", str(observed[1]["advisor_context"]))
        self.assertNotIn("perceived_utility", str(observed[1]["advisor_context"]))
        self.assertNotIn("acceptance_reserve", str(observed[1]["advisor_context"]))
        selection_indexes = [
            index
            for index, event in enumerate(state["evaluation_events"])
            if event["type"] == "ADVISOR_ACTION_SELECTED"
        ]
        self.assertEqual(len(selection_indexes), 2)
        self.assertTrue(any(
            event["type"] == "VISIBLE_MESSAGE"
            and event["data"]["sender"] == "USER"
            and event["data"]["recipient"] == "ADVISOR"
            for event in state["evaluation_events"][
                selection_indexes[0]:selection_indexes[1]
            ]
        ))

    def test_preference_then_guide_updates_evidence_and_processes_selected_order(self):
        books, exposures = fixture()
        books[1]["features"]["pace"] = "fast"
        user = make_user()
        user.latent_preferences["pace"] = "fast"
        user.choice_acceptance_k = 0
        state = {
            "status": "RUNNING",
            "initiative": "ADVISOR",
            "books": books,
            "exposures": exposures,
            "query_constraints": {},
            "current_query": "A book request",
            "query_history": ["A book request"],
            "incorporated_query_context": {
                "constraints": {}, "revealed_preferences": {},
            },
            "advisor_state": None,
            "user_turns": 0,
            "progress": [],
            "unproductive_steps": 0,
            "item_detail_sequence_active": False,
            "evidence_version": 0,
        }

        state = run_advisor_decision(
            state,
            user,
            "RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {
                "action": "PREFERENCE_ELICITATION",
                "feature_id": "pace",
                "guide_order": [],
            },
        )
        self.assertEqual(user.revealed_preferences, {"pace": ("fast",)})
        self.assertEqual(state["evidence_version"], 0)

        state = run_advisor_decision(
            state,
            user,
            "PREFERENCE_RESPONSE",
            advisor_policy=lambda **context: {
                "action": "GUIDED_REVIEW",
                "feature_id": "",
                "guide_order": ["B02", "B01"],
                "guide_feature_ids": guide_features_from_context(context),
            },
        )
        self.assertEqual(state["guided_review_order"], ["B02", "B01"])
        self.assertEqual(state["evidence_version"], 0)
        self.assertEqual(state["interaction_effort_units"], 2)
        self.assertAlmostEqual(
            state["search_willingness"],
            1 - 2 / state["attention_budget"],
        )
        created = [
            event for event in state["evaluation_events"]
            if event["type"] == "GUIDED_REVIEW_ORDER_CREATED"
        ]
        self.assertEqual(
            created[0]["data"]["disclosures"][0]["disclosed_features"],
            {"pace": "fast"},
        )

        state = run_user_decisions(state, user, advisor_enabled=False)
        applied = [
            event for event in state["evaluation_events"]
            if event["type"] == "GUIDED_REVIEW_ORDER_APPLIED"
        ]
        self.assertEqual(applied[0]["data"]["first_processed_book_id"], "B02")
        self.assertEqual(
            applied[0]["data"]["guide_instance_id"],
            created[0]["data"]["guide_instance_id"],
        )
        self.assertEqual(
            applied[0]["data"]["applied_after_advisor_action"],
            "GUIDED_REVIEW",
        )

    def test_review_accepts_an_unset_previous_order(self):
        books, exposures = fixture()
        result = run_guided_review(
            books,
            make_user(),
            exposures,
            guide_order=["B02", "B01"],
            guide_feature_ids=guide_features(books, exposures),
        )
        self.assertEqual(result["ordered_book_ids"][:2], ["B02", "B01"])
        self.assertTrue(result["first_orientation"])

    def test_first_canonical_orientation_is_productive_not_cosmetic(self):
        books, exposures = fixture()
        result = run_guided_review(
            books,
            make_user(),
            exposures,
            guide_order=["B01", "B02"],
            guide_feature_ids=guide_features(books, exposures),
        )
        self.assertTrue(result["first_orientation"])
        self.assertFalse(result["queue_progress"])
        self.assertFalse(result["next_book_progress"])
        self.assertTrue(result["productive"])
        self.assertFalse(result["cosmetic"])

    def test_review_tracks_each_productivity_dimension(self):
        books, exposures = factual_guide_fixture()
        user = make_user()
        user.reveal_preference("pace", "slow")
        disclosures = {}

        first = run_guided_review(
            books,
            user,
            exposures,
            guide_order=["B01", "B02", "B03"],
            guide_feature_ids={"B01": "pace", "B02": "mood", "B03": "frame"},
            previous_order=["B01", "B02", "B03"],
            canonical_disclosures=disclosures,
        )
        self.assertTrue(first["disclosure_progress"])
        self.assertFalse(first["evidence_progress"])
        self.assertFalse(first["queue_progress"])
        self.assertFalse(first["next_book_progress"])
        self.assertFalse(first["status_progress"])
        self.assertFalse(first["cosmetic"])
        disclosures.update({
            book["book_id"]: dict(book["features"])
            for book in books
        })

        queue_only = run_guided_review(
            books,
            user,
            exposures,
            guide_order=["B01", "B03", "B02"],
            guide_feature_ids={},
            previous_order=["B01", "B02", "B03"],
            canonical_disclosures=disclosures,
        )
        self.assertFalse(queue_only["evidence_progress"])
        self.assertFalse(queue_only["disclosure_progress"])
        self.assertTrue(queue_only["queue_progress"])
        self.assertFalse(queue_only["next_book_progress"])
        self.assertFalse(queue_only["productive"])
        self.assertFalse(queue_only["cosmetic"])

    def test_review_does_not_change_status_before_processing(self):
        books, exposures = factual_guide_fixture()
        preferred_features = dict(books[0]["features"])
        user = User(preferred_features)
        user.start_session()
        for feature, value in preferred_features.items():
            user.reveal_preference(feature, value)
        alternate_pace = next(
            value for value in FEATURE_DOMAINS["pace"]
            if value != preferred_features["pace"]
        )
        user.update_book_evidence(
            "B01",
            {"pace": alternate_pace},
            reference=True,
        )
        user.evaluate_book("B01")
        self.assertEqual(user.book_states["B01"]["status"], "SET_ASIDE")

        result = run_guided_review(
            books,
            user,
            exposures,
            guide_order=["B01", "B02", "B03"],
            guide_feature_ids=guide_features(books, exposures),
            previous_order=["B01", "B02", "B03"],
        )

        self.assertFalse(result["status_progress"])
        self.assertFalse(result["evidence_progress"])
        b01 = next(
            disclosure for disclosure in result["disclosures"]
            if disclosure["book_id"] == "B01"
        )
        self.assertEqual(user.book_states["B01"]["status"], "SET_ASIDE")
        self.assertNotIn("status_before", b01)

    def test_review_is_available_on_every_advisor_turn(self):
        books, exposures = fixture()
        self.assertIn(
            "GUIDED_REVIEW",
            get_valid_actions(
                books,
                make_user(),
                {},
                "USER_REQUEST",
                request_reason="USER_STUCK",
                critic_state={"evidence_version": 3},
                exposures=exposures,
            ),
        )
        self.assertIn(
            "GUIDED_REVIEW",
            get_valid_actions(
                books[:1],
                make_user(),
                {},
                "RECOMMENDER_RESPONSE",
                exposures=exposures[:1],
            ),
        )

    def test_review_can_return_a_stuck_user_to_the_persistent_queue(self):
        books, exposures = fixture()
        user = make_user()
        state = {
            "status": "RUNNING",
            "initiative": "ADVISOR",
            "books": books,
            "exposures": exposures,
            "query_constraints": {},
            "current_query": "A book request",
            "query_history": ["A book request"],
            "incorporated_query_context": {
                "constraints": {}, "revealed_preferences": {},
            },
            "advisor_state": None,
            "user_turns": 0,
            "progress": [],
            "unproductive_steps": 0,
            "item_detail_sequence_active": False,
            "evidence_version": 3,
            "processing_opportunity_available": False,
        }

        def policy(**context):
            return {
                "action": "GUIDED_REVIEW",
                "feature_id": "",
                "guide_order": guide_order_from_context(context),
                "guide_feature_ids": guide_features_from_context(context),
            }

        state = run_advisor_decision(
            state,
            user,
            "USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=policy,
        )
        self.assertTrue(state["processing_opportunity_available"])
        self.assertTrue(state["processing_resume_pending"])

        state = run_user_decisions(state, user, advisor_enabled=False)
        process_actions = [
            event for event in state["evaluation_events"]
            if event["type"] == "USER_ACTION_COMPLETED"
            and event["data"]["action"] == "PROCESS"
        ]
        self.assertGreaterEqual(len(process_actions), 1)
        self.assertIn(
            "GUIDED_REVIEW",
            get_valid_actions(
                books,
                make_user(),
                {},
                "RECOMMENDER_RESPONSE",
                critic_state={"evidence_version": 3},
                exposures=exposures,
            ),
        )

    def test_user_stuck_silence_reopens_processing_before_any_progress(self):
        books, exposures = fixture()
        user = make_user()
        queue_before = ["B01", "B02"]
        state = {
            "status": "RUNNING",
            "initiative": "ADVISOR",
            "books": books,
            "exposures": exposures,
            "query_constraints": {},
            "current_query": "A book request",
            "query_history": ["A book request"],
            "incorporated_query_context": {
                "constraints": {}, "revealed_preferences": {},
            },
            "advisor_state": None,
            "user_turns": 0,
            "progress": [],
            "unproductive_steps": 0,
            "item_detail_sequence_active": False,
            "evidence_version": 0,
            "search_willingness": 1.0,
            "interaction_effort_units": 0,
            "processing_opportunity_available": False,
            "processing_resume_pending": False,
        }
        observed = []

        def silent_policy(**context):
            observed.append(context["advisor_context"])
            return {
                "action": "STAY_SILENT",
                "feature_id": "",
                "guide_order": [],
            }

        state = run_advisor_decision(
            state,
            user,
            "USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=silent_policy,
            print_fn=lambda _: None,
        )

        silence_projection = next(
            card["consequence_projection"]
            for card in observed[0]["action_cards"]
            if card["action"] == "STAY_SILENT"
        )
        self.assertEqual(
            silence_projection["immediate_transition"][
                "processing_resume_source"
            ],
            "conditional_on_user_state",
        )
        self.assertTrue(state["processing_opportunity_available"])
        self.assertTrue(state["processing_resume_pending"])
        self.assertEqual(state["initiative"], "USER")
        self.assertIsNone(state.get("guided_review_order"))
        self.assertEqual(state["evidence_version"], 0)
        self.assertEqual(state["interaction_effort_units"], 0)
        self.assertEqual(state["last_action_result"]["interaction_effort_units"], 0)
        completed = next(
            event["data"]
            for event in state["evaluation_events"]
            if event["type"] == "ADVISOR_ACTION_COMPLETED"
        )
        self.assertEqual(completed["queue_order_before"], queue_before)
        self.assertEqual(completed["queue_order_after"], queue_before)
        self.assertEqual(
            [exposure["seen"] for exposure in state["exposures"]],
            [False, False, False],
        )

        state = run_user_decisions(state, user, advisor_enabled=False)
        selected_user_actions = [
            event["data"]["action"]
            for event in state["evaluation_events"]
            if event["type"] == "USER_ACTION_SELECTED"
        ]
        self.assertEqual(selected_user_actions[0], "PROCESS")
        processed_books = [
            event["data"]["book_id"]
            for event in state["evaluation_events"]
            if event["type"] == "EXPOSURE_PROCESSED"
        ]
        self.assertTrue(processed_books)

    def test_choice_failure_guide_processes_unseen_before_rejected_shortlist(self):
        books, exposures = fixture()
        user = make_user()
        exposures[0]["seen"] = True
        user.update_book_evidence("B01", {"pace": "slow"})
        user.book_states["B01"]["status"] = "SHORTLISTED"
        state = {
            "status": "RUNNING", "initiative": "ADVISOR",
            "books": books, "exposures": exposures,
            "query_constraints": {}, "current_query": "A book request",
            "query_history": ["A book request"],
            "incorporated_query_context": {
                "constraints": {}, "revealed_preferences": {},
            },
            "advisor_state": None, "user_turns": 0, "progress": [],
            "unproductive_steps": 0,
            "item_detail_sequence_active": False,
            "search_willingness": 1.0,
        }

        state = run_advisor_decision(
            state,
            user,
            "USER_REQUEST",
            request_reason="CHOICE_FAILED",
            advisor_policy=lambda **context: {
                "action": "GUIDED_REVIEW",
                "feature_id": "",
                "guide_order": guide_order_from_context(context),
                "guide_feature_ids": guide_features_from_context(context),
            },
        )
        state = run_user_decisions(state, user, advisor_enabled=False)
        selected = [
            event["data"]["action"]
            for event in state["evaluation_events"]
            if event["type"] == "USER_ACTION_SELECTED"
        ]

        self.assertEqual(selected[0], "PROCESS")

    def test_review_remains_available_without_a_cognitive_opportunity(self):
        books, exposures = fixture()
        user = make_user()
        user.update_book_evidence("B02", exposures[1]["visible_features"])
        user.evaluate_book("B02")
        exposures[2]["seen"] = True
        actions = get_valid_actions(
            books,
            user,
            {},
            "RECOMMENDER_RESPONSE",
            exposures=exposures,
        )
        self.assertIn("GUIDED_REVIEW", actions)

    def test_review_order_can_be_applied_to_a_redundant_exposure(self):
        books, exposures = fixture()
        exposures[2]["visible_features"] = {"pace": "slow"}
        user = make_user()
        user.update_book_evidence("B02", exposures[1]["visible_features"])
        user.evaluate_book("B02")
        user.book_states["B02"]["status"] = "SET_ASIDE"
        exposures[0]["seen"] = True
        exposures[1]["seen"] = True
        state = {
            "status": "RUNNING",
            "initiative": "ADVISOR",
            "books": books,
            "exposures": exposures,
            "query_constraints": {},
            "current_query": "A book request",
            "query_history": ["A book request"],
            "incorporated_query_context": {
                "constraints": {}, "revealed_preferences": {},
            },
            "advisor_state": None,
            "user_turns": 0,
            "progress": [],
            "unproductive_steps": 0,
            "item_detail_sequence_active": False,
        }
        state = run_advisor_decision(
            state,
            user,
            "RECOMMENDER_RESPONSE",
            advisor_policy=lambda **context: {
                "action": "GUIDED_REVIEW",
                "feature_id": "",
                "guide_order": ["B02"],
                "guide_feature_ids": guide_features_from_context(context),
            },
        )

        state = run_user_decisions(state, user, advisor_enabled=False)

        applied = [
            event for event in state["evaluation_events"]
            if event["type"] == "GUIDED_REVIEW_ORDER_APPLIED"
        ]
        self.assertEqual(applied[0]["data"]["processed_exposure_ids"], ["E03"])

    def test_session_returns_initiative_without_resetting_choice_state(self):
        books, exposures = fixture()
        user = make_user()
        state = {
            "status": "RUNNING",
            "initiative": "ADVISOR",
            "books": books,
            "exposures": exposures,
            "query_constraints": {},
            "current_query": "A book request",
            "query_history": ["A book request"],
            "incorporated_query_context": {
                "constraints": {}, "revealed_preferences": {},
            },
            "advisor_state": None,
            "user_turns": 0,
            "progress": [],
            "unproductive_steps": 0,
            "choice_sequence_active": True,
            "choice_current_book_id": "B01",
            "choice_candidate_book_ids": ["B02"],
        }

        def policy(**context):
            return {
                "action": "GUIDED_REVIEW",
                "feature_id": "",
                "guide_order": guide_order_from_context(context),
                "guide_feature_ids": guide_features_from_context(context),
            }

        result = run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE", advisor_policy=policy,
        )

        self.assertEqual(result["initiative"], "USER")
        self.assertEqual(result["guided_review_order"][:2], ["B02", "B01"])
        self.assertTrue(result["choice_sequence_active"])
        self.assertEqual(result["choice_current_book_id"], "B01")
        completed = [
            event for event in result["evaluation_events"]
            if event["type"] == "ADVISOR_ACTION_COMPLETED"
        ]
        self.assertEqual(completed[0]["data"]["action"], "GUIDED_REVIEW")
        self.assertFalse(completed[0]["data"]["decision_progress"])
        self.assertFalse(completed[0]["data"]["result"]["redundant"])
        self.assertTrue(
            completed[0]["data"]["guide_productivity"][
                "next_book_progress"
            ]
        )

    def test_guided_review_order_is_applied_by_process(self):
        books, exposures = fixture()
        user = make_user()
        user.reveal_preference("pace", "slow")
        user.choice_acceptance_k = 0
        state = {
            "status": "RUNNING",
            "initiative": "ADVISOR",
            "books": books,
            "exposures": exposures,
            "query_constraints": {},
            "current_query": "A book request",
            "query_history": ["A book request"],
            "incorporated_query_context": {
                "constraints": {}, "revealed_preferences": {},
            },
            "advisor_state": None,
            "user_turns": 0,
            "progress": [],
            "unproductive_steps": 0,
            "item_detail_sequence_active": False,
        }

        def policy(**context):
            return {
                "action": "GUIDED_REVIEW",
                "feature_id": "",
                "guide_order": guide_order_from_context(context),
                "guide_feature_ids": guide_features_from_context(context),
            }

        state = run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE", advisor_policy=policy,
        )
        self.assertEqual(state["evidence_version"], 0)
        created = [
            event for event in state["evaluation_events"]
            if event["type"] == "GUIDED_REVIEW_ORDER_CREATED"
        ]
        self.assertEqual(
            created[0]["data"]["new_canonical_disclosure_book_ids"],
            ["B02", "B01"],
        )
        self.assertEqual(
            created[0]["data"]["disclosures"][0]["disclosed_features"],
            {"pace": "slow"},
        )
        state = run_user_decisions(state, user, advisor_enabled=False)
        applied = [
            event for event in state["evaluation_events"]
            if event["type"] == "GUIDED_REVIEW_ORDER_APPLIED"
        ]
        self.assertGreaterEqual(len(applied), 1)
        self.assertEqual(applied[0]["data"]["first_processed_book_id"], "B02")
        self.assertEqual(applied[0]["data"]["processed_exposure_ids"][0], "E02")
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0]["data"]["ordered_book_ids"][:2], ["B02", "B01"])
        self.assertEqual(state["guided_review_order"][:2], ["B02", "B01"])

        context = build_advisor_context(
            state,
            user,
            [],
        )
        self.assertEqual(
            context["session"]["feedback"][
                "last_guided_review_order_application"
            ][
                "first_processed_book_id"
            ],
            applied[-1]["data"]["first_processed_book_id"],
        )


if __name__ == "__main__":
    unittest.main()
