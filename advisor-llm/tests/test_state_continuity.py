import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_space import FEATURE_DOMAINS
from experiment.recommender_ledger import RecommenderResponseLedger
from advisor.context.books.preparation import seed_canonical_registries
from advisor.advisor_context import build_advisor_context
from session import _book_key, _initial_session_state, run_recommender_round, run_user_decisions
from user import User


def make_user():
    user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
    user.start_session()
    return user


def make_book(book_id="B01", title="Repeated Book"):
    return {
        "book_id": book_id,
        "title": title,
        "author": "Same Author",
        "features": {feature: values[0] for feature, values in FEATURE_DOMAINS.items()},
        "advisor_constraint_violations": [],
        "exposures": [{
            "exposure_id": f"E{book_id[1:]}",
            "book_id": book_id,
            "recommender_id": "R1",
            "request_id": "Q01",
            "rank": 1,
            "active": True,
            "seen": False,
            "visible_features": {"pace": "slow"},
        }],
    }


class StateContinuityTests(unittest.TestCase):
    @patch("session._profile_books")
    @patch("session.extract_recommendation_batch")
    @patch("session.run_recommenders")
    def test_reformulation_preserves_user_state_for_a_repeated_book(
        self,
        recommenders,
        extract,
        profile,
    ):
        user = make_user()
        initial = make_book()
        user.update_book_evidence("B01", {"pace": "slow"})
        user.evaluate_book("B01")
        user.book_states["B01"]["status"] = "SHORTLISTED"
        state = _initial_session_state("Recommend a book.", {}, user)
        state.update({
            "recommender_round": 1,
            "books": [initial],
            "exposures": initial["exposures"],
            "semantic_book_memory": {_book_key(initial): "B01"},
            "next_semantic_book_id": 2,
            "search_willingness": 0.4,
        })
        recommenders.return_value = []
        extract.return_value = {"books": [make_book()]}
        profile.return_value = [make_book()]

        run_recommender_round(state, user, advisor_enabled=False)

        self.assertEqual([book["book_id"] for book in state["books"]], ["B01"])
        self.assertEqual(
            [exposure["book_id"] for exposure in state["exposures"]],
            ["B01", "B01"],
        )
        self.assertEqual(state["semantic_book_memory"][_book_key(initial)], "B01")
        self.assertEqual(
            user.book_states["B01"]["visible_features"],
            {"pace": "slow"},
        )
        self.assertEqual(state["search_willingness"], 0.4)
        continuity = next(
            event["data"]
            for event in state["evaluation_events"]
            if event["type"] == "REFORMULATION_CONTINUITY"
        )
        self.assertEqual(continuity["retained_shortlist_ids"], ["B01"])
        self.assertEqual(
            continuity["repeated_book_ids_without_effective_evidence"],
            ["B01"],
        )
        json.dumps(state, ensure_ascii=False)

    @patch("session._profile_books")
    @patch("session.extract_recommendation_batch")
    @patch("session.run_recommenders")
    def test_reformulation_keeps_guided_order_and_appends_new_books(
        self,
        recommenders,
        extract,
        profile,
    ):
        user = make_user()
        initial = make_book()
        user.update_book_evidence("B01", {"pace": "slow"})
        user.evaluate_book("B01")
        user.book_states["B01"]["status"] = "SHORTLISTED"
        state = _initial_session_state("Recommend a book.", {}, user)
        state.update({
            "recommender_round": 1,
            "books": [initial],
            "exposures": initial["exposures"],
            "semantic_book_memory": {_book_key(initial): "B01"},
            "next_semantic_book_id": 2,
            "guided_review_order": ["B01"],
        })
        new_book = make_book("B02", "New Book")
        recommenders.return_value = []
        extract.return_value = {"books": [new_book]}
        profile.return_value = [new_book]

        run_recommender_round(state, user, advisor_enabled=False)

        self.assertEqual(state["guided_review_order"], ["B01", "B02"])

    @patch("session._profile_books")
    @patch("session.extract_recommendation_batch")
    @patch("session.run_recommenders")
    def test_reformulation_preserves_active_queue_and_appends_new_books(
        self,
        recommenders,
        extract,
        profile,
    ):
        user = make_user()
        books = [
            make_book("B01", "A"),
            make_book("B02", "B"),
            make_book("B03", "C"),
        ]
        books[0]["exposures"][0]["seen"] = True
        user.update_book_evidence("B01", {"pace": "slow"})
        user.evaluate_book("B01")
        user.book_states["B01"]["status"] = "SET_ASIDE"
        state = _initial_session_state("Recommend a book.", {}, user)
        state.update({
            "recommender_round": 1,
            "books": books,
            "exposures": [
                exposure for book in books for exposure in book["exposures"]
            ],
            "semantic_book_memory": {
                _book_key(book): book["book_id"] for book in books
            },
            "next_semantic_book_id": 4,
            "guided_review_order": ["B01", "B02", "B03"],
        })
        new_books = [make_book("B04", "D"), make_book("B05", "E")]
        recommenders.return_value = []
        extract.return_value = {"books": new_books}
        profile.return_value = new_books

        run_recommender_round(state, user, advisor_enabled=False)

        self.assertEqual(
            [book["book_id"] for book in state["books"]],
            ["B01", "B02", "B03", "B04", "B05"],
        )
        self.assertEqual(
            state["guided_review_order"],
            ["B01", "B02", "B03", "B04", "B05"],
        )
        continuity = next(
            event["data"]
            for event in state["evaluation_events"]
            if event["type"] == "REFORMULATION_CONTINUITY"
        )
        self.assertEqual(
            continuity["retained_active_book_ids"],
            ["B01", "B02", "B03"],
        )
        self.assertEqual(continuity["lost_active_book_ids"], [])

    @patch("session._profile_books")
    @patch("session.extract_recommendation_batch")
    @patch("session.run_recommenders")
    def test_recommender_response_returns_initiative_to_advisor(
        self,
        recommenders,
        extract,
        profile,
    ):
        user = make_user()
        state = _initial_session_state("Recommend a book.", {}, user)
        book = make_book()
        recommenders.return_value = []
        extract.return_value = {"books": [book]}
        profile.return_value = [book]

        run_recommender_round(state, user, advisor_enabled=True)

        self.assertEqual(state["initiative"], "ADVISOR")

    @patch("session._profile_books")
    @patch("session.extract_recommendation_batch")
    @patch("session.run_recommenders")
    def test_environment_ledger_reuses_a_lazy_query_without_reprofiling(
        self,
        recommenders,
        extract,
        profile,
    ):
        """The second paired arm reuses the frozen external environment unit."""
        recommenders.return_value = []
        extract.return_value = {"books": []}
        profile.return_value = []
        with tempfile.TemporaryDirectory() as directory:
            ledger = RecommenderResponseLedger(directory)
            first_user = make_user()
            first_state = _initial_session_state("Recommend a book.", {}, first_user)
            first_state["episode_id"] = "E1"
            first_state["environment_version"] = "environment-a"
            run_recommender_round(
                first_state,
                first_user,
                advisor_enabled=False,
                recommender_response_ledger=ledger,
            )

            self.assertEqual(recommenders.call_count, 1)
            self.assertEqual(profile.call_count, 1)

            recommenders.side_effect = AssertionError("must reuse frozen unit")
            extract.side_effect = AssertionError("must reuse frozen unit")
            profile.side_effect = AssertionError("must reuse frozen unit")

            second_user = make_user()
            second_state = _initial_session_state("Recommend a book.", {}, second_user)
            second_state["episode_id"] = "E1"
            second_state["environment_version"] = "environment-a"
            run_recommender_round(
                second_state,
                second_user,
                advisor_enabled=False,
                recommender_response_ledger=ledger,
            )

            self.assertEqual(recommenders.call_count, 1)
            self.assertEqual(profile.call_count, 1)

    @patch("session._profile_books")
    @patch("session.extract_recommendation_batch")
    @patch("session.run_recommenders")
    def test_replayed_environment_remaps_exposure_to_the_current_arm_request(
        self,
        recommenders,
        extract,
        profile,
    ):
        book = make_book()
        recommenders.return_value = []
        extract.return_value = {"books": [book]}
        profile.return_value = [book]
        with tempfile.TemporaryDirectory() as directory:
            ledger = RecommenderResponseLedger(directory)
            first_user = make_user()
            first_state = _initial_session_state("Recommend a book.", {}, first_user)
            first_state.update({"episode_id": "E1", "environment_version": "environment-a"})
            run_recommender_round(
                first_state, first_user, advisor_enabled=False,
                recommender_response_ledger=ledger,
            )

            recommenders.side_effect = AssertionError("must reuse frozen unit")
            extract.side_effect = AssertionError("must reuse frozen unit")
            profile.side_effect = AssertionError("must reuse frozen unit")
            second_user = make_user()
            second_state = _initial_session_state("Recommend a book.", {}, second_user)
            second_state.update({
                "episode_id": "E1",
                "environment_version": "environment-a",
                "recommender_round": 1,
                "current_request_id": "Q01",
            })
            run_recommender_round(
                second_state, second_user, advisor_enabled=False,
                recommender_response_ledger=ledger,
            )

        self.assertEqual(second_state["current_request_id"], "Q02")
        self.assertEqual(
            {exposure["request_id"] for exposure in second_state["exposures"]},
            {"Q02"},
        )

    @patch("session._profile_books")
    @patch("session.extract_recommendation_batch")
    @patch("session.run_recommenders")
    def test_t_l4_warm_and_cold_ledger_have_identical_advisor_context(
        self,
        recommenders,
        extract,
        profile,
    ):
        """Cache provenance never changes the policy-visible environment."""
        book = make_book()
        recommenders.return_value = []
        extract.return_value = {"books": [book]}
        profile.return_value = [book]
        with tempfile.TemporaryDirectory() as directory:
            ledger = RecommenderResponseLedger(directory)
            cold_user = make_user()
            cold_state = _initial_session_state("Recommend a book.", {}, cold_user)
            cold_state.update({"episode_id": "E1", "environment_version": "environment-a"})
            run_recommender_round(
                cold_state, cold_user, advisor_enabled=True,
                recommender_response_ledger=ledger,
            )
            cold_context = build_advisor_context(cold_state, cold_user)

            recommenders.side_effect = AssertionError("warm arm must not call recommenders")
            extract.side_effect = AssertionError("warm arm must not extract")
            profile.side_effect = AssertionError("warm arm must not profile")
            warm_user = make_user()
            warm_state = _initial_session_state("Recommend a book.", {}, warm_user)
            warm_state.update({"episode_id": "E1", "environment_version": "environment-a"})
            run_recommender_round(
                warm_state, warm_user, advisor_enabled=True,
                recommender_response_ledger=ledger,
            )
            warm_context = build_advisor_context(warm_state, warm_user)

        self.assertEqual(cold_context, warm_context)

    @patch("session._profile_books")
    @patch("session.extract_recommendation_batch")
    @patch("session.run_recommenders")
    def test_lazy_arm_loads_shared_canonical_registry_before_profiling(
        self,
        recommenders,
        extract,
        profile,
    ):
        """The second lazy key sees the same Book truth as the first arm."""
        canonical_book = make_book("B01")
        profiles, assessments = seed_canonical_registries(
            [canonical_book], {}, "environment-a"
        )
        recommenders.return_value = []
        extract.return_value = {"books": [make_book("B02")]}

        def profile_with_shared_truth(*_args, **kwargs):
            self.assertEqual(kwargs["canonical_profile_registry"], profiles)
            self.assertEqual(kwargs["constraint_assessment_registry"], assessments)
            return [make_book("B02")]

        profile.side_effect = profile_with_shared_truth
        with tempfile.TemporaryDirectory() as directory:
            ledger = RecommenderResponseLedger(directory)
            ledger.store_canonical_registries(
                {"episode_id": "E1", "environment_version": "environment-a"},
                {
                    "canonical_profile_registry": profiles,
                    "constraint_assessment_registry": assessments,
                },
            )
            user = make_user()
            state = _initial_session_state("Recommend a book.", {}, user)
            state.update({
                "episode_id": "E1",
                "environment_version": "environment-a",
                "current_query_key": "PREFERENCE:pace=slow",
            })
            run_recommender_round(
                state, user, advisor_enabled=False,
                recommender_response_ledger=ledger,
            )

        self.assertEqual(state["canonical_profile_registry"], profiles)
        self.assertEqual(state["constraint_assessment_registry"], assessments)

    @patch("session._profile_books")
    @patch("session.extract_recommendation_batch")
    @patch("session.run_recommenders")
    def test_t_l6_invalid_profile_content_is_frozen_and_reused(
        self,
        recommenders,
        extract,
        profile,
    ):
        """Content failure is a paired empty environment result, not an error."""
        recommenders.return_value = [{
            "recommender_id": "R1",
            "model": "example/r1",
            "response": "A recommendation requiring an invalid profile.",
        }]
        extract.return_value = {"books": [make_book()]}
        def profile_side_effect(*_args, **kwargs):
            kwargs["unresolved_books"].append({
                "book_id": "B01",
                "title": "Repeated Book",
                "author": "Same Author",
                "stage": "profile",
                "reason": "invalid profile",
            })
            return []

        profile.side_effect = profile_side_effect
        with tempfile.TemporaryDirectory() as directory:
            ledger = RecommenderResponseLedger(directory)
            first_user = make_user()
            first_state = _initial_session_state("Recommend a book.", {}, first_user)
            first_state["episode_id"] = "E1"
            first_state["environment_version"] = "environment-a"
            run_recommender_round(
                first_state,
                first_user,
                advisor_enabled=False,
                recommender_response_ledger=ledger,
            )

            self.assertEqual(first_state["books"], [])
            self.assertEqual(
                first_state["recommender_outputs"][0]["outcome"], "RECOMMENDED"
            )
            self.assertEqual(
                first_state["environment_content_failure"]["reason"],
                "ENVIRONMENT_CONTENT_UNUSABLE",
            )
            self.assertEqual(first_state["unresolved_books"], [{
                "book_id": "B01",
                "title": "Repeated Book",
                "author": "Same Author",
                "stage": "profile",
                "reason": "invalid profile",
            }])
            self.assertTrue(any(
                event["type"] == "RECOMMENDER_CONTENT_UNUSABLE"
                for event in first_state["evaluation_events"]
            ))

            recommenders.side_effect = AssertionError("must reuse frozen unit")
            extract.side_effect = AssertionError("must reuse frozen unit")
            profile.side_effect = AssertionError("must reuse frozen unit")
            second_user = make_user()
            second_state = _initial_session_state("Recommend a book.", {}, second_user)
            second_state["episode_id"] = "E1"
            second_state["environment_version"] = "environment-a"
            run_recommender_round(
                second_state,
                second_user,
                advisor_enabled=False,
                recommender_response_ledger=ledger,
            )

            self.assertEqual(second_state["books"], [])
            self.assertEqual(
                second_state["environment_content_failure"],
                first_state["environment_content_failure"],
            )
            self.assertEqual(
                second_state["unresolved_books"], first_state["unresolved_books"]
            )

    @patch("session.next_user_action", return_value="USER_STUCK")
    def test_processing_opportunity_is_passed_to_user_decision(self, next_action):
        state = _initial_session_state("Recommend a book.", {}, make_user())
        state["initiative"] = "USER"
        state["processing_opportunity_available"] = False

        run_user_decisions(state, make_user(), advisor_enabled=False)

        self.assertFalse(
            next_action.call_args.kwargs["processing_opportunity_available"]
        )


if __name__ == "__main__":
    unittest.main()
