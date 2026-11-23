import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from advisor.actions.preference_elicitation import (
    run_preference_elicitation,
)
from advisor.advisor_context import build_advisor_context
from feature_space import FEATURE_DOMAINS
from user import User


class PreferenceElicitationTests(unittest.TestCase):
    def setUp(self):
        self.user = User(latent_preferences={"pace": "fast"}, seed=7)
        self.user.start_session()
        self.books = [
            {"book_id": "B1", "title": "Fast", "features": {"pace": "fast"}},
            {"book_id": "B2", "title": "Slow", "features": {"pace": "slow"}},
        ]

    def test_question_is_soft_and_discloses_full_domain(self):
        result = run_preference_elicitation(self.user, "pace")
        self.assertEqual(result["available_values"], ["slow", "moderate", "fast"])
        self.assertEqual(result["answer"], "fast")
        self.assertTrue(result["preference_was_new"])
        self.assertNotIn("branch_books", result)
        self.assertNotIn("branch_book_counts", result)

    def test_repeated_feature_is_structurally_selectable(self):
        run_preference_elicitation(self.user, "pace")
        repeated = run_preference_elicitation(self.user, "pace")
        self.assertEqual(repeated["feature_id"], "pace")
        self.assertEqual(repeated["answer"], "fast")
        self.assertFalse(repeated["preference_was_new"])
        self.assertFalse(repeated["decision_progress"])

    def test_microfeature_is_selectable(self):
        result = run_preference_elicitation(self.user, "mood")

        self.assertEqual(result["feature_id"], "mood")
        self.assertEqual(result["available_values"], ["light", "neutral", "dark"])
        self.assertEqual(set(self.user.revealed_preferences), {"mood"})

    def test_action_card_lists_all_canonical_features(self):
        context = build_advisor_context(
            {
                "current_query": "test", "query_history": ["test"],
                "query_constraints": {}, "books": [], "exposures": [],
                "evaluation_events": [], "user_turns": 0,
                "interaction_effort_units": 0,
            },
            self.user,
            [],
        )
        self.assertEqual(
            context["action_cards"][1]["parameters"]["feature_id"]
            ["allowed_values"],
            list(FEATURE_DOMAINS),
        )

    def test_invalid_feature_id_fails_deterministically(self):
        with self.assertRaisesRegex(ValueError, "canonical feature_id"):
            run_preference_elicitation(
                self.user,
                "not_a_feature",
            )

    def test_advisor_context_does_not_duplicate_branch_facts_in_action_cards(self):
        state = {"current_query": "test", "query_history": ["test"], "query_constraints": {},
                 "books": self.books, "exposures": [], "evaluation_events": [], "user_turns": 0,
                 "interaction_effort_units": 0}
        context = build_advisor_context(state, self.user, [])
        self.assertNotIn("branch_books", context["action_cards"][1])


if __name__ == "__main__":
    unittest.main()
