import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.selector_contract import (
    ENVIRONMENT_OPERATIONS,
    FORBIDDEN_ADVISOR_CONTEXT_FIELDS,
    PUBLIC_USER_FEEDBACK,
    SELECTOR_ACTIONS,
    assert_advisor_context,
)


class SelectorContractTests(unittest.TestCase):
    def test_target_action_contract_contains_only_visible_policy_actions(self):
        self.assertEqual(
            SELECTOR_ACTIONS,
            (
                "STAY_SILENT",
                "PREFERENCE_ELICITATION",
                "GUIDED_REVIEW",
                "QUERY_REFORMULATION",
                "ENDORSE_BOOK",
            ),
        )
        self.assertNotIn("CONSTRAINT_FILTER", SELECTOR_ACTIONS)
        self.assertIn("CONSTRAINT_FILTER", ENVIRONMENT_OPERATIONS)

    def test_public_user_feedback_is_categorical_not_numeric_utility(self):
        self.assertEqual(
            PUBLIC_USER_FEEDBACK,
            ("PROCESSED", "SHORTLISTED", "SET_ASIDE", "CHOSEN"),
        )
        self.assertIn("perceived_utility", FORBIDDEN_ADVISOR_CONTEXT_FIELDS)
        self.assertIn("complete_utility", FORBIDDEN_ADVISOR_CONTEXT_FIELDS)
        self.assertIn("choice_rejection_cause", FORBIDDEN_ADVISOR_CONTEXT_FIELDS)

    def test_advisor_context_contract_accepts_catalog_and_session_data(self):
        assert_advisor_context({
            "current_query": "Please recommend a fast thriller.",
            "revealed_preferences": {"pace": ["fast"]},
            "books": [{
                "book_id": "B01",
                "title": "Example",
                "user_feedback": "SHORTLISTED",
            }],
        })

    def test_advisor_context_contract_rejects_private_fields_recursively(self):
        with self.assertRaisesRegex(
            ValueError,
            "books.0.perceived_utility, user.latent_preferences",
        ):
            assert_advisor_context({
                "user": {"latent_preferences": {"pace": "fast"}},
                "books": [{"perceived_utility": 0.9}],
            })

    def test_advisor_context_contract_rejects_behavioral_or_randomness_state(self):
        for field in (
            "preference_uncertainty",
            "search_willingness",
            "process_probability",
            "choice_acceptance_reserve",
            "choice_acceptance_k",
            "draw",
            "seed",
            "historical_books",
        ):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    assert_advisor_context({field: 0.5})

    def test_advisor_context_contract_rejects_model1_private_aliases_recursively(self):
        private = {
            "B": 24,
            "W": 0.5,
            "K": 6,
            "unarticulated_lambda": 0.25,
            "π": 0.5,
            "attention_quantile_future": {"numerator": 1},
            "private_stream_name": "process_continuation:v1",
            "continuation_draw": 0.1,
            "abandonment_index": 2,
        }
        with self.assertRaisesRegex(ValueError, "unarticulated_lambda"):
            assert_advisor_context({"public": {"private": private}})

    def test_public_parameter_index_remains_permitted(self):
        assert_advisor_context({
            "action_card": {"next_book_after_parameter_index": 2},
        })

    def test_advisor_catalog_features_are_permitted(self):
        assert_advisor_context({
            "books": [{"book_id": "B01", "features": {"pace": "fast"}}],
        })


if __name__ == "__main__":
    unittest.main()
