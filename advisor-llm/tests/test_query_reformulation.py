import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from advisor.actions.query_reformulation import (
    finite_query_feature_ids,
    finite_query_key,
    run_query_reformulation,
    unincorporated_query_context,
)
from user import User


def user():
    result = User(
        latent_preferences={"pace": "fast", "mood": "dark"},
        historical_books=[],
        user_id="U1",
        choice_acceptance_k=4,
    )
    result.start_session({"pace": ["fast"]})
    return result


class FiniteQueryTests(unittest.TestCase):
    def test_q0_is_the_original_query(self):
        result = run_query_reformulation(
            "Find a thriller.", {}, user(), feature_id=""
        )
        self.assertEqual(result["query_key"], "Q0")
        self.assertEqual(result["query"], "Find a thriller.")
        self.assertFalse(result["accepted"])

    def test_public_preference_creates_one_stable_key(self):
        result = run_query_reformulation(
            "Find a thriller.", {}, user(), feature_id="pace"
        )
        self.assertEqual(result["query_key"], "PREFERENCE:pace=fast")
        self.assertIn("pace=fast", result["query"])
        self.assertTrue(result["accepted"])
        self.assertEqual(finite_query_key("pace", user()), result["query_key"])

    def test_unrevealed_feature_cannot_be_a_key(self):
        with self.assertRaises(ValueError):
            run_query_reformulation("Find a thriller.", {}, user(), feature_id="mood")

    def test_public_domain_is_bounded_by_revealed_preferences(self):
        self.assertEqual(finite_query_feature_ids(user()), ["pace"])

    def test_non_exact_public_preference_is_not_a_finite_query_key(self):
        result = user()
        result.revealed_preferences["pace"] = ["fast", "moderate"]

        self.assertEqual(finite_query_feature_ids(result), [])
        with self.assertRaisesRegex(ValueError, "exact public value"):
            finite_query_key("pace", result)

        result.reveal_preference("pace", "fast")
        self.assertEqual(finite_query_feature_ids(result), ["pace"])
        self.assertEqual(finite_query_key("pace", result), "PREFERENCE:pace=fast")

    def test_q0_consumes_an_exact_preference_from_the_original_request(self):
        result = user()
        key = finite_query_key("pace", result)

        self.assertEqual(
            unincorporated_query_context(
                result,
                {},
                ["Q0"],
                {"revealed_preferences": {"pace": ["fast"]}},
            ),
            {"constraints": {}, "revealed_preferences": {}},
        )
        result.reveal_preference("mood", "dark")
        self.assertEqual(
            unincorporated_query_context(
                result,
                {},
                ["Q0"],
                {"revealed_preferences": {"pace": ["fast"]}},
            ),
            {"constraints": {}, "revealed_preferences": {"mood": ["dark"]}},
        )
        self.assertEqual(
            unincorporated_query_context(
                result,
                {},
                ["Q0", key, finite_query_key("mood", result)],
                {"revealed_preferences": {"pace": ["fast"]}},
            ),
            {"constraints": {}, "revealed_preferences": {}},
        )
