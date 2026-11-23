import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.policy.item_detail import (
    ITEM_DETAIL_SYSTEM_PROMPT,
    select_common_item_detail_feature,
    select_llm_item_detail_feature,
    item_detail_response_schema,
)


def detail_context():
    return {
        "requested_book": {"book_id": "B01"},
        "book": {
            "book_id": "B01",
            "title": "Book",
            "author": "Author",
            "canonical_features": {"pace": "fast"},
            "user_incorporated_evidence": {"pace": None},
            "canonical_disclosures": {},
        },
        "revealed_preferences": {},
        "effective_detail_feature_ids": ["pace", "mood"],
    }


def response(content, finish_reason=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=content),
            finish_reason=finish_reason,
        )],
        usage=None,
    )


class ItemDetailPolicyTests(unittest.TestCase):
    def test_common_rule_selects_first_effective_feature_without_policy_or_rng(self):
        selection = select_common_item_detail_feature("B01", ["pace", "mood"])
        self.assertEqual(selection["feature_id"], "pace")
        self.assertEqual(selection["parameter_source"], "COMMON_ITEM_DETAIL_RULE")
        self.assertEqual(selection["logical_call_count"], 0)

    def test_prompt_requires_publicly_grounded_clarification_without_private_scores(self):
        self.assertIn("concrete clarification or correction", ITEM_DETAIL_SYSTEM_PROMPT)
        self.assertIn("already public preference", ITEM_DETAIL_SYSTEM_PROMPT)
        self.assertIn("do not claim that any feature guarantees a choice", ITEM_DETAIL_SYSTEM_PROMPT)
        self.assertIn(
            "Do not infer private\npreference, reserve, utility, draws",
            ITEM_DETAIL_SYSTEM_PROMPT,
        )

    def test_singleton_is_structural_for_item_detail_ablation(self):
        with patch("advisor.policy.item_detail.complete") as complete:
            llm = select_llm_item_detail_feature({
                **detail_context(), "effective_detail_feature_ids": ["pace"],
            })
        self.assertEqual(llm["selection_origin"], "STRUCTURAL_SINGLETON")
        complete.assert_not_called()

    @patch("advisor.policy.item_detail.complete")
    def test_llm_invalid_output_has_one_call_and_no_second_call(self, complete):
        complete.return_value = response('{"feature_id":"NONE"}')

        selection = select_llm_item_detail_feature(detail_context())

        self.assertEqual(complete.call_count, 1)
        self.assertEqual(selection["validation_status"], "INVALID")
        self.assertEqual(selection["validation_reason"], "REFUSAL")
        self.assertEqual(selection["logical_call_count"], 1)
        self.assertNotIn("NONE", str(selection["validation_attempts"]))

    @patch("advisor.policy.item_detail.complete")
    def test_llm_accepts_only_a_feature_in_effective_domain(self, complete):
        complete.return_value = response('{"feature_id":"mood"}')

        selection = select_llm_item_detail_feature(detail_context())

        self.assertEqual(selection["validation_status"], "VALID")
        self.assertEqual(selection["feature_id"], "mood")
        self.assertEqual(complete.call_count, 1)
        snapshot = selection["item_detail_request_snapshot"]
        self.assertEqual(snapshot["decision_rule"], "A2_USER_INITIATED_EFFECTIVE_DETAIL_FEATURE")
        self.assertEqual(snapshot["repetitions"], 1)
        self.assertEqual(len(snapshot["request_sha256"]), 64)
        self.assertEqual(snapshot["schema_name"], "advisor_item_detail_feature")

    @patch("advisor.policy.item_detail.complete")
    def test_any_provider_truncation_is_not_accepted_as_a_feature(self, complete):
        complete.return_value = response(
            '{"feature_id":"mood"}', finish_reason="max_output_tokens",
        )

        selection = select_llm_item_detail_feature(detail_context())

        self.assertEqual(selection["validation_status"], "INVALID")
        self.assertEqual(selection["validation_reason"], "TRUNCATED_OUTPUT")
        self.assertEqual(selection["logical_call_count"], 1)

    @patch("advisor.policy.item_detail.complete")
    def test_book_id_or_repeated_feature_in_output_is_invalid(self, complete):
        complete.return_value = response('{"book_id":"B01","feature_id":"pace"}')
        redirected = select_llm_item_detail_feature(detail_context())
        self.assertEqual(redirected["validation_status"], "INVALID")

        duplicate_context = {
            **detail_context(), "effective_detail_feature_ids": ["pace", "pace"],
        }
        with self.assertRaisesRegex(ValueError, "must not repeat"):
            select_llm_item_detail_feature(duplicate_context)

    def test_empty_d_eff_is_an_invariant_error(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            select_common_item_detail_feature("B01", [])
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            select_llm_item_detail_feature({
                **detail_context(), "effective_detail_feature_ids": [],
            })

    def test_schema_exposes_only_the_disputed_feature(self):
        schema = item_detail_response_schema(["pace", "mood"])
        self.assertEqual(set(schema["properties"]), {"feature_id"})
        self.assertEqual(schema["required"], ["feature_id"])
        self.assertNotIn("book_id", schema["properties"])


if __name__ == "__main__":
    unittest.main()
