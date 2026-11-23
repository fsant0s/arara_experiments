import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from completion import LlmRequestTimeoutError
from advisor.policy.guide_specialist import select_llm_guide_specialist
from advisor.policy.item_detail import select_llm_item_detail_feature
from advisor.policy.llm_selector import select_llm_advisor_action, select_llm_planner


def context():
    return {
        "session": {
            "guide_order_domain": ["B01", "B02"],
            "current_process_queue": ["B01", "B02"],
            "revealed_preferences": {}, "constraints": {},
        },
        "advisor_catalog": [
            {
                "book_id": book_id, "title": book_id, "author": "A",
                "canonical_features": {}, "exposures": [],
                "canonical_disclosed_features": {},
                "user_incorporated_evidence": {},
            }
            for book_id in ("B01", "B02")
        ],
        "action_cards": [{
            "action": "GUIDED_REVIEW",
            "parameters": {"guide_feature_ids": {"domains_by_book": {
                "B01": ["pace"], "B02": ["mood"],
            }}},
        }],
    }


def guide_context():
    return {
        "trigger": {"trigger_type": "USER_REQUEST", "request_reason": "USER_STUCK"},
        "planner_intent": None,
        "revealed_preferences": {},
        "constraints": {},
        "current_process_queue": ["B01"],
        "eligible_books": [{
            "book_id": "B01", "title": "B01", "author": "A",
            "canonical_features": {}, "recommender_feature_claims": [],
            "canonical_disclosures": {}, "user_incorporated_evidence": {},
            "disclosure_feature_ids": ["pace", "mood"],
        }],
    }


class AdvisorFailureContractTests(unittest.TestCase):
    @patch("advisor.policy.llm_selector.select_llm_planner")
    def test_invalid_planner_has_one_same_fallback_in_each_user_trigger(self, planner):
        planner.return_value = {
            "action": "STAY_SILENT", "feature_id": "", "intent": None,
            "plan": None, "reason": None, "planner_proposal": None,
            "planner_audit": {}, "validation_status": "INVALID",
            "validation_reason": "INVALID_JSON", "validation_attempts": [],
            "attempt_count": 1, "logical_call_count": 1,
            "invalid_selection_fallback": True,
            "selection_origin": "INVALID_PLANNER_FALLBACK",
        }
        for request_reason in ("USER_STUCK", "USER_PAUSED", "CHOICE_FAILED"):
            with self.subTest(request_reason=request_reason):
                selection = select_llm_advisor_action(
                    valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
                    trigger_type="USER_REQUEST", request_reason=request_reason,
                    advisor_context=context(),
                )
                self.assertEqual(selection["action"], "STAY_SILENT")
                self.assertEqual(selection["selection_origin"], "INVALID_PLANNER_FALLBACK")
                self.assertEqual(selection["failure_origin"], "PLANNER")
                self.assertEqual(selection["failure_consequence"], "STAY_SILENT")

    @patch("advisor.policy.llm_selector.select_llm_guide_specialist")
    @patch("advisor.policy.llm_selector.select_llm_planner")
    def test_invalid_guide_never_executes_partially(self, planner, specialist):
        planner.return_value = {
            "action": "GUIDED_REVIEW", "feature_id": "", "intent": None,
            "plan": None, "reason": None, "planner_proposal": {
                "action": "GUIDED_REVIEW", "feature_id": "", "intent": None,
                "plan": None, "reason": None,
            }, "planner_audit": {}, "validation_status": "VALID",
            "validation_attempts": [], "attempt_count": 1,
            "logical_call_count": 1, "selection_origin": "LLM_PLANNER",
        }
        specialist.return_value = {
            "validation_status": "INVALID", "validation_reason": "INVALID_GUIDE_FEATURE",
            "guide_order": [], "guide_feature_ids": {}, "validation_attempts": [],
            "attempt_count": 1, "logical_call_count": 1,
        }
        selection = select_llm_advisor_action(
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            trigger_type="USER_REQUEST", request_reason="USER_STUCK",
            advisor_context=context(),
        )
        self.assertEqual(selection["action"], "STAY_SILENT")
        self.assertEqual(selection["guide_order"], [])
        self.assertEqual(selection["failure_origin"], "GUIDE_SPECIALIST")
        self.assertEqual(selection["failure_consequence"], "STAY_SILENT")

    @patch("advisor.policy.item_detail.complete")
    def test_invalid_item_detail_is_unanswered_not_a_transport_error(self, complete):
        complete.return_value = type("Response", (), {
            "choices": [type("Choice", (), {
                "message": type("Message", (), {"content": "NONE"})(),
                "finish_reason": None,
            })()], "usage": None,
        })()
        selection = select_llm_item_detail_feature({
            "book": {"book_id": "B03"},
            "effective_detail_feature_ids": ["pace", "mood"],
        })
        self.assertEqual(selection["validation_reason"], "REFUSAL")
        self.assertEqual(selection["failure_origin"], "ITEM_DETAIL_SPECIALIST")
        self.assertEqual(selection["failure_consequence"], "UNANSWERED")
        self.assertEqual(selection["logical_call_count"], 1)

    @patch("advisor.policy.llm_selector.complete", side_effect=LlmRequestTimeoutError("timeout"))
    def test_transport_error_propagates_instead_of_falling_back(self, _complete):
        with self.assertRaises(LlmRequestTimeoutError):
            select_llm_planner(
                valid_actions=["STAY_SILENT"], trigger_type="USER_REQUEST",
                request_reason="USER_STUCK", advisor_context=context(),
            )

    @patch(
        "advisor.policy.guide_specialist.complete",
        side_effect=LlmRequestTimeoutError("timeout"),
    )
    def test_guide_specialist_timeout_propagates_instead_of_falling_back(
        self, _complete,
    ):
        with self.assertRaises(LlmRequestTimeoutError):
            select_llm_guide_specialist(guide_context())

    @patch(
        "advisor.policy.item_detail.complete",
        side_effect=LlmRequestTimeoutError("timeout"),
    )
    def test_item_detail_specialist_timeout_propagates_instead_of_forcing(
        self, _complete,
    ):
        with self.assertRaises(LlmRequestTimeoutError):
            select_llm_item_detail_feature({
                "requested_book": {"book_id": "B03"},
                "book": {
                    "book_id": "B03", "title": "B03", "author": "A",
                    "canonical_features": {},
                    "user_incorporated_evidence": {},
                    "canonical_disclosures": {},
                },
                "revealed_preferences": {},
                "effective_detail_feature_ids": ["pace", "mood"],
            })


if __name__ == "__main__":
    unittest.main()
