"""Executable specification for the active Advisor A2 role split.

These tests cover the Planner → specialist production contract and do not
introduce an alternate execution path.
"""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.policy.item_detail import item_detail_response_schema
from advisor.advisor_context import build_planner_context
from advisor.policy.llm_selector import (
    PLANNER_SYSTEM_PROMPT,
    _selector_messages,
    planner_response_schema,
    select_llm_advisor_action,
    validate_planner_output,
)


def _advisor_context(*, stale_internal_record=False):
    session = {
        "current_process_queue": ["B01", "B02"],
        "guide_order_domain": ["B01", "B02"],
        "planning_facts": {
            "unincorporated_public_context": {
                "constraints": {},
                "revealed_preferences": {},
            },
        },
        "action_outcomes": {},
    }
    if stale_internal_record:
        session["previous_planner_intent"] = {
            "objective": "old objective",
            "basis_feature_ids": ["pace"],
            "basis_book_ids": ["B01"],
        }
        session["previous_planner_plan"] = {"obsolete": True}
        session["previous_planner_reason"] = "old private deliberation"
    return {
        "session": session,
        "advisor_catalog": [
            {
                "book_id": book_id,
                "hard_constraint_violations": [],
                "exposures": [{
                    "exposure_id": f"E{index:02d}",
                    "active": True,
                    "processed": False,
                    "rank": index,
                    "recommender_id": "R1",
                    "request_id": "Q0",
                    "presented_features": {},
                }],
                "canonical_features": {
                    "pace": "fast" if book_id == "B01" else "slow",
                },
                "user_incorporated_evidence": {},
                "advisor_reference_corrections": {},
            }
            for index, book_id in enumerate(("B01", "B02"), start=1)
        ],
        "action_cards": [
            {"action": "STAY_SILENT", "parameters": {}, "transition": {}},
            {
                "action": "PREFERENCE_ELICITATION",
                "parameters": {"feature_id": {"allowed_values": ["pace"]}},
                "transition": {},
            },
            {
                "action": "GUIDED_REVIEW",
                "parameters": {
                    "guide_order": {
                        "must_be_permutation_of_active_book_ids": True,
                    },
                    "guide_feature_ids": {
                        "domains_by_book": {
                            "B01": ["pace"],
                            "B02": ["mood"],
                        },
                    },
                },
                "transition": {},
            },
            {
                "action": "QUERY_REFORMULATION",
                "parameters": {"feature_id": {"allowed_values": ["pace"]}},
                "transition": {},
            },
        ],
    }


def _response(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=content),
            finish_reason=None,
        )],
        usage=None,
    )


class AdvisorA2ContractSpecificationTests(unittest.TestCase):
    def test_principal_prompts_describe_common_item_detail_rule_without_replace(self):
        from advisor.policy import llm_selector

        self.assertIn("common deterministic environment rule", PLANNER_SYSTEM_PROMPT)
        self.assertNotIn("ITEM_DETAIL specialist", PLANNER_SYSTEM_PROMPT)
        self.assertNotIn(".replace(", Path(llm_selector.__file__).read_text())

    """Target tests.  A1 is expected to fail them until A2 is implemented."""

    def test_planner_schema_excludes_guide_parameters(self):
        """The Planner chooses action/intent/plan, never Guide parameters."""
        schema = planner_response_schema(
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            feature_ids=["pace"],
            query_feature_ids=["pace"],
        )
        self.assertEqual(
            set(schema["properties"]),
            {"selection", "intent", "plan", "reason"},
        )
        self.assertNotIn("guide_order", schema["properties"])
        self.assertNotIn("guide_feature_ids", schema["properties"])

    def test_guide_action_is_valid_without_parameters_in_planner_proposal(self):
        """Guide parameters are validated only after the Planner's action."""
        result = validate_planner_output(
            json.dumps({
                "selection": {"action": "GUIDED_REVIEW", "feature_id": ""},
                "reason": "The queue is the public bottleneck.",
                "intent": {
                    "objective": "CHANGE_NEXT_BOOK",
                },
                "plan": {
                    "public_bottleneck": "QUEUE_ORDERING",
                    "contingencies": [],
                },
            }),
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            feature_ids=["pace"],
            query_feature_ids=["pace"],
            book_ids=["B01", "B02"],
        )
        self.assertEqual(result["validation_status"], "VALID")
        self.assertNotIn("guide_order", result["parsed"])
        self.assertNotIn("guide_feature_ids", result["parsed"])

    def test_item_detail_specialist_schema_has_only_feature_parameter(self):
        """The requested Book comes from the environment, never the specialist."""
        schema = item_detail_response_schema(["pace", "mood"])
        self.assertEqual(set(schema["properties"]), {"feature_id"})
        self.assertEqual(schema["required"], ["feature_id"])
        self.assertNotIn("book_id", schema["properties"])

    def test_previous_plan_and_intent_cannot_reenter_a_later_planner_context(self):
        """A2 deliberation is decision-local, not conversation memory."""
        advisor_context = _advisor_context(stale_internal_record=True)
        advisor_context["session"].update({
            "intent": {"objective": "CHANGE_NEXT_BOOK"},
            "plan": {"public_bottleneck": "QUEUE_ORDERING"},
            "reason": "Internal explanation.",
        })
        messages = _selector_messages({
            "turn": {"trigger_type": "USER_REQUEST", "request_reason": None},
            "advisor_context": build_planner_context(advisor_context),
        })
        serialized = json.dumps(messages, ensure_ascii=False)
        self.assertNotIn("previous_planner_intent", serialized)
        self.assertNotIn("previous_planner_plan", serialized)
        self.assertNotIn("previous_planner_reason", serialized)
        self.assertNotIn("Internal explanation.", serialized)

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_main_llm_path_uses_only_the_planner_for_a_non_guide_action(self, client):
        planner = {
            "selection": {"action": "PREFERENCE_ELICITATION", "feature_id": "pace"},
            "reason": "Ask the only available preference.",
            "intent": None,
            "plan": {
                "public_bottleneck": "MISSING_PREFERENCE",
                "contingencies": [],
            },
        }
        client.return_value.chat.completions.create.return_value = _response(
            json.dumps(planner)
        )

        result = select_llm_advisor_action(
            valid_actions=["STAY_SILENT", "PREFERENCE_ELICITATION"],
            trigger_type="USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_context=_advisor_context(),
            model="example/model",
        )

        self.assertEqual(result["action"], "PREFERENCE_ELICITATION")
        self.assertEqual(result["feature_id"], "pace")
        self.assertEqual(client.return_value.chat.completions.create.call_count, 2)
        self.assertEqual(result["role_call_counts"]["planner"], 2)

    @patch("advisor.policy.llm_selector.select_llm_guide_specialist")
    @patch("advisor.policy.llm_selector.select_llm_planner")
    def test_guide_specialist_cannot_change_the_planner_action(
        self, planner, specialist,
    ):
        """The Guide specialist owns only Guide order/features for this decision."""
        intent = {
            "objective": "CHANGE_NEXT_BOOK",
        }
        planner.return_value = {
            "action": "GUIDED_REVIEW", "feature_id": "", "intent": intent,
            "plan": None, "reason": None, "planner_proposal": {
                "action": "GUIDED_REVIEW", "feature_id": "", "intent": intent,
                "plan": None, "reason": None,
            }, "planner_audit": {}, "validation_status": "VALID",
            "validation_attempts": [], "attempt_count": 1,
            "logical_call_count": 1, "selection_origin": "LLM_PLANNER",
        }
        specialist.return_value = {
            "validation_status": "VALID", "validation_reason": None,
            "guide_order": ["B02", "B01"],
            "guide_feature_ids": {"B01": "pace", "B02": "mood"},
            "validation_attempts": [], "attempt_count": 1,
            "logical_call_count": 1,
        }
        result = select_llm_advisor_action(
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            trigger_type="USER_REQUEST",
            advisor_context=_advisor_context(),
        )
        specialist = result["guide_specialist_selection"]
        self.assertNotIn("action", specialist)
        self.assertEqual(result["action"], result["planner_proposal"]["action"])
        self.assertEqual(
            specialist["received_intent"],
            result["planner_proposal"]["intent"],
        )

    @patch("advisor.policy.llm_selector.select_llm_guide_specialist")
    @patch("advisor.policy.llm_selector.select_llm_planner")
    def test_role_call_budget_is_recorded_per_decision(self, planner, specialist):
        """Each role is called zero or once; a Guide gets Planner + specialist."""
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
            "validation_status": "VALID", "validation_reason": None,
            "guide_order": ["B02", "B01"],
            "guide_feature_ids": {"B01": "pace", "B02": "mood"},
            "validation_attempts": [], "attempt_count": 1,
            "logical_call_count": 1,
        }
        result = select_llm_advisor_action(
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            trigger_type="USER_REQUEST",
            advisor_context=_advisor_context(),
        )
        self.assertEqual(result["role_call_counts"], {
            "planner": 1,
            "guide_specialist": 1,
            "item_detail_specialist": 0,
        })


if __name__ == "__main__":
    unittest.main()
