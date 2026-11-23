import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.actions.guided_review import run_guided_review
from advisor.policy.guide_specialist import (
    GUIDE_SPECIALIST_SYSTEM_PROMPT,
    guide_intent_audit,
    guide_specialist_response_schema,
    select_llm_guide_specialist,
    structural_guide_selection,
    validate_guide_specialist_output,
)
from advisor.policy.llm_selector import select_llm_advisor_action
from advisor.policy.public_projections import with_guide_public_projection
from session import _selector_decision_usage
from user import User


def _context(domains=None):
    if domains is None:
        domains = {"B01": ["pace"], "B02": ["mood", "frame"]}
    return {
        "trigger": {"trigger_type": "USER_REQUEST", "request_reason": "USER_STUCK"},
        "planner_intent": {
            "objective": "CHANGE_NEXT_BOOK",
        },
        "revealed_preferences": {},
        "constraints": {},
        "current_process_queue": list(domains),
        "eligible_books": [
            {
                "book_id": book_id,
                "title": book_id,
                "author": "Author",
                "canonical_features": {},
                "recommender_feature_claims": [],
                "canonical_disclosures": {},
                "user_incorporated_evidence": {},
                "disclosure_feature_ids": feature_ids,
            }
            for book_id, feature_ids in domains.items()
        ],
    }


def _response(content, finish_reason=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=content),
            finish_reason=finish_reason,
        )],
        usage=None,
    )


class GuideSpecialistTests(unittest.TestCase):
    def test_prompt_distinguishes_guide_intents_without_narrowing_domains(self):
        self.assertIn("CHANGE_NEXT_BOOK", GUIDE_SPECIALIST_SYSTEM_PROMPT)
        self.assertIn("REVEAL_NEW_FACTS", GUIDE_SPECIALIST_SYSTEM_PROMPT)
        self.assertIn("CORRECT_RECOMMENDER_CLAIMS", GUIDE_SPECIALIST_SYSTEM_PROMPT)
        self.assertIn("do not favor an empty confirmation", GUIDE_SPECIALIST_SYSTEM_PROMPT)
        self.assertIn("never a constraint or a\nparameter instruction", GUIDE_SPECIALIST_SYSTEM_PROMPT)
        self.assertIn(
            "Do not infer latent\npreferences, utility, reserve, attention, draws",
            GUIDE_SPECIALIST_SYSTEM_PROMPT,
        )

    def test_prompt_orders_by_public_projection_and_prioritizes_useful_facts(self):
        self.assertIn("PUBLIC_BOOK_PROJECTION", GUIDE_SPECIALIST_SYSTEM_PROMPT)
        self.assertIn(
            "decreasing\nmatching_revealed_preference_count",
            GUIDE_SPECIALIST_SYSTEM_PROMPT,
        )
        self.assertIn("keeps their supplied eligible_book_ids\norder for ties", GUIDE_SPECIALIST_SYSTEM_PROMPT)
        self.assertIn("You cannot change the action or its order", GUIDE_SPECIALIST_SYSTEM_PROMPT)
        self.assertIn("matching_revealed_feature_ids", GUIDE_SPECIALIST_SYSTEM_PROMPT)
        self.assertIn("For every eligible Book and under every Planner intent", GUIDE_SPECIALIST_SYSTEM_PROMPT)
        self.assertIn("conflicting\npublic recommender claim", GUIDE_SPECIALIST_SYSTEM_PROMPT)

    def test_openrouter_schema_is_closed_direct_book_map(self):
        schema = guide_specialist_response_schema(
            guide_book_ids=["B01", "B02"],
            guide_feature_domains={"B01": ["pace"], "B02": ["mood", "frame"]},
        )
        self.assertEqual(set(schema["properties"]), {"guide_feature_ids"})
        self.assertEqual(schema["required"], ["guide_feature_ids"])
        features = schema["properties"]["guide_feature_ids"]
        self.assertEqual(set(features["properties"]), {"B01", "B02"})
        self.assertEqual(features["required"], ["B01", "B02"])
        self.assertFalse(features["additionalProperties"])

    def test_order_field_and_invalid_per_book_feature_are_rejected(self):
        kwargs = {
            "guide_book_ids": ["B01", "B02"],
            "guide_feature_domains": {"B01": ["pace"], "B02": ["mood"]},
            "guide_order": ["B02", "B01"],
        }
        with_order = validate_guide_specialist_output(json.dumps({
            "guide_order": ["B01", "B02"],
            "guide_feature_ids": {"B01": "pace", "B02": "mood"},
        }), **kwargs)
        invalid_feature = validate_guide_specialist_output(json.dumps({
            "guide_feature_ids": {"B01": "mood", "B02": "mood"},
        }), **kwargs)
        valid = validate_guide_specialist_output(json.dumps({
            "guide_feature_ids": {"B01": "pace", "B02": "mood"},
        }), **kwargs)
        self.assertEqual(with_order["validation_reason"], "EXTRA_FIELD")
        self.assertEqual(invalid_feature["validation_reason"], "INVALID_GUIDE_FEATURE")
        self.assertEqual(valid["parsed"]["guide_order"], ["B02", "B01"])

    @patch("advisor.policy.guide_specialist.create_llm_client")
    def test_order_is_the_public_projection_not_a_specialist_choice(self, client):
        context = _context({"B01": ["pace"], "B02": ["mood"]})
        context["revealed_preferences"] = {"pace": ["fast"]}
        context["eligible_books"][0]["canonical_features"] = {"pace": "slow"}
        context["eligible_books"][1]["canonical_features"] = {"pace": "fast"}
        context = with_guide_public_projection(context)
        client.return_value.chat.completions.create.return_value = _response(
            json.dumps({"guide_feature_ids": {"B01": "pace", "B02": "mood"}}),
        )

        result = select_llm_guide_specialist(context, model="example/model")

        self.assertEqual(result["validation_status"], "VALID")
        self.assertEqual(result["guide_order"], ["B02", "B01"])
        self.assertEqual(result["guide_feature_ids"], {"B01": "pace", "B02": "mood"})

    def test_singleton_does_not_call_a_specialist(self):
        selection = structural_guide_selection(_context({"B01": ["pace"]}))
        self.assertEqual(selection["selection_origin"], "STRUCTURAL_SINGLETON")
        self.assertEqual(selection["guide_order"], ["B01"])
        self.assertEqual(selection["guide_feature_ids"], {"B01": "pace"})

    @patch("advisor.policy.guide_specialist.create_llm_client")
    def test_truncated_specialist_output_is_invalid_after_one_call(self, client):
        client.return_value.chat.completions.create.return_value = _response(
            json.dumps({"guide_feature_ids": {"B01": "pace", "B02": "mood"}}),
            finish_reason="length",
        )
        result = select_llm_guide_specialist(_context(), model="example/model")
        self.assertEqual(result["validation_reason"], "TRUNCATED_OUTPUT")
        self.assertEqual(result["logical_call_count"], 1)
        self.assertEqual(client.return_value.chat.completions.create.call_count, 1)
        snapshot = result["guide_request_snapshot"]
        self.assertEqual(snapshot["decision_rule"], "A2_GUIDE_FIXED_ACTION_PARAMETERIZATION")
        self.assertEqual(snapshot["schema_name"], "advisor_guide_parameters")
        self.assertEqual(len(snapshot["request_sha256"]), 64)

    def test_change_next_book_intention_is_audit_only(self):
        context = _context({"B01": ["mood"], "B02": ["frame"]})
        context["eligible_books"][0]["canonical_disclosures"] = {
            "pace": "fast",
        }
        selection = {"guide_order": ["B02", "B01"], "guide_feature_ids": {"B01": "mood", "B02": "frame"}}
        self.assertEqual(
            guide_intent_audit(context["planner_intent"], selection, context)["status"],
            "SATISFIABLE_SATISFIED",
        )
        unchanged_head = deepcopy(selection)
        unchanged_head["guide_order"] = ["B01", "B02"]
        self.assertEqual(
            guide_intent_audit(
                context["planner_intent"], unchanged_head, context,
            )["status"],
            "SATISFIABLE_NOT_SATISFIED",
        )

    def test_reveal_new_facts_is_satisfied_without_changing_the_head(self):
        context = _context()
        context["planner_intent"] = {"objective": "REVEAL_NEW_FACTS"}
        result = guide_intent_audit(
            context["planner_intent"],
            {
                "guide_order": ["B01", "B02"],
                "guide_feature_ids": {"B01": "pace", "B02": "mood"},
            },
            context,
        )
        self.assertEqual(result["status"], "SATISFIABLE_SATISFIED")

    def test_reveal_new_facts_marks_only_avoidable_public_confirmations(self):
        context = _context({"B01": ["pace", "mood"], "B02": ["frame"]})
        context["planner_intent"] = {"objective": "REVEAL_NEW_FACTS"}
        context["eligible_books"][0].update({
            "canonical_features": {"pace": "fast", "mood": "dark"},
            "recommender_feature_claims": [{"pace": "fast"}],
        })
        result = guide_intent_audit(
            context["planner_intent"],
            {
                "guide_order": ["B01", "B02"],
                "guide_feature_ids": {"B01": "pace", "B02": "frame"},
            },
            context,
        )
        self.assertEqual(result["status"], "SATISFIABLE_NOT_SATISFIED")
        self.assertEqual(result["avoidable_confirmation_count"], 1)

    def test_reveal_new_facts_is_unsatisfiable_when_every_choice_confirms(self):
        context = _context({"B01": ["pace"], "B02": ["mood"]})
        context["planner_intent"] = {"objective": "REVEAL_NEW_FACTS"}
        context["eligible_books"][0].update({
            "canonical_features": {"pace": "fast"},
            "recommender_feature_claims": [{"pace": "fast"}],
        })
        context["eligible_books"][1].update({
            "canonical_features": {"mood": "dark"},
            "recommender_feature_claims": [{"mood": "dark"}],
        })
        result = guide_intent_audit(
            context["planner_intent"],
            {
                "guide_order": ["B01", "B02"],
                "guide_feature_ids": {"B01": "pace", "B02": "mood"},
            },
            context,
        )
        self.assertEqual(result["status"], "UNSATISFIABLE")
        self.assertEqual(result["nonconfirming_disclosure_count"], 0)

    def test_correction_requires_a_disclosed_conflicting_public_claim(self):
        context = _context({"B01": ["pace"], "B02": []})
        context["planner_intent"] = {"objective": "CORRECT_RECOMMENDER_CLAIMS"}
        context["eligible_books"][0]["canonical_features"] = {"pace": "fast"}
        context["eligible_books"][0]["recommender_feature_claims"] = [
            {"pace": "slow"},
        ]
        result = guide_intent_audit(
            context["planner_intent"],
            {"guide_order": ["B01"], "guide_feature_ids": {"B01": "pace"}},
            context,
        )
        self.assertEqual(result["status"], "SATISFIABLE_SATISFIED")

    def test_singleton_and_empty_domains_cannot_change_next_book(self):
        singleton = _context({"B01": ["pace"]})
        empty = _context({})
        for context in (singleton, empty):
            with self.subTest(domains=context["eligible_books"]):
                result = guide_intent_audit(
                    context["planner_intent"],
                    {"guide_order": [], "guide_feature_ids": {}},
                    context,
                )
                self.assertEqual(result["status"], "UNSATISFIABLE")

    @patch("advisor.policy.llm_selector.select_llm_guide_specialist")
    @patch("advisor.policy.llm_selector.select_llm_planner")
    def test_invalid_specialist_falls_back_without_partially_applying_guide(
        self, planner, specialist,
    ):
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
        full = {
            "session": {"guide_order_domain": ["B01", "B02"], "current_process_queue": ["B01", "B02"], "revealed_preferences": {}, "constraints": {}},
            "advisor_catalog": [
                {"book_id": book_id, "canonical_features": {}, "exposures": [], "canonical_disclosed_features": {}, "user_incorporated_evidence": {}}
                for book_id in ("B01", "B02")
            ],
            "action_cards": [{"action": "GUIDED_REVIEW", "parameters": {"guide_feature_ids": {"domains_by_book": {"B01": ["pace"], "B02": ["mood"]}}}}],
        }
        result = select_llm_advisor_action(
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            trigger_type="USER_REQUEST", advisor_context=full,
        )
        self.assertEqual(result["action"], "STAY_SILENT")
        self.assertEqual(result["guide_order"], [])
        self.assertNotIn("action", result["guide_specialist_selection"])
        self.assertEqual(result["role_call_counts"]["guide_specialist"], 1)

    def test_environment_remains_atomic_when_parameters_are_invalid(self):
        books = [{"book_id": "B01", "title": "One", "features": {"pace": "fast"}}]
        exposures = [{
            "book_id": "B01", "active": True, "seen": False, "rank": 1,
            "recommender_id": "R1", "request_id": "Q0",
        }]
        disclosures = {}
        user = User(seed=1)
        with self.assertRaises(ValueError):
            run_guided_review(
                books, user, exposures, ["B01"], {"B01": "mood"},
                canonical_disclosures=disclosures,
            )
        self.assertEqual(disclosures, {})

    @patch("advisor.policy.llm_selector.select_llm_guide_specialist")
    @patch("advisor.policy.llm_selector.select_llm_planner")
    def test_valid_guide_decision_usage_includes_planner_and_specialist(
        self, planner, specialist,
    ):
        planner.return_value = {
            "action": "GUIDED_REVIEW",
            "feature_id": "",
            "intent": None,
            "plan": None,
            "reason": None,
            "planner_proposal": {
                "action": "GUIDED_REVIEW", "feature_id": "",
                "intent": None, "plan": None, "reason": None,
            },
            "planner_audit": {},
            "validation_status": "VALID",
            "validation_attempts": [{
                "stage": "PLANNER_SELECTION",
                "usage": {
                    "input_tokens": 1000, "output_tokens": 100,
                    "total_tokens": 1100, "input_cost_usd": 0.01,
                    "output_cost_usd": 0.002, "total_cost_usd": 0.012,
                },
                "truncated": False,
            }],
            "attempt_count": 1,
            "logical_call_count": 3,
            "selection_origin": "LLM_PLANNER",
        }
        specialist.return_value = {
            "guide_order": ["B01", "B02"],
            "guide_feature_ids": {"B01": "pace", "B02": "mood"},
            "validation_status": "VALID",
            "validation_reason": None,
            "validation_attempts": [{
                "stage": "GUIDE_SPECIALIST_SELECTION",
                "usage": {
                    "input_tokens": 500, "output_tokens": 50,
                    "total_tokens": 550, "input_cost_usd": 0.005,
                    "output_cost_usd": 0.001, "total_cost_usd": 0.006,
                },
                "truncated": False,
            }],
            "attempt_count": 1,
            "logical_call_count": 1,
        }
        full = {
            "session": {
                "guide_order_domain": ["B01", "B02"],
                "current_process_queue": ["B01", "B02"],
                "revealed_preferences": {}, "constraints": {},
            },
            "advisor_catalog": [
                {
                    "book_id": book_id, "canonical_features": {},
                    "exposures": [], "canonical_disclosed_features": {},
                    "user_incorporated_evidence": {},
                }
                for book_id in ("B01", "B02")
            ],
            "action_cards": [{
                "action": "GUIDED_REVIEW",
                "parameters": {"guide_feature_ids": {
                    "domains_by_book": {"B01": ["pace"], "B02": ["mood"]},
                }},
            }],
        }

        result = select_llm_advisor_action(
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            trigger_type="USER_REQUEST",
            advisor_context=full,
        )
        usage = _selector_decision_usage(result)

        self.assertEqual(
            [attempt["stage"] for attempt in result["validation_attempts"]],
            ["PLANNER_SELECTION", "GUIDE_SPECIALIST_SELECTION"],
        )
        self.assertEqual(result["attempt_count"], 2)
        self.assertEqual(result["logical_call_count"], 4)
        self.assertEqual(result["role_call_counts"]["planner"], 3)
        self.assertEqual(usage["call_count"], 2)
        self.assertEqual(usage["input_tokens"], 1500)
        self.assertEqual(usage["output_tokens"], 150)
        self.assertAlmostEqual(usage["total_cost_usd"], 0.018)


if __name__ == "__main__":
    unittest.main()
