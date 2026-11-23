"""Offline end-to-end checks for the A2 Planner → specialist contract.

Every policy in this file is deterministic and local.  The tests therefore
exercise visible session transitions without making an LLM or recommender
request.
"""

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_space import FEATURE_DOMAINS
from session import _initial_session_state, run_advisor_decision, run_user_decisions
from user import User


def make_user(*, revealed=None, acceptance_k=6):
    user = User(
        {feature: values[0] for feature, values in FEATURE_DOMAINS.items()},
        choice_acceptance_k=acceptance_k,
    )
    user.start_session(revealed or {})
    return user


def advisor_state(user):
    state = _initial_session_state("Recommend a book.", {}, user)
    state["initiative"] = "ADVISOR"
    return state


class AdvisorA2TrajectoryValidationTests(unittest.TestCase):
    def test_a_new_ask_opens_one_new_planner_opportunity(self):
        user = make_user()
        state = advisor_state(user)
        calls = []

        def planner(**kwargs):
            calls.append((kwargs["trigger_type"], kwargs["request_reason"]))
            if kwargs["trigger_type"] == "PREFERENCE_RESPONSE":
                return {"action": "STAY_SILENT"}
            return {"action": "PREFERENCE_ELICITATION", "feature_id": "pace"}

        run_advisor_decision(
            state, user, "USER_REQUEST", request_reason="USER_STUCK",
            advisor_policy=planner, print_fn=lambda _: None,
        )
        self.assertTrue(state["last_action_result"]["preference_was_new"])
        self.assertEqual(state["initiative"], "ADVISOR")

        run_advisor_decision(
            state, user, "PREFERENCE_RESPONSE", advisor_policy=planner,
            print_fn=lambda _: None,
        )

        self.assertEqual(calls, [
            ("USER_REQUEST", "USER_STUCK"),
            ("PREFERENCE_RESPONSE", None),
        ])
        self.assertEqual(state["initiative"], "USER")

    def test_b_repeated_ask_returns_to_user_without_auto_chain(self):
        pace = FEATURE_DOMAINS["pace"][0]
        user = make_user(revealed={"pace": [pace]})
        state = advisor_state(user)
        calls = []

        def planner(**kwargs):
            calls.append(kwargs["trigger_type"])
            return {"action": "PREFERENCE_ELICITATION", "feature_id": "pace"}

        run_advisor_decision(
            state, user, "USER_REQUEST", request_reason="USER_STUCK",
            advisor_policy=planner, print_fn=lambda _: None,
        )

        self.assertFalse(state["last_action_result"]["preference_was_new"])
        self.assertEqual(state["initiative"], "USER")
        self.assertEqual(calls, ["USER_REQUEST"])

    def test_invalid_planner_fallback_has_the_user_stuck_refusal_consequence(self):
        user = make_user()
        state = advisor_state(user)

        run_advisor_decision(
            state, user, "USER_REQUEST", request_reason="USER_STUCK",
            advisor_policy=lambda **_: {
                "action": "STAY_SILENT",
                "invalid_selection_fallback": True,
                "selection_origin": "INVALID_PLANNER_FALLBACK",
                "validation_status": "INVALID",
                "validation_reason": "INVALID_JSON",
                "failure_origin": "PLANNER",
                "failure_consequence": "STAY_SILENT",
            },
            print_fn=lambda _: None,
        )
        result = run_user_decisions(state, user, advisor_enabled=True)

        self.assertEqual(result["status"], "ABANDONED")
        self.assertEqual(
            result["last_user_action_result"]["abandonment_reason"],
            "ADVISOR_DECLINED_WHILE_USER_STUCK",
        )
        selected = next(
            event["data"] for event in result["evaluation_events"]
            if event["type"] == "ADVISOR_ACTION_SELECTED"
        )
        self.assertEqual(selected["failure_origin"], "PLANNER")
        self.assertEqual(selected["failure_consequence"], "STAY_SILENT")


if __name__ == "__main__":
    unittest.main()
