import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_space import FEATURE_DOMAINS
from advisor.policy.fixed_priority import select_fixed_priority_action
from session import run_advisor_decision, run_user_decisions
from user import User


def simulated_user():
    user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
    user.start_session()
    return user


def decision_state():
    return {
        "status": "RUNNING", "initiative": "ADVISOR", "books": [],
        "exposures": [], "query_constraints": {}, "current_query": "Need a thriller",
        "query_history": ["Need a thriller"],
        "incorporated_query_context": {"constraints": {}, "revealed_preferences": {}},
        "advisor_state": None, "user_turns": 0, "progress": [],
        "unproductive_steps": 0,
    }


class AdvisorPolicyInterfaceTests(unittest.TestCase):
    def test_fixed_policy_advances_after_a_completed_advisor_action(self):
        current_state = decision_state()
        current_user = simulated_user()

        first = run_advisor_decision(
            state=current_state,
            user=current_user,
            trigger_type="RECOMMENDER_RESPONSE",
            advisor_policy=select_fixed_priority_action,
        )
        self.assertEqual(first["last_action"], "PREFERENCE_ELICITATION")
        self.assertEqual(first["last_action_result"]["feature_id"], "pace")

        second = run_advisor_decision(
            state=first,
            user=current_user,
            trigger_type="PREFERENCE_RESPONSE",
            advisor_policy=select_fixed_priority_action,
        )
        self.assertEqual(second["last_action"], "GUIDED_REVIEW")

    def test_custom_policy_receives_only_advisor_context(self):
        calls = []

        def policy(**context):
            calls.append(context)
            return {"action": "STAY_SILENT", "policy": "TEST"}

        result = run_advisor_decision(
            state=decision_state(), user=simulated_user(),
            trigger_type="RECOMMENDER_RESPONSE", advisor_policy=policy,
        )
        self.assertEqual(
            calls[0]["valid_actions"],
            [
                "STAY_SILENT",
                "PREFERENCE_ELICITATION",
                "GUIDED_REVIEW",
            ],
        )
        self.assertEqual(
            set(calls[0]),
            {
                "trigger_type", "request_reason", "advisor_context", "model",
                "valid_actions",
            },
        )
        self.assertNotIn("latent_preferences", calls[0]["advisor_context"])
        self.assertEqual(
            set(calls[0]["advisor_context"]["session"]["action_outcomes"]),
            {
                "STAY_SILENT",
                "PREFERENCE_ELICITATION",
                "GUIDED_REVIEW",
                "QUERY_REFORMULATION",
            },
        )
        self.assertEqual(
            [card["action"] for card in calls[0]["advisor_context"]["action_cards"]],
            [
                "STAY_SILENT",
                "PREFERENCE_ELICITATION",
                "GUIDED_REVIEW",
                "ENDORSE_BOOK",
            ],
        )
        self.assertEqual(result["last_action"], "STAY_SILENT")

    def test_session_passes_the_live_trigger_into_silence_projection(self):
        observed = []

        def policy(**context):
            observed.append(context)
            return {"action": "STAY_SILENT"}

        run_advisor_decision(
            state=decision_state(),
            user=simulated_user(),
            trigger_type="USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=policy,
        )

        self.assertEqual(observed[0]["trigger_type"], "USER_REQUEST")
        self.assertEqual(observed[0]["request_reason"], "USER_STUCK")
        silence_card = next(
            card for card in observed[0]["advisor_context"]["action_cards"]
            if card["action"] == "STAY_SILENT"
        )
        projection = silence_card["consequence_projection"]
        self.assertTrue(
            projection["immediate_transition"][
                "advisor_declined_state_recorded"
            ]
        )
        self.assertEqual(
            projection["immediate_transition"]["processing_resume_source"],
            None,
        )

    @patch("session.select_llm_advisor_action")
    def test_llm_never_receives_parameterless_query_action(self, llm_policy):
        """The LLM schema/menu cannot offer policy Query before an exact ASK."""
        llm_policy.return_value = {"action": "STAY_SILENT"}

        run_advisor_decision(
            state=decision_state(),
            user=simulated_user(),
            trigger_type="RECOMMENDER_RESPONSE",
        )

        self.assertNotIn(
            "QUERY_REFORMULATION",
            llm_policy.call_args.kwargs["valid_actions"],
        )
        self.assertNotIn(
            "QUERY_REFORMULATION",
            [
                card["action"]
                for card in llm_policy.call_args.kwargs["advisor_context"][
                    "action_cards"
                ]
            ],
        )

    def test_offline_gate_removes_query_before_a_policy_can_select_it(self):
        user = simulated_user()
        user.reveal_preference("pace", user.latent_preferences["pace"])
        observed = {}

        def policy(**kwargs):
            observed["valid_actions"] = kwargs["valid_actions"]
            return {"action": "STAY_SILENT"}

        run_advisor_decision(
            state=decision_state(),
            user=user,
            trigger_type="USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=policy,
            allow_query_reformulation=False,
        )

        self.assertNotIn("QUERY_REFORMULATION", observed["valid_actions"])

    def test_fixed_records_unavailable_endorsement_and_does_not_repeat_silence(self):
        user = simulated_user()
        state = decision_state()
        state["evaluation_events"] = [
            {
                "type": "ADVISOR_ACTION_COMPLETED",
                "data": {
                    "action": "PREFERENCE_ELICITATION",
                    "selection": {"fixed_cycle_positions_consumed": 1},
                },
            },
            {
                "type": "ADVISOR_ACTION_COMPLETED",
                "data": {
                    "action": "GUIDED_REVIEW",
                    "selection": {"fixed_cycle_positions_consumed": 1},
                },
            },
        ]

        first = run_advisor_decision(
            state=state,
            user=user,
            trigger_type="RECOMMENDER_RESPONSE",
            advisor_policy=select_fixed_priority_action,
        )

        self.assertEqual(first["last_action"], "STAY_SILENT")
        skipped = [
            event["data"]
            for event in first["evaluation_events"]
            if event["type"] == "FIXED_SKIPPED_UNAVAILABLE"
        ]
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["action"], "ENDORSE_BOOK")
        self.assertNotIn("ENDORSE_BOOK", skipped[0]["valid_actions"])

        first["initiative"] = "ADVISOR"
        second = run_advisor_decision(
            state=first,
            user=user,
            trigger_type="RECOMMENDER_RESPONSE",
            advisor_policy=select_fixed_priority_action,
        )
        self.assertEqual(second["last_action"], "PREFERENCE_ELICITATION")

    def test_fixed_uniform_and_custom_policies_receive_the_same_context(self):
        contexts = []

        def capture(**kwargs):
            contexts.append(kwargs["advisor_context"])
            return {
                "action": "STAY_SILENT",
                "feature_id": "",
                "guide_order": [],
            }

        run_advisor_decision(
            state=decision_state(),
            user=simulated_user(),
            trigger_type="RECOMMENDER_RESPONSE",
            advisor_policy=capture,
        )

        with patch("session.select_fixed_priority_action", side_effect=capture) as fixed:
            run_advisor_decision(
                state=decision_state(),
                user=simulated_user(),
                trigger_type="RECOMMENDER_RESPONSE",
                advisor_policy=fixed,
            )

        with patch("session.select_uniform_valid_action", side_effect=capture) as uniform:
            run_advisor_decision(
                state=decision_state(),
                user=simulated_user(),
                trigger_type="RECOMMENDER_RESPONSE",
                advisor_policy=uniform,
            )

        self.assertEqual(contexts[0], contexts[1])
        self.assertEqual(contexts[0], contexts[2])
        self.assertEqual(
            [card["action"] for card in contexts[0]["action_cards"]],
            [
                "STAY_SILENT",
                "PREFERENCE_ELICITATION",
                "GUIDED_REVIEW",
                "ENDORSE_BOOK",
            ],
        )
        self.assertTrue(all(
            "consequence_projection" in card
            for card in contexts[0]["action_cards"]
        ))

    def test_policy_cannot_select_an_action_outside_the_mask(self):
        with self.assertRaisesRegex(ValueError, "selected invalid action"):
            run_advisor_decision(
                state=decision_state(), user=simulated_user(),
                trigger_type="RECOMMENDER_RESPONSE",
                advisor_policy=lambda **_: {"action": "REMOVED_ACTION"},
            )

    @patch("session.get_valid_actions")
    def test_disabled_advisor_leaves_stuck_user_to_abandon(self, valid_actions):
        state = {
            "status": "RUNNING", "initiative": "USER", "exposures": [],
            "item_detail_sequence_active": False,
            "item_detail_candidate_book_ids": [],
            "item_detail_history": [],
            "user_action_history": [], "progress": [],
            "unproductive_steps": 0, "search_willingness": 1.0,
            "pending_progress": None, "user_turns": 0,
        }
        result = run_user_decisions(state, simulated_user(), advisor_enabled=False)
        valid_actions.assert_not_called()
        self.assertEqual(result["status"], "ABANDONED")


if __name__ == "__main__":
    unittest.main()
