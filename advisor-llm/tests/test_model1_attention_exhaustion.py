"""M4: zero willingness closes every new cognitive channel."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from feature_space import FEATURE_DOMAINS
from session import (
    _apply_interaction_effort,
    _next_item_detail_request,
    run_advisor_after_item_detail,
    run_advisor_decision,
    run_user_decisions,
)
from user import User


def _behavior():
    return {
        "episode_horizon_steps": 45,
        "abandonment_reference_steps": 70,
        "abandonment_scale": 1.0,
    }


def _user():
    user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
    user.start_session()
    return user


def _state(*, willingness, consumed, books=None, exposures=None):
    budget = 1 if willingness == 0.0 else 24
    if willingness not in {0.0, 1 / 24, 1.0}:
        raise ValueError("test must specify a Model 1 willingness")
    if willingness == 1 / 24:
        budget = 24
        consumed = 23
    return {
        "status": "RUNNING",
        "initiative": "ADVISOR",
        "books": list(books or []),
        "exposures": list(exposures or []),
        "query_constraints": {},
        "current_query": "Recommend a book.",
        "query_history": ["Recommend a book."],
        "incorporated_query_context": {
            "constraints": {}, "revealed_preferences": {},
        },
        "advisor_state": None,
        "behavior_parameters": _behavior(),
        "search_willingness": willingness,
        "attention_budget": budget,
        "cognitive_units": consumed,
        "user_turns": 0,
        "interaction_effort_units": 0,
        "progress": [],
        "unproductive_steps": 0,
        "evaluation_events": [],
        "canonical_disclosures": {},
        "emitted_query_keys": [],
        "item_detail_candidate_book_ids": [],
        "item_detail_history": [],
    }


class Model1AttentionExhaustionTests(unittest.TestCase):
    def test_zero_willingness_blocks_every_advisor_action_before_policy(self):
        user = _user()
        state = _state(willingness=0.0, consumed=1)
        policy = Mock(side_effect=AssertionError("policy must not be called"))

        result = run_advisor_decision(
            state,
            user,
            trigger_type="RECOMMENDER_RESPONSE",
            advisor_policy=policy,
            print_fn=lambda _: None,
        )

        self.assertIs(result, state)
        policy.assert_not_called()
        self.assertEqual(state["initiative"], "USER")
        self.assertEqual(
            state["evaluation_events"][-1]["type"], "ADVISOR_TURN_BLOCKED",
        )

    def test_last_ask_response_cannot_open_another_advisor_turn(self):
        user = _user()
        state = _state(willingness=1 / 24, consumed=0)
        calls = []

        def ask_policy(**_):
            calls.append("ASK")
            return {"action": "PREFERENCE_ELICITATION", "feature_id": "pace"}

        run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE", advisor_policy=ask_policy,
            print_fn=lambda _: None,
        )
        self.assertEqual(state["search_willingness"], 0.0)
        self.assertEqual(state["initiative"], "ADVISOR")

        run_advisor_decision(
            state, user, "PREFERENCE_RESPONSE", advisor_policy=ask_policy,
            print_fn=lambda _: None,
        )
        self.assertEqual(calls, ["ASK"])
        self.assertEqual(state["initiative"], "USER")

    def test_last_guide_leaves_disclosure_pending_and_cannot_process(self):
        user = _user()
        features = dict(user.latent_preferences)
        book = {
            "book_id": "B01", "title": "Book", "author": "Author",
            "features": features, "advisor_constraint_violations": [],
        }
        exposure = {
            "exposure_id": "E01", "book_id": "B01", "recommender_id": "R1",
            "rank": 1, "request_id": "Q01", "active": True, "seen": False,
            "visible_features": {}, "violated_constraints": [],
        }
        state = _state(
            willingness=1 / 24, consumed=0, books=[book], exposures=[exposure],
        )

        run_advisor_decision(
            state,
            user,
            "RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {
                "action": "GUIDED_REVIEW",
                "feature_id": "",
                "guide_order": ["B01"],
                "guide_feature_ids": {"B01": "pace"},
            },
            print_fn=lambda _: None,
        )
        self.assertEqual(state["search_willingness"], 0.0)
        self.assertEqual(state["canonical_disclosures"]["B01"], {"pace": features["pace"]})

        result = run_user_decisions(state, user, advisor_enabled=True)
        self.assertEqual(result["status"], "ABANDONED")
        self.assertFalse(result["exposures"][0]["seen"])
        self.assertEqual(user.book_states, {})

    def test_forced_choice_does_not_read_a_pending_disclosure(self):
        user = _user()
        user.choice_acceptance_k = 11
        features = dict(user.latent_preferences)
        incorporated = {
            feature: value for feature, value in features.items()
            if feature != "pace"
        }
        user.update_book_evidence("B01", incorporated)
        self.assertEqual(user.evaluate_book("B01"), "SHORTLISTED")
        book = {
            "book_id": "B01", "title": "Book", "author": "Author",
            "features": features, "advisor_constraint_violations": [],
        }
        exposure = {
            "exposure_id": "E01", "book_id": "B01", "recommender_id": "R1",
            "rank": 1, "request_id": "Q01", "active": True, "seen": True,
            "visible_features": incorporated, "violated_constraints": [],
        }
        state = _state(
            willingness=0.0, consumed=1, books=[book], exposures=[exposure],
        )
        state["initiative"] = "USER"
        state["canonical_disclosures"] = {"B01": {"pace": features["pace"]}}

        result = run_user_decisions(state, user, advisor_enabled=False)

        self.assertEqual(
            user.book_states["B01"]["visible_features"], incorporated,
        )
        self.assertEqual(result["canonical_disclosures"]["B01"], {"pace": features["pace"]})
        attempt = next(
            event["data"] for event in result["evaluation_events"]
            if event["type"] == "CHOICE_ATTEMPTED"
        )
        self.assertTrue(attempt["forced_by_attention_exhaustion"])

    def test_query_needing_two_units_is_not_partially_executed(self):
        user = _user()
        user.reveal_preference("pace", user.latent_preferences["pace"])
        state = _state(willingness=1 / 24, consumed=0)

        result = run_advisor_decision(
            state,
            user,
            "USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=lambda **_: {
                "action": "QUERY_REFORMULATION", "feature_id": "pace",
            },
            print_fn=lambda _: None,
        )

        self.assertIs(result, state)
        self.assertEqual(state["current_query"], "Recommend a book.")
        self.assertNotIn("pending_query_key", state)
        self.assertEqual(state["initiative"], "USER")
        self.assertTrue(any(
            event["type"] == "ADVISOR_ACTION_BLOCKED"
            for event in state["evaluation_events"]
        ))

    def test_item_detail_is_unavailable_at_zero_willingness(self):
        user = _user()
        state = _state(willingness=0.0, consumed=1)
        state.update({
            "item_detail_phase": "CHOOSE",
            "item_detail_candidate_book_ids": ["B01"],
            "last_user_action_result": {
                "action": "ITEM_DETAIL_REQUEST",
                "book_id": "B01",
                "detail_decision": {"phase": "CHOOSE"},
            },
        })

        with self.assertRaisesRegex(ValueError, "positive search_willingness"):
            _next_item_detail_request(state, user)
        with self.assertRaisesRegex(ValueError, "positive search_willingness"):
            run_advisor_after_item_detail(state, user)

    def test_attention_ledger_never_exceeds_complete_unit_budget(self):
        state = _state(willingness=1 / 24, consumed=0)
        _apply_interaction_effort(state, 1)
        self.assertEqual(state["cognitive_units"], 24)
        self.assertEqual(state["search_willingness"], 0.0)
        with self.assertRaisesRegex(ValueError, "insufficient attention"):
            _apply_interaction_effort(state, 1)
        self.assertEqual(state["cognitive_units"], 24)


if __name__ == "__main__":
    unittest.main()
