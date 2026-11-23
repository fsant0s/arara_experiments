import sys
import unittest
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_space import FEATURE_DOMAINS
from advisor.actions.guided_review import run_guided_review
from advisor.canonical_evidence import undisclosed_feature_ids
from advisor.actions.preference_elicitation import run_preference_elicitation
from session import (
    _apply_interaction_effort,
    _reuse_current_recommender_response,
    _send_reformulated_request,
    run_advisor_decision,
    run_user_decisions,
)
from user import User


def user():
    result = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
    result.start_session()
    return result


def state():
    return {
        "status": "RUNNING", "initiative": "ADVISOR", "books": [], "exposures": [],
        "query_constraints": {}, "current_query": "Recommend a novel.",
        "query_history": ["Recommend a novel."], "advisor_state": None,
        "incorporated_query_context": {"constraints": {}, "revealed_preferences": {}},
        "user_turns": 0, "progress": [], "unproductive_steps": 0,
        "attention_budget": 24, "cognitive_units": 0,
        "search_willingness": 1.0,
    }


class SessionTests(unittest.TestCase):
    def test_structured_plan_is_recorded_but_never_auto_executes(self):
        plan = {
            "public_bottleneck": "MISSING_PREFERENCE",
            "certain_effect": "RECORD_SELECTED_PREFERENCE_AND_PRESERVE_QUEUE",
            "conditional_effect": "USER_RESPONSE_REOPENS_ADVISOR_DECISION",
            "continuation_after_observation": {
                "observation": "PREFERENCE_RESPONSE",
                "next_step": "REASSESS_FROM_UPDATED_PUBLIC_STATE",
            },
            "comparison_to_stay_silent": "ACTION_HAS_DISTINCT_PUBLIC_EFFECT",
        }
        proposal = {
            "action": "PREFERENCE_ELICITATION",
            "feature_id": "pace",
            "guide_order": [],
            "reason": "Ask one preference before a later decision.",
            "plan": plan,
        }
        result = run_advisor_decision(
            state(),
            user(),
            trigger_type="RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {
                "action": "PREFERENCE_ELICITATION",
                "feature_id": "pace",
                "guide_order": [],
                "plan": plan,
                "planner_proposal": proposal,
                "final_selection_source": "PLANNER_PROPOSAL",
            },
            print_fn=lambda _: None,
        )

        selected = [
            event for event in result["evaluation_events"]
            if event["type"] == "ADVISOR_ACTION_SELECTED"
        ]
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["data"]["planner_plan"], plan)
        self.assertEqual(selected[0]["data"]["planner_proposal"], proposal)
        self.assertEqual(
            selected[0]["data"]["final_selection_source"],
            "PLANNER_PROPOSAL",
        )
        self.assertEqual(result["last_action"], "PREFERENCE_ELICITATION")
        self.assertEqual(result["initiative"], "ADVISOR")

    def test_trace_records_planner_final_action(self):
        plan = {
            "public_bottleneck": "MISSING_PREFERENCE",
            "certain_effect": "RECORD_SELECTED_PREFERENCE_AND_PRESERVE_QUEUE",
            "conditional_effect": "USER_RESPONSE_REOPENS_ADVISOR_DECISION",
            "continuation_after_observation": {
                "observation": "PREFERENCE_RESPONSE",
                "next_step": "REASSESS_FROM_UPDATED_PUBLIC_STATE",
            },
            "comparison_to_stay_silent": "ACTION_HAS_DISTINCT_PUBLIC_EFFECT",
        }
        planner_proposal = {
            "action": "PREFERENCE_ELICITATION",
            "feature_id": "mood",
            "guide_order": [],
            "reason": "Planner asks pace.",
            "plan": plan,
        }
        result = run_advisor_decision(
            state(),
            user(),
            trigger_type="USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=lambda **_: {
                "action": "PREFERENCE_ELICITATION",
                "feature_id": "mood",
                "guide_order": [],
                "reason": "Planner asks mood.",
                "plan": plan,
                "planner_proposal": planner_proposal,
                "final_selection_source": "PLANNER",
            },
            print_fn=lambda _: None,
        )
        selected = next(
            event["data"] for event in result["evaluation_events"]
            if event["type"] == "ADVISOR_ACTION_SELECTED"
        )
        self.assertEqual(selected["planner_proposal"], planner_proposal)
        self.assertEqual(selected["planner_plan"], plan)
        self.assertEqual(selected["final_selection"]["feature_id"], "mood")
        self.assertEqual(
            selected["final_selection_source"],
            "PLANNER",
        )
        self.assertEqual(result["interaction_effort_units"], 1)

    def test_repeated_preference_remains_a_valid_executable_action(self):
        current_state = state()
        current_user = user()
        current_user.reveal_preference("pace", "slow")

        result = run_advisor_decision(
            current_state,
            current_user,
            trigger_type="RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {
                "action": "PREFERENCE_ELICITATION",
                "feature_id": "pace",
                "guide_order": [],
            },
            print_fn=lambda _: None,
        )

        self.assertEqual(result["last_action"], "PREFERENCE_ELICITATION")
        self.assertEqual(result["initiative"], "USER")
        self.assertIsNone(result.get("pending_advisor_trigger"))

    def test_new_preference_reopens_advisor_with_preference_response_only(self):
        result = run_advisor_decision(
            state(),
            user(),
            trigger_type="RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {
                "action": "PREFERENCE_ELICITATION",
                "feature_id": "pace",
                "guide_order": [],
            },
            print_fn=lambda _: None,
        )

        self.assertEqual(result["initiative"], "ADVISOR")
        self.assertEqual(result.get("pending_advisor_trigger"), "PREFERENCE_RESPONSE")

    def test_attention_ledger_reaches_exact_zero_without_float_residue(self):
        current_state = state()
        current_state.update({
            "behavior_parameters": {
                "episode_horizon_steps": 45,
                "abandonment_reference_steps": 70,
                "abandonment_scale": 1.0,
            },
            "search_willingness": 1.0,
            "attention_budget": 24,
            "cognitive_units": 0,
        })

        for _ in range(23):
            _apply_interaction_effort(current_state, 1)
        self.assertGreater(current_state["search_willingness"], 0.0)

        _apply_interaction_effort(current_state, 1)
        self.assertEqual(current_state["search_willingness"], 0.0)
        self.assertEqual(current_state["cognitive_units"], 24)

    def test_attention_ledger_migrates_a_float_residue_to_zero(self):
        current_state = state()
        current_state.update({
            "behavior_parameters": {
                "episode_horizon_steps": 45,
                "abandonment_reference_steps": 70,
                "abandonment_scale": 1.0,
            },
            "search_willingness": 0.0,
            "attention_budget": 24,
            "cognitive_units": 24,
        })

        _apply_interaction_effort(current_state, 0)

        self.assertEqual(current_state["cognitive_units"], 24)
        self.assertEqual(current_state["search_willingness"], 0.0)

    def test_choice_failure_gives_advisor_one_opportunity_then_ends_without_unseen_books(self):
        current_user = user()
        features = dict(current_user.latent_preferences)
        features["pace"] = next(
            value for value in FEATURE_DOMAINS["pace"]
            if value != current_user.latent_preferences["pace"]
        )
        current_user.update_book_evidence("B01", features)
        current_user.evaluate_book("B01")
        current_user.choice_acceptance_k = 11
        current_state = state()
        current_state.update({
            "initiative": "USER",
            "books": [{
                "book_id": "B01", "title": "Book", "author": "Author",
                "features": features, "advisor_constraint_violations": [],
            }],
            "exposures": [{
                "exposure_id": "E01", "book_id": "B01", "recommender_id": "R1",
                "rank": 1, "request_id": "Q01", "active": True, "seen": True,
                "visible_features": features, "violated_constraints": [],
            }],
        })

        result = run_user_decisions(
            current_state,
            current_user,
            advisor_enabled=True,
        )

        self.assertEqual(result["initiative"], "ADVISOR")
        self.assertEqual(result["last_user_action"], "CHOICE_FAILED")
        queue_before_advisor = result.get("guided_review_order")
        evidence_before_advisor = current_user.book_states["B01"]["visible_features"].copy()
        effort_before_advisor = result.get("interaction_effort_units", 0)
        willingness_before_advisor = result.get("search_willingness")
        advisor_contexts = []

        def silent_policy(**kwargs):
            advisor_contexts.append(kwargs["advisor_context"])
            return {"action": "STAY_SILENT"}

        result = run_advisor_decision(
            result,
            current_user,
            trigger_type="USER_REQUEST",
            request_reason="CHOICE_FAILED",
            advisor_policy=silent_policy,
            print_fn=lambda _: None,
        )
        silence_projection = next(
            card["consequence_projection"]
            for card in advisor_contexts[0]["action_cards"]
            if card["action"] == "STAY_SILENT"
        )
        self.assertEqual(result["initiative"], "NONE")
        self.assertEqual(result["status"], "ABANDONED")
        self.assertEqual(
            silence_projection["immediate_transition"]["status"],
            "ABANDONED",
        )
        self.assertEqual(
            silence_projection["immediate_transition"]["abandonment_reason"],
            "ADVISOR_DECLINED_AFTER_CHOICE_FAILED_NO_UNSEEN",
        )
        self.assertEqual(result.get("guided_review_order"), queue_before_advisor)
        self.assertEqual(
            current_user.book_states["B01"]["visible_features"],
            evidence_before_advisor,
        )
        self.assertEqual(
            result["last_action_result"]["interaction_effort_units"], 0,
        )
        self.assertEqual(
            result.get("interaction_effort_units", 0), effort_before_advisor,
        )
        self.assertEqual(
            result.get("search_willingness"), willingness_before_advisor,
        )
        self.assertEqual(
            result["last_action_result"]["abandonment_reason"],
            "ADVISOR_DECLINED_AFTER_CHOICE_FAILED_NO_UNSEEN",
        )
        self.assertEqual(
            result["evaluation_events"][-1]["type"],
            "SESSION_ENDED",
        )
        self.assertEqual(
            result["evaluation_events"][-1]["data"]["abandonment_reason"],
            "ADVISOR_DECLINED_AFTER_CHOICE_FAILED_NO_UNSEEN",
        )
        self.assertEqual(
            result["factual_intervention_records"][-1][
                "outcome_since_intervention"
            ]["window_end"],
            "EPISODE_ENDED",
        )

    def test_zero_willingness_blocks_advisor_before_guide_or_processing(self):
        features = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        current_state = state()
        current_state.update({
            "books": [{
                "book_id": "B01",
                "title": "Book",
                "author": "Author",
                "features": features,
                "advisor_constraint_violations": [],
            }],
            "exposures": [{
                "exposure_id": "E01",
                "book_id": "B01",
                "recommender_id": "R1",
                "rank": 1,
                "request_id": "Q01",
                "active": True,
                "seen": False,
                "visible_features": {},
                "violated_constraints": [],
            }],
            "search_willingness": 0.0,
            "cognitive_units": 24,
        })
        current_user = user()
        current_user.reveal_preference("pace", features["pace"])

        advisor_calls = []

        def guide_policy(**kwargs):
            advisor_calls.append(kwargs)
            return {
                "action": "GUIDED_REVIEW",
                "feature_id": "",
                "guide_order": ["B01"],
                "guide_feature_ids": {"B01": "pace"},
            }

        run_advisor_decision(
            state=current_state,
            user=current_user,
            trigger_type="RECOMMENDER_RESPONSE",
            advisor_policy=guide_policy,
            print_fn=lambda _: None,
        )
        self.assertEqual(advisor_calls, [])
        self.assertTrue(any(
            event["type"] == "ADVISOR_TURN_BLOCKED"
            and event["data"]["reason"] == "ATTENTION_EXHAUSTED"
            for event in current_state["evaluation_events"]
        ))
        self.assertEqual(current_state["search_willingness"], 0.0)

        result = run_user_decisions(
            current_state,
            current_user,
            advisor_enabled=True,
        )

        self.assertEqual(result["status"], "ABANDONED")
        self.assertEqual(
            result["last_user_action_result"]["abandonment_reason"],
            "USER_ATTENTION_EXHAUSTED",
        )
        self.assertFalse(any(
            event["type"] == "PROCESS_DECIDED"
            for event in result["evaluation_events"]
        ))
        self.assertFalse(any(
            event["type"] == "EXPOSURE_PROCESSED"
            for event in result["evaluation_events"]
        ))

    def test_guide_trace_preserves_avoidable_confirmation_audit(self):
        features = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        current_state = state()
        current_state.update({
            "books": [{
                "book_id": "B01",
                "title": "Book",
                "author": "Author",
                "features": features,
                "advisor_constraint_violations": [],
            }],
            "exposures": [{
                "exposure_id": "E01",
                "book_id": "B01",
                "recommender_id": "R1",
                "rank": 1,
                "request_id": "Q01",
                "active": True,
                "seen": False,
                "visible_features": {},
                "violated_constraints": [],
            }],
        })
        audit = {
            "status": "SATISFIABLE_NOT_SATISFIED",
            "objective": "REVEAL_NEW_FACTS",
            "avoidable_confirmation_count": 1,
            "nonconfirming_disclosure_count": 2,
        }

        result = run_advisor_decision(
            state=current_state,
            user=user(),
            trigger_type="RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {
                "action": "GUIDED_REVIEW",
                "feature_id": "",
                "guide_order": ["B01"],
                "guide_feature_ids": {"B01": "pace"},
                "guide_intent_audit": audit,
            },
            print_fn=lambda _: None,
        )

        selected = next(
            event["data"] for event in result["evaluation_events"]
            if event["type"] == "ADVISOR_ACTION_SELECTED"
        )
        self.assertEqual(selected["guide_intent_audit"], audit)

    def test_episode_horizon_ends_after_the_user_turn_reaching_boundary(self):
        current_state = state()
        current_state.update({
            "initiative": "USER",
            "user_turns": 44,
        })

        result = run_user_decisions(
            current_state,
            user(),
            advisor_enabled=True,
        )

        self.assertEqual(result["user_turns"], 45)
        self.assertEqual(result["status"], "HORIZON_END")

    def test_visible_action_returns_initiative_to_user(self):
        result = run_advisor_decision(
            state=state(), user=user(), trigger_type="RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {"action": "STAY_SILENT"}, print_fn=lambda _: None,
        )
        self.assertEqual(result["initiative"], "USER")
        self.assertEqual(result["last_action"], "STAY_SILENT")
        self.assertEqual(result["last_action_result"]["interaction_effort_units"], 0)

    def test_silence_after_recommender_response_does_not_decline_stuck_state(self):
        current_state = state()
        queue_before = current_state.get("guided_review_order")
        evidence_before = current_state.get("evidence_version", 0)
        effort_before = current_state.get("interaction_effort_units", 0)
        result = run_advisor_decision(
            state=current_state,
            user=user(),
            trigger_type="RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {"action": "STAY_SILENT"},
            print_fn=lambda _: None,
        )

        self.assertEqual(result["initiative"], "USER")
        self.assertIsNone(result.get("advisor_declined_state"))
        self.assertEqual(result.get("guided_review_order"), queue_before)
        self.assertEqual(result.get("evidence_version", 0), evidence_before)
        self.assertEqual(result.get("interaction_effort_units", 0), effort_before)
        self.assertEqual(result["last_action_result"]["interaction_effort_units"], 0)
        self.assertNotIn(
            "ADVISOR_DECLINED_WHILE_USER_STUCK",
            [event["type"] for event in result["evaluation_events"]],
        )

    def test_silence_after_preference_response_does_not_auto_decline(self):
        current_state = state()
        current_state["pending_advisor_trigger"] = "PREFERENCE_RESPONSE"
        result = run_advisor_decision(
            state=current_state,
            user=user(),
            trigger_type="PREFERENCE_RESPONSE",
            advisor_policy=lambda **_: {"action": "STAY_SILENT"},
            print_fn=lambda _: None,
        )

        self.assertEqual(result["initiative"], "USER")
        self.assertIsNone(result.get("advisor_declined_state"))

    def test_considering_is_not_a_valid_advisor_request_reason(self):
        current_state = state()
        current_user = user()
        current_state.update({
            "books": [{
                "book_id": "B01",
                "title": "Book One",
                "author": "Author One",
                "features": dict(current_user.latent_preferences),
            }],
            "exposures": [{
                "exposure_id": "E01",
                "book_id": "B01",
                "recommender_id": "R1",
                "request_id": "Q01",
                "rank": 1,
                "active": True,
                "seen": True,
                "visible_features": dict(current_user.latent_preferences),
                "violated_constraints": [],
            }],
            "considering_advisor_pending": False,
        })
        current_user.update_book_evidence(
            "B01", dict(current_user.latent_preferences)
        )
        current_user.evaluate_book("B01")

        with self.assertRaisesRegex(ValueError, "Invalid request_reason"):
            run_advisor_decision(
                current_state, current_user,
                trigger_type="USER_REQUEST", request_reason="USER_CONSIDERING",
                advisor_policy=lambda **_: {"action": "STAY_SILENT"},
                print_fn=lambda _: None,
            )

    def test_silence_after_user_stuck_blocks_only_the_same_public_state(self):
        current_state = state()
        queue_before = current_state.get("guided_review_order")
        evidence_before = current_state.get("evidence_version", 0)
        effort_before = current_state.get("interaction_effort_units", 0)
        willingness_before = current_state.get("search_willingness")
        current_user = user()
        calls = []
        advisor_contexts = []

        def silent_policy(**kwargs):
            calls.append(True)
            advisor_contexts.append(kwargs["advisor_context"])
            return {"action": "STAY_SILENT"}

        run_advisor_decision(
            state=current_state,
            user=current_user,
            trigger_type="USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=silent_policy,
            print_fn=lambda _: None,
        )
        declined = current_state["advisor_declined_state"]
        silence_projection = next(
            card["consequence_projection"]
            for card in advisor_contexts[0]["action_cards"]
            if card["action"] == "STAY_SILENT"
        )
        self.assertIsNotNone(declined)
        self.assertEqual(
            silence_projection["immediate_transition"]["initiative"],
            current_state["initiative"],
        )
        self.assertFalse(silence_projection["same_state_reask"]["allowed"])
        self.assertEqual(
            silence_projection["same_state_reask"]["abandonment_reason"],
            "ADVISOR_DECLINED_WHILE_USER_STUCK",
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(current_state["initiative"], "USER")
        self.assertEqual(current_state.get("guided_review_order"), queue_before)
        self.assertEqual(current_state.get("evidence_version", 0), evidence_before)
        self.assertEqual(
            current_state.get("interaction_effort_units", 0), effort_before,
        )
        self.assertEqual(current_state.get("search_willingness"), willingness_before)
        self.assertEqual(
            current_state["last_action_result"]["interaction_effort_units"], 0,
        )

        result = run_user_decisions(
            current_state,
            current_user,
            advisor_enabled=True,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["status"], "ABANDONED")
        self.assertEqual(
            result["last_user_action_result"]["abandonment_reason"],
            "ADVISOR_DECLINED_WHILE_USER_STUCK",
        )
        self.assertEqual(
            silence_projection["same_state_reask"]["result_if_attempted"],
            result["status"],
        )
        self.assertIn(
            "ADVISOR_DECLINED_WHILE_USER_STUCK",
            [event["type"] for event in result["evaluation_events"]],
        )

    def test_new_visible_evidence_clears_stuck_decline_before_next_advisor_turn(self):
        current_state = state()
        features = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        current_state.update({
            "books": [{
                "book_id": "B01", "title": "Book", "author": "Author",
                "features": features, "advisor_constraint_violations": [],
            }],
            "exposures": [{
                "exposure_id": "E01", "book_id": "B01", "recommender_id": "R1",
                "rank": 1, "request_id": "Q01", "active": True, "seen": False,
                "visible_features": {},
            }],
        })
        current_user = user()
        run_advisor_decision(
            state=current_state,
            user=current_user,
            trigger_type="USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=lambda **_: {"action": "STAY_SILENT"},
            print_fn=lambda _: None,
        )
        self.assertIsNotNone(current_state["advisor_declined_state"])

        current_user.update_book_evidence("B01", {"pace": features["pace"]})
        current_state["initiative"] = "ADVISOR"
        result = run_advisor_decision(
            state=current_state,
            user=current_user,
            trigger_type="RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {"action": "STAY_SILENT"},
            print_fn=lambda _: None,
        )

        self.assertIsNone(result["advisor_declined_state"])
        self.assertIn(
            "ADVISOR_DECLINED_STATE_CLEARED",
            [event["type"] for event in result["evaluation_events"]],
        )

    def test_invalid_selection_fallback_is_recorded_separately(self):
        current_state = state()
        result = run_advisor_decision(
            state=current_state,
            user=user(),
            trigger_type="RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {
                "action": "STAY_SILENT",
                "feature_id": "",
                "guide_order": [],
                "policy": "LLM_ADVISOR_POLICY",
                "selection_origin": "INVALID_SELECTION_FALLBACK",
                "invalid_selection_fallback": True,
                "validation_reason": "INVALID_JSON",
                "validation_attempts": [{
                    "validation_status": "INVALID",
                    "validation_violations": ["INVALID_JSON"],
                }],
            },
            print_fn=lambda _: None,
        )
        self.assertEqual(result["last_action"], "STAY_SILENT")
        events = current_state["evaluation_events"]
        self.assertIn("INVALID_SELECTION", [event["type"] for event in events])
        selected = next(
            event["data"]
            for event in events
            if event["type"] == "ADVISOR_ACTION_SELECTED"
        )
        self.assertTrue(selected["invalid_selection_fallback"])
        self.assertEqual(
            selected["selection_origin"],
            "INVALID_SELECTION_FALLBACK",
        )
        self.assertIsNone(selected["next_book_before"])
        self.assertEqual(selected["selector_decision_usage"]["call_count"], 1)
        completed = next(
            event["data"]
            for event in events
            if event["type"] == "ADVISOR_ACTION_COMPLETED"
        )
        selected_event = next(
            event
            for event in events
            if event["type"] == "ADVISOR_ACTION_SELECTED"
        )
        self.assertEqual(
            completed["selection_event_id"],
            selected_event["event_id"],
        )
        self.assertIsNone(completed["next_book_after"])
        self.assertEqual(
            completed["advisor_trigger"]["trigger_type"],
            "RECOMMENDER_RESPONSE",
        )

    def test_preference_action_requires_listed_feature_id(self):
        with self.assertRaisesRegex(ValueError, "feature_id"):
            run_advisor_decision(
                state=state(), user=user(), trigger_type="RECOMMENDER_RESPONSE",
                advisor_policy=lambda **_: {"action": "PREFERENCE_ELICITATION", "feature_id": "unknown", "guide_order": []},
                print_fn=lambda _: None,
            )

    def test_non_guide_action_rejects_guide_order(self):
        with self.assertRaisesRegex(ValueError, "guide_order"):
            run_advisor_decision(
                state=state(), user=user(), trigger_type="RECOMMENDER_RESPONSE",
                advisor_policy=lambda **_: {
                    "action": "STAY_SILENT",
                    "feature_id": "",
                    "guide_order": ["B01"],
                },
                print_fn=lambda _: None,
            )

    def test_redundant_query_reuses_current_response_without_new_environment(self):
        current_state = state()
        features = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        current_state.update({
            "books": [{
                "book_id": "B01", "title": "Cached Book", "author": "Author",
                "features": features,
                "advisor_constraint_violations": [],
            }],
            "exposures": [{
                "exposure_id": "E01", "book_id": "B01", "recommender_id": "R1",
                "rank": 1, "active": True, "seen": False,
                "visible_features": {},
            }],
            "recommender_outputs": [{
                "recommender_id": "R1", "model": "cached/model",
                "response": "Cached recommendation response.",
            }],
            "current_request_id": "Q01",
            "user_action_history": [],
            "evidence_version": 3,
        })
        current_user = user()
        current_user.revealed_preferences["pace"] = ["slow"]
        current_state["recommender_response_cache"] = {
            "PREFERENCE:pace=slow": {
                "recommender_outputs": deepcopy(current_state["recommender_outputs"]),
            }
        }
        queue_before = current_state["guided_review_order"] = ["B01"]
        effort_before = current_state["interaction_effort_units"] = 0
        advisor_contexts = []

        def redundant_query_policy(**kwargs):
            advisor_contexts.append(kwargs["advisor_context"])
            return {
                "action": "QUERY_REFORMULATION",
                "feature_id": "pace",
                "guide_order": [],
            }

        current_state = run_advisor_decision(
            current_state,
            current_user,
            "RECOMMENDER_RESPONSE",
            advisor_policy=redundant_query_policy,
        )
        query_projection = next(
            card["consequence_projection"]
            for card in advisor_contexts[0]["action_cards"]
            if card["action"] == "QUERY_REFORMULATION"
        )
        self.assertEqual(query_projection["existing_queue_after"], "preserved")
        self.assertEqual(
            query_projection["queue_ref"], "session.current_process_queue",
        )
        self.assertTrue(current_state["last_action_result"]["redundant"])
        self.assertEqual(
            current_state["initiative"], "USER_SEND_REFORMULATED_REQUEST",
        )
        self.assertEqual(current_state["guided_review_order"], queue_before)
        self.assertEqual(current_state["interaction_effort_units"], effort_before + 1)
        self.assertAlmostEqual(
            current_state["search_willingness"],
            1 - 1 / current_state["attention_budget"],
        )
        self.assertEqual(
            current_state["last_action_result"]["query"],
            "Recommend a novel.\n\nWhen possible, prefer books with pace=slow.",
        )
        books_before = deepcopy(current_state["books"])
        exposures_before = deepcopy(current_state["exposures"])
        evidence_version_before = current_state["evidence_version"]

        current_state = _send_reformulated_request(current_state)
        self.assertEqual(current_state["initiative"], "RECOMMENDERS")
        self.assertEqual(
            current_state["interaction_effort_units"], effort_before + 2,
        )
        self.assertAlmostEqual(
            current_state["search_willingness"],
            1 - 2 / current_state["attention_budget"],
        )
        with patch("session.run_recommender_round") as external_round:
            current_state = _reuse_current_recommender_response(current_state)
        external_round.assert_not_called()

        self.assertEqual(current_state["books"], books_before)
        self.assertEqual(current_state["exposures"], exposures_before)
        self.assertEqual(current_state["evidence_version"], evidence_version_before)
        self.assertEqual(current_state["current_request_id"], "Q01")
        self.assertEqual(current_state["initiative"], "USER")
        self.assertEqual(current_state["guided_review_order"], queue_before)
        self.assertEqual(current_state["interaction_effort_units"], effort_before + 2)
        sent = [
            event for event in current_state["evaluation_events"]
            if event["type"] == "RECOMMENDER_REQUEST_SENT"
        ]
        self.assertTrue(sent[-1]["data"]["cache_reuse"])
        self.assertEqual(sent[-1]["data"]["request_id"], "Q01")
        reused = [
            event for event in current_state["evaluation_events"]
            if event["type"] == "RECOMMENDER_RESPONSE_REUSED"
        ]
        self.assertEqual(len(reused), 1)
        self.assertEqual(reused[0]["data"]["new_book_ids"], [])
        self.assertEqual(reused[0]["data"]["new_exposure_ids"], [])
        self.assertEqual(current_state["books"], books_before)
        self.assertEqual(current_state["exposures"], exposures_before)
        self.assertFalse(any(
            event["type"] == "RECOMMENDER_ROUND_INTEGRATED"
            for event in current_state["evaluation_events"]
        ))

    def test_redundant_action_trajectory_remains_total(self):
        features = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        book = {
            "book_id": "B01",
            "title": "Cached Book",
            "author": "Author",
            "features": features,
            "advisor_constraint_violations": [],
        }
        exposure = {
            "exposure_id": "E01",
            "book_id": "B01",
            "recommender_id": "R1",
            "rank": 1,
            "active": True,
            "seen": False,
            "visible_features": {},
        }
        current_user = user()
        current_user.reveal_preference("pace", features["pace"])

        reviews = []
        previous_order = None
        disclosures = {}
        for _ in range(3):
            undisclosed = undisclosed_feature_ids(disclosures, "B01")
            review = run_guided_review(
                [book],
                current_user,
                [exposure],
                ["B01"],
                guide_feature_ids={"B01": undisclosed[0]},
                previous_order=previous_order,
                canonical_disclosures=disclosures,
            )
            reviews.append(review)
            previous_order = review["ordered_book_ids"]
        self.assertFalse(reviews[0]["redundant"])
        self.assertFalse(reviews[1]["redundant"])
        self.assertFalse(reviews[2]["redundant"])
        self.assertTrue(all(
            review["interaction_effort_units"] == 1
            for review in reviews
        ))

        repeated_preference = run_preference_elicitation(
            current_user,
            "pace",
        )
        self.assertTrue(repeated_preference["redundant"])
        self.assertEqual(repeated_preference["interaction_effort_units"], 1)


if __name__ == "__main__":
    unittest.main()
