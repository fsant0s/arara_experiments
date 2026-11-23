import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "render_selector_trace", ROOT / "scripts/render_selector_trace.py"
)
RENDERER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RENDERER
SPEC.loader.exec_module(RENDERER)


def run():
    return {
        "episode_id": "episode-1",
        "condition": "LLM_ADVISOR_POLICY",
        "terminal_status": "CHOSEN",
        "usage": {},
        "final_state": {
            "status": "CHOSEN",
            "final_user_state": {
                "latent_preferences": {"pace": "fast"},
                "revealed_preferences": {"pace": ["fast"]},
                "book_states": {
                    "B01": {
                        "status": "CHOSEN",
                        "visible_features": {"pace": "fast"},
                        "perceived_utility": 0.9,
                    },
                },
            },
        },
        "events": [
            {
                "event_id": 1,
                "type": "VISIBLE_MESSAGE",
                "data": {
                    "sender": "USER", "recipient": "RECOMMENDERS",
                    "message_type": "REQUEST", "text": "Please recommend <books>",
                },
            },
            {
                "event_id": 2,
                "type": "USER_ACTION_SELECTED",
                "data": {"action": "PROCESS", "search_willingness": 0.75},
            },
            {
                "event_id": 3,
                "type": "ITEM_DETAIL_DECIDED",
                "data": {
                    "book_id": "B01",
                    "feature": "pace",
                    "response": "NO",
                    "expected_decision_change_probability": 0.0,
                },
            },
            {
                "event_id": 4,
                "type": "ITEM_DETAIL_RESPONSE_INTEGRATED",
                "data": {
                    "book_id": "B01",
                    "feature": "pace",
                    "value": "fast",
                    "outcome": "MATCH",
                    "request_decision": {"phase": "PROCESS"},
                },
            },
            {
                "event_id": 4.5,
                "type": "CHOICE_ATTEMPTED",
                "data": {
                    "forced_by_attention_exhaustion": True,
                    "chosen_book_ids": ["B01"],
                },
            },
            {
                "event_id": 5,
                "type": "ADVISOR_ACTION_SELECTED",
                "data": {
                    "action": "PREFERENCE_ELICITATION", "selection_mode": "DISCRETIONARY",
                    "trigger_type": "RECOMMENDATIONS", "request_reason": "NEW_BOOKS",
                    "valid_actions": [
                        "STAY_SILENT", "PREFERENCE_ELICITATION",
                        "GUIDED_REVIEW", "QUERY_REFORMULATION",
                    ],
                    "invalid_selection_fallback": False,
                    "policy_decision_context": {
                        "advisor_context": {"session": {"process_probability": 0.1}},
                        "interaction_history": [],
                    },
                    "selection": {
                        "action": "PREFERENCE_ELICITATION", "reason": "Need to reveal a useful preference.",
                        "plan": {
                            "public_bottleneck": "MISSING_PREFERENCE",
                            "certain_effect": "RECORD_SELECTED_PREFERENCE_AND_PRESERVE_QUEUE",
                            "conditional_effect": "USER_RESPONSE_REOPENS_ADVISOR_DECISION",
                            "continuation_after_observation": {
                                "observation": "PREFERENCE_RESPONSE",
                                "next_step": "REASSESS_FROM_UPDATED_PUBLIC_STATE",
                            },
                            "comparison_to_stay_silent": "ACTION_HAS_DISTINCT_PUBLIC_EFFECT",
                        },
                        "planner_proposal": {
                            "action": "PREFERENCE_ELICITATION",
                            "feature_id": "pace",
                            "guide_order": [],
                            "reason": "Need to reveal a useful preference.",
                            "plan": {
                                "public_bottleneck": "MISSING_PREFERENCE",
                                "certain_effect": "RECORD_SELECTED_PREFERENCE_AND_PRESERVE_QUEUE",
                                "conditional_effect": "USER_RESPONSE_REOPENS_ADVISOR_DECISION",
                                "continuation_after_observation": {
                                    "observation": "PREFERENCE_RESPONSE",
                                    "next_step": "REASSESS_FROM_UPDATED_PUBLIC_STATE",
                                },
                                "comparison_to_stay_silent": "ACTION_HAS_DISTINCT_PUBLIC_EFFECT",
                            },
                        },
                        "final_selection_source": "PLANNER_PROPOSAL",
                        "model": "example-model", "decision_input": {
                            "current_decision": {
                                "interaction_history": [],
                                "advisor_context": {"session": {"active_book_count": 2}},
                                "valid_actions": [
                                    "STAY_SILENT", "PREFERENCE_ELICITATION",
                                    "GUIDED_REVIEW", "QUERY_REFORMULATION",
                                ],
                            },
                        },
                    },
                },
            },
        ],
    }


class RenderSelectorTraceTests(unittest.TestCase):
    def test_item_detail_visible_message_is_human_readable_in_html(self):
        rendered = RENDERER.render_visible_message({
            "event_id": 7,
            "type": "VISIBLE_MESSAGE",
            "data": {
                "sender": "ADVISOR",
                "recipient": "USER",
                "message_type": "ITEM_DETAIL_RESPONSE",
                "text": (
                    'Book B01 ("Example Title"): '
                    "narrative structure is layered."
                ),
            },
        })

        self.assertIn("Book B01", rendered)
        self.assertIn("Example Title", rendered)
        self.assertIn("narrative structure is layered", rendered)
        self.assertNotIn('{&quot;value&quot;', rendered)

    def test_guided_review_order_application_is_visible_in_report(self):
        event = {
            "event_id": 7,
            "type": "GUIDED_REVIEW_ORDER_APPLIED",
            "data": {
                "ordered_book_ids": ["B02", "B01"],
                "first_processed_book_id": "B02",
                "processed_exposure_ids": ["E02"],
            },
        }
        self.assertIn(
            "GUIDED_REVIEW_ORDER_APPLIED",
            RENDERER.render_nonvisible_event(event),
        )

    def test_advisor_and_user_views_are_separated_without_private_state(self):
        events = [
            {
                "event_id": 1,
                "type": "ADVISOR_ACTION_SELECTED",
                "data": {
                    "action": "GUIDED_REVIEW",
                    "feature_id": "",
                    "guide_order": ["B02", "B01"],
                    "guide_feature_ids": {"B02": "pace", "B01": "mood"},
                    "selection_origin": "LLM",
                    "queue_order_before": ["B01", "B02"],
                    "next_book_before": "B01",
                    "user_behavior_before": {
                        "search_willingness": 0.75,
                        "remaining_user_steps": 44,
                    },
                    "selector_decision_usage": {
                        "call_count": 1,
                        "total_cost_usd": 0.01,
                    },
                    "selection": {"reason": "B02 should be reviewed first."},
                    "policy_decision_context": {
                        "advisor_context": {
                            "session": {
                                "revealed_preferences": {"pace": ["fast"]},
                                "draws": [0.2],
                                "seeds": [42],
                            },
                            "advisor_catalog": [{
                                "book_id": "B01",
                                "title": "A",
                                "canonical_features": {"pace": "slow"},
                                "exposures": [{
                                    "processed": False,
                                    "presented_features": {"pace": "slow"},
                                }],
                                "user_incorporated_evidence": {},
                                "advisor_reference_corrections": {},
                                "user_feedback": "UNPROCESSED",
                            }, {
                                "book_id": "B02",
                                "title": "B",
                                "canonical_features": {"pace": "fast"},
                                "exposures": [{
                                    "processed": True,
                                    "presented_features": {"pace": "fast"},
                                }],
                                "user_incorporated_evidence": {"pace": "fast"},
                                "advisor_reference_corrections": {},
                                "user_feedback": "SHORTLISTED",
                            }],
                            "action_cards": [],
                        },
                    },
                },
            },
            {
                "event_id": 2,
                "type": "ADVISOR_ACTION_COMPLETED",
                "data": {
                    "action": "GUIDED_REVIEW",
                    "queue_order_after": ["B02", "B01"],
                    "next_book_after": "B02",
                    "user_behavior_after": {
                        "search_willingness": 0.7083333333333334,
                        "remaining_user_steps": 44,
                    },
                    "productive": True,
                    "redundant": False,
                    "interaction_effort_units": 1,
                    "revealed_book_facts": [{
                        "book_id": "B02",
                        "disclosed_features": {"pace": "fast"},
                    }],
                },
            },
        ]
        html = RENDERER.render_advisor_selection(events[0], events, 0)

        self.assertIn("Advisor knows", html)
        self.assertIn("User sees", html)
        self.assertIn("Queue state", html)
        self.assertIn("User behavior", html)
        self.assertIn("Policy decision", html)
        self.assertIn("Features selecionadas no Guide", html)
        self.assertIn("Cost", html)
        self.assertIn("&quot;canonical_features&quot;", html)
        self.assertIn("&quot;presented_by_exposure&quot;", html)
        self.assertIn("&quot;incorporated_evidence&quot;", html)
        self.assertNotIn("perceived_utility_delta", html)
        self.assertNotIn("latent_preferences", html)
        self.assertNotIn("choice_acceptance_reserve", html)
        self.assertNotIn("search_willingness", html)
        self.assertNotIn("current_query_key", html)
        self.assertNotIn("recommender_response_cache", html)
        self.assertNotIn("complete_utility", html)
        self.assertNotIn("draws", html)
        self.assertNotIn("seeds", html)

    def test_public_trace_shows_executed_decision_without_internal_plan(self):
        event = {
            "event_id": 1,
            "type": "ADVISOR_ACTION_SELECTED",
            "data": {
                "action": "PREFERENCE_ELICITATION",
                "feature_id": "mood",
                "guide_order": [],
                "parameter_source": "PLANNER",
                "planner_proposal": {
                    "action": "PREFERENCE_ELICITATION",
                    "feature_id": "pace",
                    "guide_order": [],
                    "reason": "Planner proposal.",
                    "plan": {},
                },
                "final_selection_source": "PLANNER",
                "final_selection": {
                    "action": "PREFERENCE_ELICITATION",
                    "feature_id": "mood",
                    "guide_order": [],
                    "reason": "Planner selection.",
                    "plan": {},
                },
                "policy_decision_context": {
                    "advisor_context": {
                        "session": {}, "advisor_catalog": [], "action_cards": [],
                    },
                },
                "selection": {"reason": "Planner selection."},
            },
        }
        html = RENDERER.render_advisor_selection(event, [event], 0)
        self.assertIn("Fonte dos parâmetros", html)
        self.assertNotIn("Revisão estratégica", html)
        self.assertNotIn("Proposta do planejador", html)
        self.assertNotIn("Planner selection.", html)
        self.assertNotIn("Planner proposal.", html)

    def test_single_report_preserves_trace_and_escapes_visible_text(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "run.json"
            output = Path(directory) / "report.html"
            source.write_text(json.dumps(run()), encoding="utf-8")
            RENDERER.render_one(source, output)
            text = output.read_text(encoding="utf-8")
        self.assertIn("Please recommend &lt;books&gt;", text)
        self.assertNotIn("Need to reveal a useful preference.", text)
        self.assertNotIn("Proposta do planejador", text)
        self.assertNotIn("Plano estruturado do planejador", text)
        self.assertNotIn("Diagnósticos determinísticos da proposta", text)
        self.assertNotIn("MISSING_PREFERENCE", text)
        self.assertNotIn("0.75", text)
        self.assertNotIn("process_probability", text)
        self.assertNotIn("latent_preferences", text)
        self.assertNotIn("search_willingness", text)
        self.assertNotIn("&quot;perceived_utility&quot;", text)
        self.assertNotIn("expected_decision_change_probability", text)
        self.assertNotIn("forced_by_attention_exhaustion", text)
        self.assertNotIn("MATCH", text)
        self.assertIn("&quot;feature&quot;: &quot;pace&quot;", text)
        self.assertIn("Advisor knows", text)
        self.assertIn("User sees", text)

    def test_directory_report_creates_index_and_one_page_per_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "runs"
            source.mkdir()
            (source / "a.json").write_text(json.dumps(run()), encoding="utf-8")
            output = root / "report"
            index, count = RENDERER.render_directory(source, output)
            self.assertEqual(count, 1)
            self.assertTrue(index.exists())
            self.assertIn("episode-1", index.read_text(encoding="utf-8"))
            self.assertEqual(len(list(output.glob("*.html"))), 2)
