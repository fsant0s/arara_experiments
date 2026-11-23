import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


SPEC = importlib.util.spec_from_file_location(
    "probe_planner_schema_provider",
    ROOT / "scripts" / "probe_planner_schema_provider.py",
)
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


class PlannerSchemaProviderProbeTests(unittest.TestCase):
    def test_synthetic_context_is_public_and_has_exactly_one_query_key(self):
        context, query_feature_ids = PROBE._probe_context()

        self.assertEqual(query_feature_ids, ["pace"])
        self.assertEqual(set(context["session"]["revealed_preferences"]), {"pace"})
        self.assertNotIn("attention_budget", str(context))
        self.assertNotIn("search_willingness", str(context))

    def test_report_requires_valid_query_only_selection(self):
        context, query_feature_ids = PROBE._probe_context()
        schema = {
            "type": "object",
            "properties": {
                "selection": {
                    "anyOf": [{
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": ["QUERY_REFORMULATION"],
                            },
                            "feature_id": {"type": "string", "enum": ["pace"]},
                        },
                        "required": ["action", "feature_id"],
                        "additionalProperties": False,
                    }],
                },
            },
        }
        selection = {
            "validation_status": "VALID",
            "validation_reason": None,
            "action": "QUERY_REFORMULATION",
            "feature_id": "pace",
            "logical_call_count": 1,
            "validation_attempts": [{
                "finish_reason": "stop",
                "response_sha256": "a" * 64,
            }],
            "planner_request_snapshot": {
                "schema_name": "advisor_planner_decision",
                "schema": schema,
                "request_sha256": "b" * 64,
                "context_sha256": "c" * 64,
            },
        }
        usage = [{
            "actor": "ADVISOR", "task": "selector", "status": "OK",
            "source": "RECORD", "input_tokens": 10, "output_tokens": 2,
            "total_tokens": 12, "cost_usd": 0.01, "total_cost_usd": 0.01,
            "duration_seconds": 0.1, "model": "example/model",
        }]

        report = PROBE._probe_report(
            context=context,
            valid_actions=["QUERY_REFORMULATION"],
            query_feature_ids=query_feature_ids,
            selection=selection,
            usage_events=usage,
            provider="openrouter",
            model="example/model",
        )

        self.assertEqual(report["selection"]["feature_id"], "pace")
        self.assertFalse(report["provider_observation"]["truncated"])

    def test_report_rejects_invalid_or_wrong_domain_selection(self):
        context, query_feature_ids = PROBE._probe_context()
        selection = {
            "validation_status": "VALID",
            "validation_reason": None,
            "action": "QUERY_REFORMULATION",
            "feature_id": "mood",
            "logical_call_count": 1,
            "validation_attempts": [{
                "finish_reason": "stop",
                "response_sha256": "a" * 64,
            }],
            "planner_request_snapshot": {
                "schema_name": "advisor_planner_decision",
                "schema": {
                    "properties": {"selection": {"anyOf": [{
                        "properties": {
                            "action": {"enum": ["QUERY_REFORMULATION"]},
                            "feature_id": {"enum": ["pace"]},
                        },
                    }]}},
                },
                "request_sha256": "b" * 64,
                "context_sha256": "c" * 64,
            },
        }
        with self.assertRaisesRegex(RuntimeError, "outside Q\\(pace\\)"):
            PROBE._probe_report(
                context=context,
                valid_actions=["QUERY_REFORMULATION"],
                query_feature_ids=query_feature_ids,
                selection=selection,
                usage_events=[],
                provider="openrouter",
                model="example/model",
            )

    def test_report_accepts_complete_action_union(self):
        context, query_feature_ids = PROBE._probe_context()
        valid_actions = [
            "STAY_SILENT",
            "PREFERENCE_ELICITATION",
            "GUIDED_REVIEW",
            "QUERY_REFORMULATION",
        ]
        schema = {
            "properties": {"selection": {"anyOf": [
                {"properties": {
                    "action": {"enum": [action]},
                    "feature_id": {
                        "enum": (["pace"] if action == "QUERY_REFORMULATION"
                                 else [""])
                    },
                }}
                for action in valid_actions
            ]}},
        }
        selection = {
            "validation_status": "VALID",
            "validation_reason": None,
            "action": "GUIDED_REVIEW",
            "feature_id": "",
            "logical_call_count": 1,
            "validation_attempts": [{
                "finish_reason": "stop",
                "response_sha256": "a" * 64,
            }],
            "planner_request_snapshot": {
                "schema_name": "advisor_planner_decision",
                "schema": schema,
                "request_sha256": "b" * 64,
                "context_sha256": "c" * 64,
            },
        }

        report = PROBE._probe_report(
            context=context,
            valid_actions=valid_actions,
            query_feature_ids=query_feature_ids,
            selection=selection,
            usage_events=[],
            provider="openrouter",
            model="example/model",
        )

        self.assertEqual(report["valid_actions"], valid_actions)
        self.assertEqual(report["selection"]["action"], "GUIDED_REVIEW")
