import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from advisor.selector_contract import assert_advisor_context
SPEC = importlib.util.spec_from_file_location(
    "probe_item_detail_provider",
    ROOT / "scripts" / "probe_item_detail_provider.py",
)
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


# Public synthetic ITEM_DETAIL context of the provider probe. It lives in the
# test because the original fixture file was removed with the unused probe data.
PROBE_CONTEXT = {
    "book": {
        "author": "Synthetic Public Fixture",
        "book_id": "PROBE_B01",
        "canonical_disclosures": {
            "action_intensity": "high", "background_detail": "rich", "character_focus": "individual",
            "characterization": "character_driven", "dialogue_density": "moderate", "frame": "realistic",
            "narrative_structure": "linear", "point_of_view": "multiple", "story_treatment": "straightforward",
            "storyline": "complex",
        },
        "canonical_features": {
            "action_intensity": "high", "background_detail": "rich", "character_focus": "individual",
            "characterization": "character_driven", "dialogue_density": "moderate", "frame": "realistic",
            "mood": "dark", "narrative_structure": "linear", "pace": "fast", "point_of_view": "multiple",
            "story_treatment": "straightforward", "storyline": "complex",
        },
        "title": "Provider Contract Probe",
        "user_incorporated_evidence": {},
    },
    "effective_detail_feature_ids": ["pace", "mood"],
    "requested_book": {"book_id": "PROBE_B01"},
    "revealed_preferences": {"pace": ["fast"]},
}


class ItemDetailProviderProbeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fixture = Path(self.tmp.name) / "item_detail_provider_probe_context.json"
        self.fixture.write_text(json.dumps(PROBE_CONTEXT), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_canonical_fixture_is_public_and_has_exactly_two_effective_features(self):
        context = json.loads(self.fixture.read_text(encoding="utf-8"))

        assert_advisor_context({"item_detail_context": context})

        self.assertEqual(context["requested_book"], {"book_id": "PROBE_B01"})
        self.assertEqual(context["book"]["book_id"], "PROBE_B01")
        self.assertEqual(
            context["effective_detail_feature_ids"], ["pace", "mood"],
        )
        self.assertEqual(len(context["effective_detail_feature_ids"]), 2)

    def test_probe_loads_the_public_fixture_without_a_trace(self):
        context = PROBE._probe_context(
            fixture=self.fixture,
        )

        self.assertEqual(
            context["source"]["kind"], "SYNTHETIC_PROVIDER_CONTRACT_PROBE",
        )
        self.assertEqual(
            context["detail_context"]["effective_detail_feature_ids"],
            ["pace", "mood"],
        )

    def test_report_records_the_single_real_contract_observation(self):
        context = {
            "source": {"run_file": "episode.json", "event_id": 3},
            "detail_context": {"effective_detail_feature_ids": ["pace", "mood"]},
        }
        selection = {
            "validation_status": "VALID",
            "validation_reason": None,
            "feature_id": "pace",
            "logical_call_count": 1,
            "validation_attempts": [{
                "finish_reason": "stop",
                "response_sha256": "a" * 64,
            }],
            "item_detail_request_snapshot": {
                "schema_name": "advisor_item_detail_feature",
                "schema": {"type": "object"},
                "request_sha256": "b" * 64,
            },
        }
        usage = [{
            "actor": "ADVISOR", "task": "item_detail", "status": "OK",
            "source": "RECORD", "input_tokens": 10, "output_tokens": 2,
            "total_tokens": 12, "cost_usd": 0.01, "total_cost_usd": 0.01,
            "duration_seconds": 0.1, "model": "example/model",
        }]

        report = PROBE._public_probe_report(
            context, selection, usage, provider="openrouter", model="example/model",
        )

        self.assertEqual(report["effective_domain_size"], 2)
        self.assertEqual(report["selection"]["logical_call_count"], 1)
        self.assertFalse(report["provider_observation"]["truncated"])
        self.assertEqual(
            report["provider_observation"]["schema_name"],
            "advisor_item_detail_feature",
        )

    def test_report_rejects_a_probe_without_exactly_one_call(self):
        with self.assertRaisesRegex(RuntimeError, "exactly one logical call"):
            PROBE._public_probe_report(
                {"source": {}, "detail_context": {"effective_detail_feature_ids": ["pace", "mood"]}},
                {"logical_call_count": 0, "validation_attempts": []},
                [], provider="openrouter", model="example/model",
            )

