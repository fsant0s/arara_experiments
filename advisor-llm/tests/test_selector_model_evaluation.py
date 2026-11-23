import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.selector_model_evaluation import (
    extract_frozen_item_detail_contexts,
)


def advisor_context():
    return {
        "session": {},
        "advisor_catalog": [{
            "book_id": "B01",
            "canonical_features": {"pace": "fast"},
            "hard_constraint_violations": [],
            "exposures": [{"active": True}],
            "user_incorporated_evidence": {},
            "advisor_reference_corrections": {},
            "user_feedback": "UNPROCESSED",
        }],
        "action_cards": [],
    }


def selected_event(action="STAY_SILENT", trigger="USER_STUCK", reason=None):
    context = advisor_context()
    return {
        "event_id": 2,
        "type": "ADVISOR_ACTION_SELECTED",
        "data": {
            "advisor_context_contract_version": "A2_CURRENT",
            "action": action,
            "feature_id": "",
            "guide_order": [],
            "trigger_type": trigger,
            "request_reason": reason,
            "valid_actions": ["STAY_SILENT", "PREFERENCE_ELICITATION"],
            "policy_decision_context": {
                "trigger_type": trigger,
                "request_reason": reason,
                "valid_actions": ["STAY_SILENT", "PREFERENCE_ELICITATION"],
                "advisor_context": context,
            },
        },
    }


class SelectorModelEvaluationTests(unittest.TestCase):

    def test_extracts_item_detail_contexts_as_a_separate_user_channel(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            item_event = {
                "event_id": 3,
                "type": "ITEM_DETAIL_RESPONSE_INTEGRATED",
                "data": {
                    "advisor_context_contract_version": "A2_CURRENT",
                    "feature": "pace",
                    "selection": {"validation_status": "VALID"},
                    "detail_context": {
                        "requested_book": {"book_id": "B01"},
                        "book": {
                            "book_id": "B01", "title": "A", "author": "A",
                            "canonical_features": {"pace": "fast"},
                            "user_incorporated_evidence": {},
                            "canonical_disclosures": {},
                        },
                        "revealed_preferences": {},
                        "effective_detail_feature_ids": ["pace", "mood"],
                    },
                },
            }
            (directory / "run.json").write_text(json.dumps({
                "episode_id": "episode", "events": [item_event],
            }), encoding="utf-8")
            contexts = extract_frozen_item_detail_contexts(directory, 1)
        self.assertEqual(len(contexts), 1)
        self.assertEqual(contexts[0]["context_kind"], "ITEM_DETAIL")
        self.assertNotIn("latent_preferences", json.dumps(contexts))
