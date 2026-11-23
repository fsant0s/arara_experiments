import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.action_mask import ADVISOR_ACTIONS, get_valid_actions
from advisor.actions import run_constraint_filter
from feature_space import FEATURE_DOMAINS
from session import _apply_constraint_filter, _initial_session_state
from user import User


def make_user():
    current = User({
        feature: values[0]
        for feature, values in FEATURE_DOMAINS.items()
    })
    current.start_session()
    return current


def make_book(book_id, violations=()):
    exposure = {
        "exposure_id": f"E{book_id[1:]}",
        "book_id": book_id,
        "recommender_id": "R1",
        "request_id": "Q01",
        "rank": int(book_id[1:]),
        "active": True,
        "seen": False,
        "visible_features": {},
        "violated_constraints": list(violations),
    }
    return {
        "book_id": book_id,
        "title": f"Book {book_id}",
        "author": "Author",
        "features": {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        },
        "advisor_constraint_violations": list(violations),
        "constraint_assessments": [
            {
                "name": name,
                "value": "before 1982",
                "query_evidence": "early novel",
                "outcome": "MISMATCH",
                "book_evidence": {
                    "source": "EXTERNAL_METADATA",
                    "field": "published_date",
                    "kind": "VERBATIM_QUOTE",
                    "support": "1984",
                },
            }
            for name in violations
        ],
        "exposures": [exposure],
    }


class ConstraintFilterTests(unittest.TestCase):
    def test_filter_is_not_an_advisor_policy_action(self):
        self.assertNotIn("CONSTRAINT_FILTER", ADVISOR_ACTIONS)
        self.assertEqual(
            get_valid_actions(
                books=[make_book("B01", ["publication"])],
                user=make_user(),
                query_constraints={"publication": "before 1982"},
                trigger_type="RECOMMENDER_RESPONSE",
            ),
            [
                "STAY_SILENT",
                "PREFERENCE_ELICITATION",
                "GUIDED_REVIEW",
            ],
        )

    def test_deterministic_filter_deactivates_violations_and_informs_user(self):
        filtered = make_book("B01", ["publication"])
        retained = make_book("B02")
        state = _initial_session_state(
            "Recommend an early novel.",
            {"publication": "before 1982"},
            make_user(),
        )
        state.update({
            "initiative": "ADVISOR",
            "current_request_id": "Q01",
            "books": [filtered, retained],
            "exposures": [
                filtered["exposures"][0],
                retained["exposures"][0],
            ],
        })
        trace = []

        result = _apply_constraint_filter(
            state,
            trace_fn=lambda sender, recipient, message: trace.append(
                (sender, recipient, message)
            ),
        )

        self.assertEqual(result["active_book_ids_after_filter"], ["B02"])
        self.assertFalse(filtered["exposures"][0]["active"])
        self.assertEqual(
            filtered["exposures"][0]["deactivation_reason"],
            "CONSTRAINT_FILTER",
        )
        self.assertEqual(state["initiative"], "ADVISOR")
        self.assertEqual(trace[0][0:2], ("ADVISOR", "USER"))
        self.assertIn("contradicted", trace[0][2])
        self.assertIn("no contradiction was established", trace[0][2])
        self.assertIn(
            "CONSTRAINT_FILTER_APPLIED",
            [event["type"] for event in state["evaluation_events"]],
        )

    def test_filter_action_reports_received_filtered_and_remaining_books(self):
        result = run_constraint_filter(
            [make_book("B01", ["publication"]), make_book("B02")],
            {"publication": "before 1982"},
        )

        self.assertEqual(result["received_book_count"], 2)
        self.assertEqual(result["filtered_book_count"], 1)
        self.assertEqual(result["remaining_book_count"], 1)


if __name__ == "__main__":
    unittest.main()
