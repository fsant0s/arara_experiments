import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from advisor.policy import select_heuristic_action
from feature_space import FEATURE_DOMAINS


def _context(
    *,
    queue=("B01", "B02", "B03"),
    revealed=None,
    current_queue=None,
    resume=False,
    public_context=None,
    can_query=True,
    catalog=None,
    query_feature_ids=None,
):
    revealed = revealed or {}
    public_context = public_context or {"constraints": {}, "revealed_preferences": {}}
    if catalog is None:
        catalog = []
        for index, book_id in enumerate(queue, start=1):
            catalog.append({
                "book_id": book_id,
                "canonical_features": {
                    feature: values[0]
                    for feature, values in FEATURE_DOMAINS.items()
                },
                "user_incorporated_evidence": {},
                "advisor_reference_corrections": {},
                "hard_constraint_violations": [],
                "exposures": [{
                    "active": True,
                    "processed": False,
                    "rank": index,
                    "recommender_id": "R1",
                    "request_id": "request-1",
                    "exposure_id": f"e-{book_id}",
                }],
            })
    allowed = list(FEATURE_DOMAINS)
    query_feature_ids = list(
        query_feature_ids
        if query_feature_ids is not None
        else public_context.get("revealed_preferences", {})
    )
    return {
        "session": {
            "revealed_preferences": revealed,
            "guide_order_domain": list(queue),
            "current_process_queue": list(current_queue if current_queue is not None else queue),
            "planning_facts": {
                "unincorporated_public_context": public_context,
            },
            "user_transition": {
                "processing_resume_pending": resume,
                "processing_feasibility": {
                    "horizon_allows_query_then_processing": can_query,
                },
            },
        },
        "advisor_catalog": catalog,
        "action_cards": [
            {"action": "STAY_SILENT", "parameters": {}},
            {
                "action": "PREFERENCE_ELICITATION",
                "parameters": {
                    "feature_id": {
                        "allowed_values": allowed,
                        "already_revealed": {
                            feature: feature in revealed
                            for feature in allowed
                        },
                    },
                },
                "consequence_projection": {
                    "response_groups_by_feature": {},
                },
            },
            {
                "action": "GUIDED_REVIEW",
                "parameters": {"guide_order": {}},
            },
            {
                "action": "QUERY_REFORMULATION",
                "parameters": {
                    "feature_id": {"allowed_values": query_feature_ids},
                },
            },
        ],
    }


class DeterministicHeuristicTests(unittest.TestCase):
    def test_resume_pending_prefers_silence(self):
        result = select_heuristic_action(
            valid_actions=[
                "STAY_SILENT",
                "PREFERENCE_ELICITATION",
                "GUIDED_REVIEW",
                "QUERY_REFORMULATION",
            ],
            advisor_context=_context(resume=True),
        )
        self.assertEqual(result["action"], "STAY_SILENT")

    def test_empty_queue_queries_with_the_first_unemitted_exact_preference(self):
        context = _context(
            queue=(),
            public_context={
                "constraints": {},
                "revealed_preferences": {"mood": ["dark"], "pace": ["fast"]},
            },
            query_feature_ids=["pace", "mood"],
            can_query=True,
        )
        result = select_heuristic_action(
            valid_actions=["STAY_SILENT", "QUERY_REFORMULATION"],
            advisor_context=context,
        )
        self.assertEqual(result["action"], "QUERY_REFORMULATION")
        self.assertEqual(result["feature_id"], "pace")

        context = _context(
            queue=(),
            public_context={
                "constraints": {},
                "revealed_preferences": {"pace": ["fast"]},
            },
            query_feature_ids=["pace"],
            can_query=False,
        )
        result = select_heuristic_action(
            valid_actions=["STAY_SILENT", "QUERY_REFORMULATION"],
            advisor_context=context,
        )
        self.assertEqual(result["action"], "STAY_SILENT")

    def test_query_is_not_selected_when_only_q0_context_exists(self):
        context = _context(
            queue=(),
            public_context={"constraints": {"genre": "mystery"}, "revealed_preferences": {}},
            query_feature_ids=[],
        )
        result = select_heuristic_action(
            valid_actions=["STAY_SILENT", "QUERY_REFORMULATION"],
            advisor_context=context,
        )
        self.assertEqual(result["action"], "STAY_SILENT")

    def test_preference_uses_largest_public_split_and_canonical_tie_break(self):
        context = _context()
        groups = context["action_cards"][1]["consequence_projection"][
            "response_groups_by_feature"
        ]
        groups["pace"] = {
            "matching_book_ids_by_answer": {
                "slow": ["B01"],
                "moderate": ["B02"],
                "fast": [],
            },
        }
        groups["mood"] = {
            "matching_book_ids_by_answer": {
                "light": ["B01"],
                "neutral": ["B02"],
                "dark": ["B03"],
            },
        }
        result = select_heuristic_action(
            valid_actions=["PREFERENCE_ELICITATION", "STAY_SILENT"],
            advisor_context=context,
        )
        self.assertEqual(result["action"], "PREFERENCE_ELICITATION")
        self.assertEqual(result["feature_id"], "mood")

    def test_guide_changes_next_book_using_public_matches(self):
        context = _context(
            revealed={"pace": ["fast"]},
            catalog=[
                {
                    "book_id": "B01",
                    "canonical_features": {"pace": "slow"},
                    "user_incorporated_evidence": {"pace": "slow"},
                    "advisor_reference_corrections": {},
                    "hard_constraint_violations": [],
                    "exposures": [{"active": True, "processed": False, "rank": 1, "recommender_id": "R1"}],
                },
                {
                    "book_id": "B02",
                    "canonical_features": {"pace": "fast"},
                    "user_incorporated_evidence": {},
                    "advisor_reference_corrections": {},
                    "hard_constraint_violations": [],
                    "exposures": [{"active": True, "processed": False, "rank": 2, "recommender_id": "R1"}],
                },
            ],
            queue=("B01", "B02"),
        )
        for book in context["advisor_catalog"]:
            for feature, values in FEATURE_DOMAINS.items():
                book["canonical_features"].setdefault(feature, values[0])
        result = select_heuristic_action(
            valid_actions=["GUIDED_REVIEW", "STAY_SILENT"],
            advisor_context=context,
        )
        self.assertEqual(result["action"], "GUIDED_REVIEW")
        self.assertEqual(result["guide_order"], ["B02", "B01"])

    def test_guide_with_no_change_falls_back_to_silence(self):
        context = _context(
            revealed={},
            current_queue=("B01", "B02", "B03"),
        )
        result = select_heuristic_action(
            valid_actions=["GUIDED_REVIEW", "STAY_SILENT"],
            advisor_context=context,
        )
        self.assertEqual(result["action"], "STAY_SILENT")

    def test_same_context_is_deterministic(self):
        context = _context(
            revealed={"pace": ["fast"]},
            current_queue=("B03", "B01", "B02"),
        )
        first = select_heuristic_action(
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            advisor_context=context,
        )
        second = select_heuristic_action(
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            advisor_context=context,
        )
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
