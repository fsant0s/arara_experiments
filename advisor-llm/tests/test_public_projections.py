import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.policy.llm_selector import (
    select_llm_advisor_action,
    select_llm_planner,
)
from advisor.policy.public_projections import (
    _book_projection,
    with_guide_public_projection,
    with_planner_public_projection,
)
from user.user import User


def _book(book_id, pace, mood):
    return {
        "book_id": book_id,
        "title": book_id,
        "canonical_features": {"pace": pace, "mood": mood},
        "exposures": [],
        "user_incorporated_evidence": {},
        "advisor_reference_corrections": {},
    }


def _planner_context(catalog=None):
    return {
        "session": {
            "guide_order_domain": ["B03", "B01", "B02"],
            "current_process_queue": ["B01", "B02", "B03"],
            "revealed_preferences": {"pace": ["fast"]},
        },
        "advisor_catalog": catalog or [
            _book("B01", "fast", "light"),
            _book("B02", "slow", "dark"),
            _book("B03", "fast", "dark"),
        ],
        "action_cards": [{
            "action": "PREFERENCE_ELICITATION",
            "parameters": {"feature_id": {"allowed_values": ["mood"]}},
            "transition": {},
        }],
    }


def _guide_context():
    return {
        "trigger": {"trigger_type": "USER_REQUEST", "request_reason": None},
        "planner_intent": {"objective": "CHANGE_NEXT_BOOK"},
        "revealed_preferences": {"pace": ["fast"]},
        "constraints": {},
        "current_process_queue": ["B01", "B02", "B03"],
        "eligible_books": [
            {
                "book_id": "B03",
                "canonical_features": {"pace": "fast", "mood": "dark"},
                "disclosure_feature_ids": [],
            },
            {
                "book_id": "B01",
                "canonical_features": {"pace": "fast", "mood": "light"},
                "disclosure_feature_ids": [],
            },
            {
                "book_id": "B02",
                "canonical_features": {"pace": "slow", "mood": "dark"},
                "disclosure_feature_ids": [],
            },
        ],
    }


def _response(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=content), finish_reason="stop",
        )],
        usage=None,
    )


class PublicProjectionTests(unittest.TestCase):
    def test_projection_uses_only_public_book_facts_and_revealed_preferences(self):
        original = _planner_context()
        projected = with_planner_public_projection(original)

        self.assertNotIn("public_book_projection", original)
        self.assertEqual(projected["public_book_projection"], {
            "eligible_book_ids": ["B03", "B01", "B02"],
            "revealed_feature_ids": ["pace"],
            "books": [
                {
                    "book_id": "B03",
                    "matching_revealed_preference_count": 1,
                    "matching_revealed_feature_ids": ["pace"],
                    "nonmatching_revealed_feature_ids": [],
                },
                {
                    "book_id": "B01",
                    "matching_revealed_preference_count": 1,
                    "matching_revealed_feature_ids": ["pace"],
                    "nonmatching_revealed_feature_ids": [],
                },
                {
                    "book_id": "B02",
                    "matching_revealed_preference_count": 0,
                    "matching_revealed_feature_ids": [],
                    "nonmatching_revealed_feature_ids": ["pace"],
                },
            ],
            "leader_book_ids": ["B03", "B01"],
            "weak_leader": False,
            "split_contender_book_ids": ["B03", "B01"],
            "unrevealed_leader_response_groups": [{
                "feature_id": "mood",
                "leader_book_ids_by_value": {
                    "dark": ["B03"], "light": ["B01"],
                },
            }],
            "leader_split_feature_id": "mood",
        })

    def test_planner_projection_is_independent_of_catalog_storage_order(self):
        first = with_planner_public_projection(_planner_context())
        reverse_catalog = list(reversed(deepcopy(_planner_context()["advisor_catalog"])))
        second = with_planner_public_projection(_planner_context(reverse_catalog))
        self.assertEqual(
            first["public_book_projection"], second["public_book_projection"],
        )

    def test_projection_accepts_the_runtime_tuple_preference_values(self):
        context = _planner_context()
        tuple_context = deepcopy(context)
        tuple_context["session"]["revealed_preferences"] = {"pace": ("fast",)}

        self.assertEqual(
            with_planner_public_projection(tuple_context)["public_book_projection"],
            with_planner_public_projection(context)["public_book_projection"],
        )

    def test_projection_accepts_preferences_emitted_by_the_user(self):
        user = User(seed=42)
        user.start_session({"pace": ["fast"]})
        self.assertEqual(user.revealed_preferences, {"pace": ("fast",)})
        context = _planner_context()
        context["session"]["revealed_preferences"] = deepcopy(
            user.revealed_preferences
        )

        projection = with_planner_public_projection(context)[
            "public_book_projection"
        ]
        self.assertEqual(projection["revealed_feature_ids"], ["pace"])
        self.assertEqual(projection["leader_book_ids"], ["B03", "B01"])

    def test_projection_rejects_malformed_preference_values(self):
        books = _planner_context()["advisor_catalog"]
        for values in ("fast", {"fast"}, ["fast", 1]):
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, "list or tuple"):
                    _book_projection(books, {"pace": values})

    def test_minimax_leader_split_prefers_the_best_worst_case_partition(self):
        books = [
            {
                "book_id": book_id,
                "canonical_features": {
                    "characterization": characterization,
                    "frame": frame,
                },
            }
            for book_id, characterization, frame in (
                ("B01", "character_driven", "realistic"),
                ("B02", "character_driven", "realistic"),
                ("B03", "plot_driven", "realistic"),
                ("B04", "plot_driven", "fantastical"),
            )
        ]

        projection = _book_projection(books, {})
        reversed_projection = _book_projection(list(reversed(books)), {})

        self.assertEqual(
            projection["leader_split_feature_id"], "characterization",
        )
        self.assertEqual(
            reversed_projection["leader_split_feature_id"], "characterization",
        )

    def test_guide_receives_the_same_projection_for_its_eligible_books(self):
        projection = with_guide_public_projection(_guide_context())["public_book_projection"]
        self.assertEqual(projection["eligible_book_ids"], ["B03", "B01", "B02"])
        self.assertEqual(projection["leader_book_ids"], ["B03", "B01"])
        self.assertEqual(
            projection["unrevealed_leader_response_groups"][0]["feature_id"],
            "mood",
        )

    def test_guide_projection_accepts_runtime_tuple_preferences(self):
        context = _guide_context()
        context["revealed_preferences"] = {"pace": ("fast",)}
        projection = with_guide_public_projection(context)["public_book_projection"]
        self.assertEqual(projection["revealed_feature_ids"], ["pace"])
        self.assertEqual(projection["leader_book_ids"], ["B03", "B01"])

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_planner_request_contains_role_specific_projection(self, client):
        client.return_value.chat.completions.create.return_value = _response(
            json.dumps({
                "selection": {"action": "STAY_SILENT", "feature_id": ""},
                "intent": None,
                "plan": {
                    "public_bottleneck": "NO_USEFUL_INTERVENTION",
                    "contingencies": [{
                        "on": "USER_PAUSED",
                        "reassess_among": ["STAY_SILENT"],
                    }],
                },
                "reason": "Return initiative.",
            })
        )
        context = _planner_context()
        context["action_cards"].insert(0, {
            "action": "STAY_SILENT", "parameters": {}, "transition": {},
        })
        select_llm_planner(
            valid_actions=["STAY_SILENT"],
            trigger_type="USER_REQUEST",
            advisor_context=context,
            model="example/model",
        )
        messages = client.return_value.chat.completions.create.call_args.kwargs[
            "messages"
        ]
        decision = json.loads(messages[2]["content"].split("\n", 1)[1])
        self.assertEqual(
            decision["advisor_context"]["public_book_projection"]["leader_book_ids"],
            ["B03", "B01"],
        )

    @patch("advisor.policy.guide_specialist.create_llm_client")
    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_guide_request_contains_role_specific_projection(
        self, planner_client, guide_client,
    ):
        planner_client.return_value.chat.completions.create.return_value = _response(
            json.dumps({
                "selection": {"action": "GUIDED_REVIEW", "feature_id": ""},
                "intent": {"objective": "CHANGE_NEXT_BOOK"},
                "plan": {
                    "public_bottleneck": "QUEUE_ORDERING",
                    "contingencies": [{
                        "on": "USER_PAUSED",
                        "reassess_among": ["GUIDED_REVIEW"],
                    }],
                },
                "reason": "Order the eligible Books.",
            })
        )
        guide_client.return_value.chat.completions.create.return_value = _response(
            json.dumps({
                "guide_order": ["B03", "B01", "B02"],
                "guide_feature_ids": {
                    "B03": "mood", "B01": "mood", "B02": "mood",
                },
            })
        )
        context = _planner_context()
        context["action_cards"].extend([
            {"action": "STAY_SILENT", "parameters": {}, "transition": {}},
            {
                "action": "GUIDED_REVIEW",
                "parameters": {"guide_feature_ids": {"domains_by_book": {
                    "B03": ["mood"], "B01": ["mood"], "B02": ["mood"],
                }}},
                "transition": {},
            },
        ])
        select_llm_advisor_action(
            valid_actions=["GUIDED_REVIEW"],
            trigger_type="USER_REQUEST",
            advisor_context=context,
            model="example/model",
        )
        guide_messages = guide_client.return_value.chat.completions.create.call_args.kwargs[
            "messages"
        ]
        guide_context = json.loads(guide_messages[1]["content"])
        self.assertEqual(
            guide_context["public_book_projection"]["leader_book_ids"],
            ["B03", "B01"],
        )
