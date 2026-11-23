import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.policy.llm_selector import (
    PLANNER_SYNTHETIC_EXAMPLES,
    PLANNER_SYSTEM_PROMPT,
    planner_synthetic_examples_text,
    planner_response_schema,
    select_llm_advisor_action,
    select_llm_planner,
    validate_planner_output,
)


def context():
    return {
        "session": {
            "guide_order_domain": ["B01", "B02"],
            "current_process_queue": ["B01", "B02"],
            "revealed_preferences": {"pace": ["fast"]},
        },
        "advisor_catalog": [
            {
                "book_id": "B01",
                "title": "One",
                "canonical_features": {},
                "exposures": [],
                "user_incorporated_evidence": {},
                "advisor_reference_corrections": {},
            },
            {
                "book_id": "B02",
                "title": "Two",
                "canonical_features": {},
                "exposures": [],
                "user_incorporated_evidence": {},
                "advisor_reference_corrections": {},
            },
        ],
        "action_cards": [
            {"action": "STAY_SILENT", "parameters": {}, "transition": {}},
            {
                "action": "PREFERENCE_ELICITATION",
                "parameters": {"feature_id": {"allowed_values": ["pace"]}},
                "transition": {},
            },
            {
                "action": "GUIDED_REVIEW",
                "parameters": {"guide_feature_ids": {"domains_by_book": {
                    "B01": ["pace"], "B02": ["mood"],
                }}},
                "transition": {},
            },
            {
                "action": "QUERY_REFORMULATION",
                "parameters": {"feature_id": {"allowed_values": ["pace"]}},
                "transition": {},
            },
        ],
    }


def intent():
    return {
        "objective": "CHANGE_NEXT_BOOK",
    }


def plan(action="GUIDED_REVIEW"):
    observations = {
        "STAY_SILENT": "USER_PAUSED",
        "PREFERENCE_ELICITATION": "PREFERENCE_RESPONSE",
        "GUIDED_REVIEW": "USER_PAUSED",
        "QUERY_REFORMULATION": "USER_PAUSED",
    }
    return {
        "public_bottleneck": "QUEUE_ORDERING",
        "contingencies": [{
            "on": observations[action],
            "reassess_among": ["GUIDED_REVIEW", "QUERY_REFORMULATION"],
        }],
    }


def response(content, finish_reason=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=content),
            finish_reason=finish_reason,
        )],
        usage=None,
    )


def candidate_set_for_query(context, feature_id):
    """Reference predicate for P2's public, feature-specific Query rule."""
    queue = context["session"]["current_process_queue"]
    if not queue:
        return True
    values = context["session"]["revealed_preferences"][feature_id]
    if len(values) != 1:
        raise ValueError("Query requires one exact public preference")
    preference_card = next(
        card for card in context["action_cards"]
        if card["action"] == "PREFERENCE_ELICITATION"
    )
    groups = preference_card["consequence_projection"][
        "response_groups_by_feature"
    ][feature_id]["matching_book_ids_by_answer"]
    return not groups.get(values[0], [])


def query_invariant_context(matching_book_ids):
    value = context()
    value["session"]["revealed_preferences"]["pace"] = ("fast",)
    preference_card = next(
        card for card in value["action_cards"]
        if card["action"] == "PREFERENCE_ELICITATION"
    )
    preference_card["consequence_projection"] = {
        "response_groups_by_feature": {
            "pace": {
                "matching_book_ids_by_answer": {
                    "fast": list(matching_book_ids),
                },
            },
        },
    }
    return value


def preference_invariant_context(*, unique_leader=False, strong_leader=False):
    value = context()
    value["session"]["revealed_preferences"] = {"pace": ("fast",)}
    if strong_leader:
        value["session"]["revealed_preferences"]["frame"] = ("realistic",)
    value["advisor_catalog"] = [
        {
            "book_id": "B01",
            "title": "One",
            "canonical_features": {
                "pace": "fast", "mood": "light",
                **({"frame": "realistic"} if strong_leader else {}),
            },
            "exposures": [],
            "user_incorporated_evidence": {},
            "advisor_reference_corrections": {},
        },
        {
            "book_id": "B02",
            "title": "Two",
            "canonical_features": {
                "pace": "slow" if unique_leader else "fast",
                "mood": "dark",
                **({"frame": "realistic"} if strong_leader else {}),
            },
            "exposures": [],
            "user_incorporated_evidence": {},
            "advisor_reference_corrections": {},
        },
    ]
    preference_card = next(
        card for card in value["action_cards"]
        if card["action"] == "PREFERENCE_ELICITATION"
    )
    preference_card["parameters"]["feature_id"]["allowed_values"] = [
        "pace", "mood",
    ]
    return value


def planner_payload(action, feature_id):
    return {
        "selection": {"action": action, "feature_id": feature_id},
        "intent": None,
        "plan": plan(action),
        "reason": "Use only the public decision facts.",
    }


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.planner_vote_size = patch(
            "advisor.policy.llm_selector.PLANNER_VOTE_SIZE", 1,
        )
        self.planner_vote_size.start()

    def tearDown(self):
        self.planner_vote_size.stop()

    def test_synthetic_examples_are_structural_and_schema_compatible(self):
        development_text = "\n".join(
            json.dumps(record, ensure_ascii=False)
            for dataset in ("goodreads", "librarything", "suggestmeabook")
            for record in (
                json.loads(line)
                for line in (
                    (ROOT / "datasets" / dataset / "development.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                )
            )
        ).casefold()
        for example in PLANNER_SYNTHETIC_EXAMPLES:
            self.assertEqual(set(example), {"label", "facts", "response"})
            self.assertFalse(
                {"request", "title", "author", "dataset"} & set(example["facts"])
            )
            self.assertNotIn(
                json.dumps(example, ensure_ascii=False).casefold(),
                development_text,
            )
            result = validate_planner_output(
                json.dumps(example["response"]),
                valid_actions=[
                    "STAY_SILENT", "PREFERENCE_ELICITATION", "GUIDED_REVIEW",
                    "ENDORSE_BOOK",
                ],
                feature_ids=["feature_alpha", "feature_beta"],
                endorse_book_ids=["SYNTHETIC_BOOK_C", "SYNTHETIC_BOOK_E", "SYNTHETIC_BOOK_G"],
                book_ids=[],
            )
            self.assertEqual(result["validation_status"], "VALID")
        self.assertIn("<synthetic_example", planner_synthetic_examples_text())

    def test_prompt_has_leader_rubric_and_abstract_examples(self):
        self.assertIn("# Public decision rubric", PLANNER_SYSTEM_PROMPT)
        self.assertIn("unrevealed_leader_response_groups", PLANNER_SYSTEM_PROMPT)
        self.assertIn("choose ENDORSE_BOOK for the unseen eligible Book", PLANNER_SYSTEM_PROMPT)
        self.assertIn("When ENDORSE_BOOK is unavailable because no unseen Book shows", PLANNER_SYSTEM_PROMPT)
        self.assertIn("GUIDE_TO_GROUND_A_BOOK_TALK", PLANNER_SYSTEM_PROMPT)
        self.assertNotIn("QUERY_REFORMULATION", PLANNER_SYSTEM_PROMPT)
        self.assertIn("SYNTHETIC_BOOK_A", PLANNER_SYSTEM_PROMPT)

    def test_p2_candidate_set_predicate_is_feature_specific_and_public(self):
        def public_context(queue, matching_book_ids, value="fast"):
            return {
                "session": {
                    "current_process_queue": queue,
                    "revealed_preferences": {"pace": [value]},
                },
                "action_cards": [{
                    "action": "PREFERENCE_ELICITATION",
                    "consequence_projection": {
                        "response_groups_by_feature": {
                            "pace": {
                                "matching_book_ids_by_answer": {
                                    value: matching_book_ids,
                                },
                            },
                        },
                    },
                }],
            }

        with self.subTest("empty queue"):
            self.assertTrue(candidate_set_for_query(
                public_context([], ["B01"]), "pace",
            ))
        with self.subTest("no matching unseen Book"):
            self.assertTrue(candidate_set_for_query(
                public_context(["B01"], []), "pace",
            ))
        with self.subTest("matching unseen Book"):
            self.assertFalse(candidate_set_for_query(
                public_context(["B01", "B02"], ["B02"]), "pace",
            ))
        with self.subTest("non-exact preference is not a Query key"):
            incomplete = public_context(["B01"], ["B01"])
            incomplete["session"]["revealed_preferences"]["pace"] = [
                "fast", "slow",
            ]
            with self.assertRaisesRegex(ValueError, "exact public preference"):
                candidate_set_for_query(incomplete, "pace")

    def test_prompt_documents_public_action_preferences_without_a_fixed_plan(self):
        self.assertIn("do not select Guide merely to confirm claims", PLANNER_SYSTEM_PROMPT)
        self.assertIn("prefer the high-level\n  intent CHANGE_NEXT_BOOK", PLANNER_SYSTEM_PROMPT)
        self.assertIn("separates the current public\n  leaders", PLANNER_SYSTEM_PROMPT)
        self.assertNotIn("repeated feature returns its recorded answer", PLANNER_SYSTEM_PROMPT)
        self.assertNotIn("before blind orientation", PLANNER_SYSTEM_PROMPT)
        self.assertIn("allows useful processing of the existing\n  queue", PLANNER_SYSTEM_PROMPT)
        self.assertIn("Never use private User state or a fixed action sequence", PLANNER_SYSTEM_PROMPT)
        for private_term in (
            "attention_budget", "search_willingness", "choice_acceptance_k",
            "latent_preferences", "perceived_utility", "continuation_draw",
            "abandonment_draw",
        ):
            self.assertNotIn(private_term, PLANNER_SYSTEM_PROMPT)
        self.assertIn(
            "endorse\n   the best supported remaining Book rather than staying silent",
            PLANNER_SYSTEM_PROMPT,
        )

    @patch("advisor.policy.llm_selector.select_llm_planner")
    def test_singleton_planner_parameter_is_reported_consistently(self, planner):
        planner.return_value = {
            "action": "QUERY_REFORMULATION",
            "feature_id": "pace",
            "intent": None,
            "plan": None,
            "reason": None,
            "planner_proposal": {},
            "planner_audit": {},
            "validation_status": "VALID",
            "validation_attempts": [],
            "attempt_count": 1,
            "logical_call_count": 1,
            "selection_origin": "LLM_PLANNER",
        }

        result = select_llm_advisor_action(
            valid_actions=["QUERY_REFORMULATION"],
            trigger_type="USER_REQUEST",
            advisor_context=context(),
        )

        self.assertEqual(result["action"], "QUERY_REFORMULATION")
        self.assertEqual(result["feature_id"], "pace")
        self.assertEqual(result["parameter_source"], "STRUCTURAL_SINGLETON")
        self.assertEqual(
            result["structural_singleton_reason"], "UNIQUE_PARAMETERIZATION",
        )

    @patch("advisor.policy.llm_selector.current_llm_provider", return_value="openrouter")
    def test_openrouter_schema_has_only_planner_fields(self, _provider):
        schema = planner_response_schema(
            valid_actions=[
                "STAY_SILENT", "GUIDED_REVIEW", "PREFERENCE_ELICITATION",
                "QUERY_REFORMULATION",
            ],
            feature_ids=["pace"],
            query_feature_ids=["mood"],
        )

        self.assertEqual(set(schema["properties"]), {
            "selection", "intent", "plan", "reason",
        })
        self.assertEqual(set(schema["required"]), set(schema["properties"]))
        self.assertFalse(schema["additionalProperties"])
        self.assertNotIn("guide_order", schema["properties"])
        self.assertNotIn("guide_feature_ids", schema["properties"])
        branches = schema["properties"]["selection"]["anyOf"]
        query_branch = next(
            branch for branch in branches
            if branch["properties"]["action"]["enum"] == ["QUERY_REFORMULATION"]
        )
        ask_branch = next(
            branch for branch in branches
            if branch["properties"]["action"]["enum"] == ["PREFERENCE_ELICITATION"]
        )
        self.assertEqual(query_branch["properties"]["feature_id"]["enum"], ["mood"])
        self.assertEqual(ask_branch["properties"]["feature_id"]["enum"], ["pace"])
        self.assertTrue(all(
            branch["required"] == ["action", "feature_id"]
            and not branch["additionalProperties"]
            for branch in branches
        ))

    @patch("advisor.policy.llm_selector.current_llm_provider", return_value="openrouter")
    def test_openrouter_schema_allows_only_null_or_objective_only_intent(self, _provider):
        schema = planner_response_schema(
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            feature_ids=["pace"],
            query_feature_ids=[],
        )

        intent = schema["properties"]["intent"]
        self.assertEqual(len(intent["anyOf"]), 2)
        guide_intent = next(
            option for option in intent["anyOf"]
            if option.get("type") == "object"
        )
        self.assertEqual(set(guide_intent["properties"]), {"objective"})
        self.assertEqual(guide_intent["required"], ["objective"])

    def test_litellm_schema_has_the_same_closed_planner_contract(self):
        with patch(
            "advisor.policy.llm_selector.current_llm_provider",
            return_value="litellm",
        ):
            schema = planner_response_schema(
                valid_actions=["STAY_SILENT", "QUERY_REFORMULATION"],
                feature_ids=["pace"],
                query_feature_ids=["pace"],
            )

        self.assertEqual(set(schema["properties"]), {
            "selection", "intent", "plan", "reason",
        })
        self.assertFalse(schema["additionalProperties"])

    def test_nested_query_with_ask_only_feature_is_invalid_without_mutation(self):
        result = validate_planner_output(
            json.dumps({
                "selection": {
                    "action": "QUERY_REFORMULATION",
                    "feature_id": "character_focus",
                },
                "intent": None,
                "plan": plan("QUERY_REFORMULATION"),
                "reason": "Use the exact public preference.",
            }),
            valid_actions=["STAY_SILENT", "QUERY_REFORMULATION"],
            feature_ids=["character_focus"],
            query_feature_ids=["pace"],
            book_ids=["B01", "B02"],
        )

        self.assertEqual(result["validation_status"], "INVALID")
        self.assertEqual(result["validation_reason"], "INVALID_FEATURE")
        self.assertIsNone(result["parsed"])

    def test_nested_query_with_public_feature_is_valid(self):
        result = validate_planner_output(
            json.dumps({
                "selection": {
                    "action": "QUERY_REFORMULATION",
                    "feature_id": "pace",
                },
                "intent": None,
                "plan": plan("QUERY_REFORMULATION"),
                "reason": "Use the exact public preference.",
            }),
            valid_actions=["STAY_SILENT", "QUERY_REFORMULATION"],
            feature_ids=["character_focus"],
            query_feature_ids=["pace"],
            book_ids=["B01", "B02"],
        )

        self.assertEqual(result["validation_status"], "VALID")
        self.assertEqual(result["parsed"]["feature_id"], "pace")

    def test_flat_planner_payload_is_rejected(self):
        result = validate_planner_output(
            json.dumps({
                "action": "QUERY_REFORMULATION",
                "feature_id": "pace",
                "intent": None,
                "plan": plan("QUERY_REFORMULATION"),
                "reason": "Use the exact public preference.",
            }),
            valid_actions=["STAY_SILENT", "QUERY_REFORMULATION"],
            feature_ids=["pace"],
            query_feature_ids=["pace"],
            book_ids=["B01", "B02"],
        )

        self.assertEqual(result["validation_status"], "INVALID")
        self.assertEqual(result["validation_reason"], "MISSING_FIELD")
        self.assertIsNone(result["parsed"])

    def test_schema_conditionally_rejects_incompatible_action_feature_pairs(self):
        schema = planner_response_schema(
            valid_actions=[
                "STAY_SILENT", "GUIDED_REVIEW", "PREFERENCE_ELICITATION",
                "QUERY_REFORMULATION",
            ],
            feature_ids=["pace", "pace", "character_focus"],
            query_feature_ids=["pace", "pace"],
        )
        common = {
            "intent": None,
            "plan": {
                "public_bottleneck": "CANDIDATE_SET",
                "contingencies": [],
            },
            "reason": "Use public evidence.",
        }

        valid_query = validate_planner_output(json.dumps({
            **common,
            "selection": {
                "action": "QUERY_REFORMULATION", "feature_id": "pace",
            },
        }),
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW", "PREFERENCE_ELICITATION", "QUERY_REFORMULATION"],
            feature_ids=["pace", "character_focus"],
            query_feature_ids=["pace"],
            book_ids=["B01", "B02"],
        )
        valid_ask = validate_planner_output(json.dumps({
            **common,
            "selection": {
                "action": "PREFERENCE_ELICITATION",
                "feature_id": "character_focus",
            },
        }),
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW", "PREFERENCE_ELICITATION", "QUERY_REFORMULATION"],
            feature_ids=["pace", "character_focus"],
            query_feature_ids=["pace"],
            book_ids=["B01", "B02"],
        )
        valid_guide = validate_planner_output(json.dumps({
            **common,
            "selection": {"action": "GUIDED_REVIEW", "feature_id": ""},
        }),
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW", "PREFERENCE_ELICITATION", "QUERY_REFORMULATION"],
            feature_ids=["pace", "character_focus"],
            query_feature_ids=["pace"],
            book_ids=["B01", "B02"],
        )

        invalid_query = validate_planner_output(json.dumps({
            **common,
            "selection": {
                "action": "QUERY_REFORMULATION", "feature_id": "character_focus",
            },
        }),
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW", "PREFERENCE_ELICITATION", "QUERY_REFORMULATION"],
            feature_ids=["pace", "character_focus"],
            query_feature_ids=["pace"],
            book_ids=["B01", "B02"],
        )
        invalid_silence = validate_planner_output(json.dumps({
            **common,
            "selection": {"action": "STAY_SILENT", "feature_id": "pace"},
        }),
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW", "PREFERENCE_ELICITATION", "QUERY_REFORMULATION"],
            feature_ids=["pace", "character_focus"],
            query_feature_ids=["pace"],
            book_ids=["B01", "B02"],
        )

        self.assertEqual(valid_query["validation_status"], "VALID")
        self.assertEqual(valid_ask["validation_status"], "VALID")
        self.assertEqual(valid_guide["validation_status"], "VALID")
        self.assertEqual(invalid_query["validation_status"], "INVALID")
        self.assertEqual(invalid_silence["validation_status"], "INVALID")

        branches = schema["properties"]["selection"]["anyOf"]
        for branch in branches:
            values = branch["properties"]["feature_id"]["enum"]
            self.assertEqual(values, list(dict.fromkeys(values)))

    def test_guide_class_decision_requires_no_guide_parameters(self):
        result = validate_planner_output(
            json.dumps({
                "selection": {"action": "GUIDED_REVIEW", "feature_id": ""},
                "intent": intent(),
                "plan": plan(),
                "reason": "The next Book should change.",
            }),
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            feature_ids=["pace"],
            query_feature_ids=["pace"],
            book_ids=["B01", "B02"],
        )

        self.assertEqual(result["validation_status"], "VALID")
        self.assertNotIn("guide_order", result["parsed"])
        self.assertNotIn("guide_feature_ids", result["parsed"])

    def test_guide_parameter_or_query_outside_domain_invalidates_decision(self):
        guide_with_order = validate_planner_output(
            json.dumps({
                "selection": {"action": "GUIDED_REVIEW", "feature_id": ""},
                "guide_order": ["B01", "B02"],
            }),
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            feature_ids=["pace"],
            query_feature_ids=["pace"],
        )
        invalid_query = validate_planner_output(
            json.dumps({
                "selection": {"action": "QUERY_REFORMULATION", "feature_id": "mood"},
            }),
            valid_actions=["STAY_SILENT", "QUERY_REFORMULATION"],
            feature_ids=["pace"],
            query_feature_ids=["pace"],
        )

        self.assertEqual(guide_with_order["validation_reason"], "EXTRA_FIELD")
        self.assertEqual(invalid_query["validation_reason"], "INVALID_FEATURE")

    def test_invalid_audit_fields_do_not_invalidate_a_valid_action(self):
        result = validate_planner_output(
            json.dumps({
                "selection": {"action": "PREFERENCE_ELICITATION", "feature_id": "pace"},
                "intent": {"objective": "missing required lists"},
                "plan": {"public_bottleneck": "QUEUE_ORDERING"},
                "reason": "",
            }),
            valid_actions=["STAY_SILENT", "PREFERENCE_ELICITATION"],
            feature_ids=["pace"],
            query_feature_ids=[],
            book_ids=["B01"],
        )

        self.assertEqual(result["validation_status"], "VALID")
        self.assertEqual(result["parsed"]["action"], "PREFERENCE_ELICITATION")
        self.assertIsNone(result["parsed"]["intent"])
        self.assertIsNone(result["parsed"]["plan"])
        self.assertIsNone(result["parsed"]["reason"])
        self.assertEqual(result["planner_audit"]["status"], "INVALID")
        self.assertEqual(result["planner_audit"]["invalid_fields"], [
            "reason", "intent", "plan",
        ])
        self.assertEqual(result["planner_audit"]["violations"], [
            "INVALID_REASON", "AUDIT_FIELD_INVALID", "AUDIT_FIELD_INVALID",
        ])

    def test_intent_cannot_carry_guide_parameters(self):
        result = validate_planner_output(
            json.dumps({
                "selection": {"action": "GUIDED_REVIEW", "feature_id": ""},
                "intent": {
                    "objective": "CHANGE_NEXT_BOOK",
                    "basis_feature_ids": ["pace"],
                },
                "plan": plan(),
                "reason": "Guide the current queue.",
            }),
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            feature_ids=["pace"],
            query_feature_ids=[],
            book_ids=["B01", "B02"],
        )

        self.assertEqual(result["validation_status"], "VALID")
        self.assertIsNone(result["parsed"]["intent"])
        self.assertEqual(result["planner_audit"]["violations"], [
            "AUDIT_FIELD_INVALID",
        ])

    def test_non_guide_actions_require_null_intent(self):
        value = {
            "selection": {"action": "PREFERENCE_ELICITATION", "feature_id": "pace"},
            "intent": {
                "objective": "REVEAL_NEW_FACTS",
            },
            "plan": plan(),
            "reason": "Guide the current queue.",
        }
        result = validate_planner_output(
            json.dumps(value),
            valid_actions=["STAY_SILENT", "PREFERENCE_ELICITATION"],
            feature_ids=["pace"],
            query_feature_ids=[],
            book_ids=["B01", "B02"],
        )

        self.assertEqual(result["validation_status"], "VALID")
        self.assertIsNone(result["parsed"]["intent"])
        self.assertIn("AUDIT_FIELD_INVALID", result["planner_audit"]["violations"])

    def test_contingency_must_be_a_real_reentry_for_the_selected_action(self):
        value = {
            "selection": {"action": "GUIDED_REVIEW", "feature_id": ""},
            "intent": intent(),
            "plan": {
                "public_bottleneck": "QUEUE_ORDERING",
                "contingencies": [{
                    "on": "PREFERENCE_RESPONSE",
                    "reassess_among": ["GUIDED_REVIEW"],
                }],
            },
            "reason": "Guide the current queue.",
        }
        result = validate_planner_output(
            json.dumps(value),
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            feature_ids=["pace"],
            query_feature_ids=[],
            book_ids=["B01", "B02"],
        )

        self.assertEqual(result["validation_status"], "VALID")
        self.assertIsNone(result["parsed"]["plan"])
        self.assertIn("AUDIT_FIELD_INVALID", result["planner_audit"]["violations"])

    def test_query_user_stuck_contingency_is_a_valid_audit_plan(self):
        value = {
            "selection": {"action": "QUERY_REFORMULATION", "feature_id": "pace"},
            "intent": None,
            "plan": {
                "public_bottleneck": "CANDIDATE_SET",
                "contingencies": [{
                    "on": "USER_STUCK",
                    "reassess_among": ["GUIDED_REVIEW", "QUERY_REFORMULATION"],
                }],
            },
            "reason": "Seek candidates from the public pace preference.",
        }
        result = validate_planner_output(
            json.dumps(value),
            valid_actions=["STAY_SILENT", "QUERY_REFORMULATION"],
            feature_ids=["pace"],
            query_feature_ids=["pace"],
            book_ids=["B01", "B02"],
        )

        self.assertEqual(result["validation_status"], "VALID")
        self.assertEqual(result["parsed"]["plan"], value["plan"])
        self.assertEqual(result["planner_audit"]["status"], "VALID")

    def test_query_recommender_response_contingency_is_invalid_audit_only(self):
        value = {
            "selection": {"action": "QUERY_REFORMULATION", "feature_id": "pace"},
            "intent": None,
            "plan": {
                "public_bottleneck": "CANDIDATE_SET",
                "contingencies": [{
                    "on": "RECOMMENDER_RESPONSE",
                    "reassess_among": ["GUIDED_REVIEW"],
                }],
            },
            "reason": "Seek candidates from the public pace preference.",
        }
        result = validate_planner_output(
            json.dumps(value),
            valid_actions=["STAY_SILENT", "QUERY_REFORMULATION"],
            feature_ids=["pace"],
            query_feature_ids=["pace"],
            book_ids=["B01", "B02"],
        )

        self.assertEqual(result["validation_status"], "VALID")
        self.assertIsNone(result["parsed"]["plan"])
        self.assertIn("AUDIT_FIELD_INVALID", result["planner_audit"]["violations"])

    @patch("advisor.policy.guide_specialist.create_llm_client")
    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_invalid_intent_reaches_guide_specialist_as_null(
        self, planner_client, guide_client,
    ):
        planner_client.return_value.chat.completions.create.return_value = response(
            json.dumps({
                "selection": {"action": "GUIDED_REVIEW", "feature_id": ""},
                "intent": {
                    "objective": "ORDER=B02>B01; FEATURES B02:pace",
                    "basis_feature_ids": ["pace"],
                    "basis_book_ids": ["B02", "B01"],
                },
                "plan": plan(),
                "reason": "Guide the current queue.",
            })
        )
        guide_client.return_value.chat.completions.create.return_value = response(
            json.dumps({"guide_feature_ids": {"B01": "pace", "B02": "mood"}})
        )

        result = select_llm_advisor_action(
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            trigger_type="USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_context=context(),
            model="example/model",
        )

        self.assertEqual(result["action"], "GUIDED_REVIEW")
        guide_request = guide_client.return_value.chat.completions.create.call_args
        guide_context = json.loads(guide_request.kwargs["messages"][1]["content"])
        self.assertIsNone(guide_context["planner_intent"])

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_truncated_planner_output_falls_back_without_a_specialist(self, client):
        client.return_value.chat.completions.create.return_value = response(
            json.dumps({
                "selection": {"action": "PREFERENCE_ELICITATION", "feature_id": "pace"},
                "intent": intent(),
                "plan": plan(),
                "reason": "Ask about pace.",
            }),
            finish_reason="length",
        )

        result = select_llm_planner(
            valid_actions=["STAY_SILENT", "PREFERENCE_ELICITATION"],
            trigger_type="USER_REQUEST",
            advisor_context=context(),
            model="example/model",
        )

        self.assertTrue(result["invalid_selection_fallback"])
        self.assertEqual(result["action"], "STAY_SILENT")
        self.assertEqual(result["validation_reason"], "TRUNCATED_OUTPUT")
        self.assertEqual(result["logical_call_count"], 1)
        self.assertEqual(client.return_value.chat.completions.create.call_count, 1)
        snapshot = result["planner_request_snapshot"]
        self.assertEqual(snapshot["decision_rule"], "A2_PLANNER_ACTION_AND_AUDITABLE_INTENT")
        self.assertEqual(snapshot["schema_name"], "advisor_planner_decision")
        self.assertEqual(len(snapshot["context_sha256"]), 64)
        self.assertEqual(len(snapshot["request_sha256"]), 64)
        self.assertNotIn("guide_specialist_selection", result)

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_refusal_uses_one_planner_call_and_falls_back(self, client):
        client.return_value.chat.completions.create.return_value = response("NONE")

        result = select_llm_planner(
            valid_actions=["STAY_SILENT", "PREFERENCE_ELICITATION"],
            trigger_type="USER_REQUEST",
            advisor_context=context(),
            model="example/model",
        )

        self.assertTrue(result["invalid_selection_fallback"])
        self.assertEqual(result["validation_reason"], "REFUSAL")
        self.assertEqual(client.return_value.chat.completions.create.call_count, 1)

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_query_with_existing_candidate_gets_one_retry_without_query(self, client):
        client.return_value.chat.completions.create.side_effect = [
            response(json.dumps(planner_payload("QUERY_REFORMULATION", "pace"))),
            response(json.dumps(planner_payload("STAY_SILENT", ""))),
        ]

        result = select_llm_planner(
            valid_actions=["STAY_SILENT", "QUERY_REFORMULATION"],
            trigger_type="USER_REQUEST",
            advisor_context=query_invariant_context(["B01"]),
            model="example/model",
        )

        self.assertEqual(result["action"], "STAY_SILENT")
        self.assertFalse(result["invalid_selection_fallback"])
        self.assertEqual(result["attempt_count"], 2)
        self.assertEqual(result["logical_call_count"], 2)
        self.assertEqual(
            result["validation_attempts"][0]["validation_reason"],
            "QUERY_CANDIDATE_SET_SATISFIED",
        )
        self.assertEqual(
            result["validation_attempts"][1]["stage"],
            "PLANNER_QUERY_INVARIANT_RETRY",
        )
        calls = client.return_value.chat.completions.create.call_args_list
        self.assertEqual(len(calls), 2)
        retry_schema = result["planner_retry_request_snapshot"]["schema"]
        retry_selection_actions = [
            branch["properties"]["action"]["enum"]
            for branch in retry_schema["properties"]["selection"]["anyOf"]
        ]
        self.assertNotIn(["QUERY_REFORMULATION"], retry_selection_actions)
        self.assertIn(
            "QUERY_INVARIANT_RETRY",
            result["planner_retry_request_snapshot"]["messages"][-1]["content"],
        )
        self.assertEqual(
            result["planner_retry_request_snapshot"]["decision_rule"],
            "A2_PLANNER_QUERY_INVARIANT_RETRY",
        )

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_ask_for_an_already_revealed_feature_is_rejected_by_the_schema(
        self, client,
    ):
        client.return_value.chat.completions.create.return_value = response(
            json.dumps(planner_payload("PREFERENCE_ELICITATION", "pace"))
        )

        result = select_llm_planner(
            valid_actions=["STAY_SILENT", "PREFERENCE_ELICITATION"],
            trigger_type="USER_REQUEST",
            advisor_context=preference_invariant_context(),
            model="example/model",
        )

        self.assertEqual(result["action"], "STAY_SILENT")
        self.assertTrue(result["invalid_selection_fallback"])
        self.assertEqual(result["attempt_count"], 1)
        self.assertEqual(
            result["validation_attempts"][0]["validation_reason"],
            "INVALID_FEATURE",
        )
        self.assertEqual(client.return_value.chat.completions.create.call_count, 1)

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_ask_is_rejected_when_the_public_leader_is_unique_and_strong(self, client):
        client.return_value.chat.completions.create.return_value = response(
            json.dumps(planner_payload("PREFERENCE_ELICITATION", "mood"))
        )

        result = select_llm_planner(
            valid_actions=["STAY_SILENT", "PREFERENCE_ELICITATION"],
            trigger_type="USER_REQUEST",
            advisor_context=preference_invariant_context(
                unique_leader=True, strong_leader=True,
            ),
            model="example/model",
        )

        self.assertEqual(result["action"], "STAY_SILENT")
        self.assertEqual(result["attempt_count"], 1)
        self.assertEqual(result["validation_reason"], "INVALID_ACTION")

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_ask_is_allowed_for_a_weak_unique_leader(self, client):
        client.return_value.chat.completions.create.return_value = response(
            json.dumps(planner_payload("PREFERENCE_ELICITATION", "mood"))
        )

        result = select_llm_planner(
            valid_actions=["STAY_SILENT", "PREFERENCE_ELICITATION"],
            trigger_type="USER_REQUEST",
            advisor_context=preference_invariant_context(unique_leader=True),
            model="example/model",
        )

        self.assertEqual(result["action"], "PREFERENCE_ELICITATION")
        self.assertEqual(result["feature_id"], "mood")
        self.assertEqual(result["validation_status"], "VALID")
        self.assertEqual(result["attempt_count"], 1)

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_silence_is_not_offered_after_a_pause_when_guide_changes_the_next_book(
        self, client,
    ):
        client.return_value.chat.completions.create.return_value = response(
            json.dumps(planner_payload("GUIDED_REVIEW", ""))
        )
        advisor_context = preference_invariant_context(unique_leader=True)
        advisor_context["session"]["current_process_queue"] = ["B02", "B01"]

        result = select_llm_planner(
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            trigger_type="USER_REQUEST",
            request_reason="USER_PAUSED",
            advisor_context=advisor_context,
            model="example/model",
        )

        schema = client.return_value.chat.completions.create.call_args.kwargs[
            "response_format"
        ]["json_schema"]["schema"]
        selectable = [
            option["properties"]["action"]["enum"]
            for option in schema["properties"]["selection"]["anyOf"]
        ]
        self.assertEqual(selectable, [["GUIDED_REVIEW"]])
        self.assertEqual(result["action"], "GUIDED_REVIEW")

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_silence_stays_available_when_guide_keeps_the_next_book(self, client):
        client.return_value.chat.completions.create.return_value = response(
            json.dumps(planner_payload("STAY_SILENT", ""))
        )
        advisor_context = preference_invariant_context(unique_leader=True)
        advisor_context["session"]["current_process_queue"] = ["B01", "B02"]

        result = select_llm_planner(
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            trigger_type="USER_REQUEST",
            request_reason="USER_PAUSED",
            advisor_context=advisor_context,
            model="example/model",
        )

        self.assertEqual(result["action"], "STAY_SILENT")
        self.assertEqual(result["validation_status"], "VALID")

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_ask_for_a_public_leader_separator_does_not_retry(self, client):
        client.return_value.chat.completions.create.return_value = response(
            json.dumps(planner_payload("PREFERENCE_ELICITATION", "mood"))
        )

        result = select_llm_planner(
            valid_actions=["STAY_SILENT", "PREFERENCE_ELICITATION"],
            trigger_type="USER_REQUEST",
            advisor_context=preference_invariant_context(),
            model="example/model",
        )

        self.assertEqual(result["action"], "PREFERENCE_ELICITATION")
        self.assertEqual(result["attempt_count"], 1)
        self.assertFalse(result["invalid_selection_fallback"])

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_ask_schema_has_only_the_minimax_leader_split_feature(self, client):
        client.return_value.chat.completions.create.return_value = response(
            json.dumps(planner_payload("PREFERENCE_ELICITATION", "mood"))
        )

        result = select_llm_planner(
            valid_actions=[
                "STAY_SILENT", "PREFERENCE_ELICITATION",
            ],
            trigger_type="USER_REQUEST",
            advisor_context=preference_invariant_context(),
            model="example/model",
        )

        self.assertEqual(result["action"], "PREFERENCE_ELICITATION")
        self.assertEqual(result["feature_id"], "mood")
        self.assertEqual(result["attempt_count"], 1)
        self.assertFalse(result["invalid_selection_fallback"])
        schema = client.return_value.chat.completions.create.call_args.kwargs["response_format"]["json_schema"]["schema"]
        ask_branch = next(
            branch for branch in schema["properties"]["selection"]["anyOf"]
            if branch["properties"]["action"]["enum"] == ["PREFERENCE_ELICITATION"]
        )
        self.assertEqual(
            ask_branch["properties"]["feature_id"]["enum"], ["mood"],
        )

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_query_retry_rejects_an_unavailable_ask_without_a_third_call(
        self, client,
    ):
        client.return_value.chat.completions.create.side_effect = [
            response(json.dumps(planner_payload("QUERY_REFORMULATION", "pace"))),
            response(json.dumps(planner_payload("PREFERENCE_ELICITATION", "pace"))),
        ]

        result = select_llm_planner(
            valid_actions=[
                "STAY_SILENT", "PREFERENCE_ELICITATION", "QUERY_REFORMULATION",
            ],
            trigger_type="USER_REQUEST",
            advisor_context=query_invariant_context(["B01"]),
            model="example/model",
        )

        self.assertTrue(result["invalid_selection_fallback"])
        self.assertEqual(
            result["validation_reason"],
            "INVALID_ACTION",
        )
        self.assertEqual(result["attempt_count"], 2)
        self.assertEqual(client.return_value.chat.completions.create.call_count, 2)

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_non_minimax_ask_cannot_reach_query_retry(self, client):
        value = preference_invariant_context()
        preference_card = next(
            card for card in value["action_cards"]
            if card["action"] == "PREFERENCE_ELICITATION"
        )
        preference_card["consequence_projection"] = {
            "response_groups_by_feature": {
                "pace": {"matching_book_ids_by_answer": {"fast": ["B01"]}},
            },
        }
        client.return_value.chat.completions.create.return_value = response(
            json.dumps(planner_payload("PREFERENCE_ELICITATION", "pace"))
        )

        result = select_llm_planner(
            valid_actions=[
                "STAY_SILENT", "PREFERENCE_ELICITATION", "QUERY_REFORMULATION",
            ],
            trigger_type="USER_REQUEST",
            advisor_context=value,
            model="example/model",
        )

        self.assertTrue(result["invalid_selection_fallback"])
        self.assertEqual(result["validation_reason"], "INVALID_FEATURE")
        self.assertEqual(result["attempt_count"], 1)
        self.assertEqual(client.return_value.chat.completions.create.call_count, 1)

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_query_without_existing_candidate_does_not_retry(self, client):
        client.return_value.chat.completions.create.return_value = response(
            json.dumps(planner_payload("QUERY_REFORMULATION", "pace"))
        )

        result = select_llm_planner(
            valid_actions=["STAY_SILENT", "QUERY_REFORMULATION"],
            trigger_type="USER_REQUEST",
            advisor_context=query_invariant_context([]),
            model="example/model",
        )

        self.assertEqual(result["action"], "QUERY_REFORMULATION")
        self.assertEqual(result["attempt_count"], 1)
        self.assertIsNone(result["planner_retry_request_snapshot"])
        self.assertEqual(client.return_value.chat.completions.create.call_count, 1)

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_query_without_public_proof_of_a_matching_candidate_does_not_crash(
        self, client,
    ):
        client.return_value.chat.completions.create.return_value = response(
            json.dumps(planner_payload("QUERY_REFORMULATION", "pace"))
        )

        result = select_llm_planner(
            valid_actions=["STAY_SILENT", "QUERY_REFORMULATION"],
            trigger_type="USER_REQUEST",
            advisor_context=context(),
            model="example/model",
        )

        self.assertEqual(result["action"], "QUERY_REFORMULATION")
        self.assertEqual(result["attempt_count"], 1)
        self.assertIsNone(result["planner_retry_request_snapshot"])

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_query_retry_falls_back_after_its_single_invalid_response(self, client):
        client.return_value.chat.completions.create.side_effect = [
            response(json.dumps(planner_payload("QUERY_REFORMULATION", "pace"))),
            response("NONE"),
        ]

        result = select_llm_planner(
            valid_actions=["STAY_SILENT", "QUERY_REFORMULATION"],
            trigger_type="USER_REQUEST",
            advisor_context=query_invariant_context(["B01"]),
            model="example/model",
        )

        self.assertTrue(result["invalid_selection_fallback"])
        self.assertEqual(result["validation_reason"], "REFUSAL")
        self.assertEqual(result["attempt_count"], 2)
        self.assertEqual(client.return_value.chat.completions.create.call_count, 2)


class PlannerVoteTests(unittest.TestCase):
    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_three_invalid_query_retries_record_six_calls_and_fall_back(self, client):
        client.return_value.chat.completions.create.side_effect = [
            response(json.dumps(planner_payload("QUERY_REFORMULATION", "pace"))),
            response(json.dumps(planner_payload("PREFERENCE_ELICITATION", "pace"))),
        ] * 3

        result = select_llm_planner(
            valid_actions=[
                "STAY_SILENT", "PREFERENCE_ELICITATION", "QUERY_REFORMULATION",
            ],
            trigger_type="USER_REQUEST",
            advisor_context=query_invariant_context(["B01"]),
            model="example/model",
        )

        self.assertTrue(result["invalid_selection_fallback"])
        self.assertEqual(result["attempt_count"], 6)
        self.assertEqual(result["logical_call_count"], 6)
        self.assertEqual(
            result["planner_vote"]["outcome"], "NO_VALID_SAMPLE",
        )
        self.assertEqual(client.return_value.chat.completions.create.call_count, 6)

    @patch("advisor.policy.guide_specialist.create_llm_client")
    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_guide_after_an_early_vote_agreement_records_all_three_calls(
        self, planner_client, guide_client,
    ):
        planner_client.return_value.chat.completions.create.side_effect = [
            response(json.dumps(planner_payload("GUIDED_REVIEW", "")))
            for _ in range(2)
        ]
        guide_client.return_value.chat.completions.create.return_value = response(
            json.dumps({"guide_feature_ids": {"B01": "pace", "B02": "mood"}}),
        )

        result = select_llm_advisor_action(
            valid_actions=["STAY_SILENT", "GUIDED_REVIEW"],
            trigger_type="USER_REQUEST",
            advisor_context=context(),
            model="example/model",
        )

        self.assertEqual(result["action"], "GUIDED_REVIEW")
        self.assertEqual(result["guide_order"], ["B01", "B02"])
        self.assertEqual(result["attempt_count"], 3)
        self.assertEqual(result["logical_call_count"], 3)
        self.assertEqual(
            result["role_call_counts"],
            {"planner": 2, "guide_specialist": 1, "item_detail_specialist": 0},
        )
        self.assertEqual(planner_client.return_value.chat.completions.create.call_count, 2)
        self.assertEqual(guide_client.return_value.chat.completions.create.call_count, 1)

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_three_samples_choose_the_majority_executable_selection(self, client):
        first = planner_payload("PREFERENCE_ELICITATION", "mood")
        first["reason"] = "First matching vote."
        second = planner_payload("PREFERENCE_ELICITATION", "mood")
        second["reason"] = "Second matching vote."
        client.return_value.chat.completions.create.side_effect = [
            response(json.dumps(first)),
            response(json.dumps(planner_payload("STAY_SILENT", ""))),
            response(json.dumps(second)),
        ]

        result = select_llm_planner(
            valid_actions=["STAY_SILENT", "PREFERENCE_ELICITATION"],
            trigger_type="USER_REQUEST",
            advisor_context=preference_invariant_context(),
            model="example/model",
        )

        self.assertEqual(result["action"], "PREFERENCE_ELICITATION")
        self.assertEqual(result["feature_id"], "mood")
        self.assertEqual(result["reason"], "First matching vote.")
        self.assertEqual(result["attempt_count"], 3)
        self.assertEqual(result["logical_call_count"], 3)
        self.assertEqual(result["planner_vote"]["outcome"], "MAJORITY")
        self.assertEqual(result["planner_vote"]["winning_sample_number"], 1)
        self.assertEqual(
            result["planner_vote"]["selections"],
            [
                {
                    "action": "PREFERENCE_ELICITATION", "feature_id": "mood",
                    "book_id": "", "vote_count": 2, "sample_numbers": [1, 3],
                },
                {
                    "action": "STAY_SILENT", "feature_id": "", "book_id": "",
                    "vote_count": 1, "sample_numbers": [2],
                },
            ],
        )
        self.assertEqual(
            [attempt["planner_vote_sample"] for attempt in result["validation_attempts"]],
            [1, 2, 3],
        )

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_two_agreeing_samples_skip_the_third_draw(self, client):
        client.return_value.chat.completions.create.side_effect = [
            response(json.dumps(planner_payload("PREFERENCE_ELICITATION", "mood"))),
            response(json.dumps(planner_payload("PREFERENCE_ELICITATION", "mood"))),
        ]

        result = select_llm_planner(
            valid_actions=["STAY_SILENT", "PREFERENCE_ELICITATION"],
            trigger_type="USER_REQUEST",
            advisor_context=preference_invariant_context(),
            model="example/model",
        )

        self.assertEqual(result["action"], "PREFERENCE_ELICITATION")
        self.assertEqual(result["planner_vote"]["outcome"], "EARLY_AGREEMENT")
        self.assertEqual(result["planner_vote"]["sample_count"], 2)
        self.assertEqual(client.return_value.chat.completions.create.call_count, 2)

    @patch("advisor.policy.llm_selector.create_llm_client")
    def test_three_way_vote_tie_uses_the_first_valid_selection(self, client):
        client.return_value.chat.completions.create.side_effect = [
            response(json.dumps(planner_payload("PREFERENCE_ELICITATION", "mood"))),
            response(json.dumps(planner_payload("STAY_SILENT", ""))),
            response(json.dumps(planner_payload("GUIDED_REVIEW", ""))),
        ]

        result = select_llm_planner(
            valid_actions=[
                "STAY_SILENT", "PREFERENCE_ELICITATION", "GUIDED_REVIEW",
            ],
            trigger_type="USER_REQUEST",
            advisor_context=preference_invariant_context(),
            model="example/model",
        )

        self.assertEqual(result["action"], "PREFERENCE_ELICITATION")
        self.assertEqual(result["planner_vote"]["outcome"], "THREE_WAY_TIE_FIRST_VALID")
        self.assertEqual(result["planner_vote"]["winning_sample_number"], 1)


if __name__ == "__main__":
    unittest.main()
