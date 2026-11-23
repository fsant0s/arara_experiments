import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from advisor.policy import (
    FIXED_SEQUENCE,
    select_fixed_priority_action,
    select_uniform_valid_action,
)
from advisor.policy.deterministic_heuristic import select_heuristic_action
from advisor.selector_contract import SELECTOR_ACTIONS
from feature_space import FEATURE_DOMAINS


class LastRng:
    def choice(self, values):
        return values[-1]

    def sample(self, values, k):
        return list(values[-k:])


class RecordingRng(LastRng):
    def __init__(self):
        self.choice_domains = []

    def choice(self, values):
        self.choice_domains.append(list(values))
        return values[0]


class NoParameterRng:
    """Permits no draw: a singleton parameter must not consume RNG state."""

    def choice(self, _):
        raise AssertionError("structural singleton must not draw from RNG")

    def sample(self, _, __):
        raise AssertionError("structural singleton must not sample from RNG")


class BaselinePolicyTests(unittest.TestCase):
    @staticmethod
    def advisor_context(
        guide_book_ids=("B01", "B02"),
        features=None,
        query_feature_ids=("pace",),
        endorse_book_ids=None,
    ):
        return {
            "session": {"revealed_preferences": {}},
            "advisor_catalog": [
                {
                    "book_id": book_id,
                    "canonical_features": features or {
                        feature: values[0]
                        for feature, values in FEATURE_DOMAINS.items()
                    },
                    "hard_constraint_violations": [],
                    "exposures": [{
                        "active": True,
                        "seen": False,
                        "rank": index + 1,
                        "recommender_id": "R1",
                    }],
                }
                for index, book_id in enumerate(guide_book_ids)
            ],
            "action_cards": [
                {
                    "action": "STAY_SILENT",
                    "parameters": {},
                    "transition": {},
                },
                {
                    "action": "PREFERENCE_ELICITATION",
                    "parameters": {"feature_id": {
                        "allowed_values": list(FEATURE_DOMAINS),
                    }},
                    "transition": {},
                },
                {
                    "action": "GUIDED_REVIEW",
                    "parameters": {"guide_order": {
                        "must_be_permutation_of_active_book_ids": True,
                    }, "guide_feature_ids": {
                        "domains_by_book": {
                            book_id: list(FEATURE_DOMAINS)
                            for book_id in guide_book_ids
                        },
                    }},
                    "transition": {},
                },
                {
                    "action": "QUERY_REFORMULATION",
                    "parameters": {"feature_id": {
                        "allowed_values": list(query_feature_ids),
                    }},
                    "transition": {},
                },
                {
                    "action": "ENDORSE_BOOK",
                    "parameters": {"book_id": {
                        "allowed_values": list(
                            guide_book_ids if endorse_book_ids is None
                            else endorse_book_ids
                        ),
                    }},
                    "transition": {},
                },
            ],
        }

    @staticmethod
    def history(action_count):
        return [
            {"actor": "ADVISOR", "action": "STAY_SILENT"}
            for _ in range(action_count)
        ]

    def test_uniform_selects_only_a_listed_parameter(self):
        selection = select_uniform_valid_action(
            rng=LastRng(),
            valid_actions=["PREFERENCE_ELICITATION"],
            advisor_context=self.advisor_context(),
        )
        self.assertEqual(selection["feature_id"], list(FEATURE_DOMAINS)[-1])

    def test_uniform_selects_a_permutation_for_guided_review(self):
        selection = select_uniform_valid_action(
            rng=LastRng(),
            valid_actions=["GUIDED_REVIEW"],
            advisor_context=self.advisor_context(),
        )
        self.assertEqual(selection["feature_id"], "")
        self.assertEqual(selection["guide_order"], ["B01", "B02"])
        self.assertEqual(
            selection["guide_feature_ids"],
            {
                "B01": list(FEATURE_DOMAINS)[-1],
                "B02": list(FEATURE_DOMAINS)[-1],
            },
        )

    def test_singleton_parameters_are_shared_without_uniform_rng(self):
        singleton_preference = self.advisor_context(
            features={"pace": ["fast"]},
        )
        singleton_preference["action_cards"][1]["parameters"][
            "feature_id"
        ]["allowed_values"] = ["pace"]
        preference = select_uniform_valid_action(
            rng=NoParameterRng(),
            valid_actions=["PREFERENCE_ELICITATION"],
            advisor_context=singleton_preference,
        )
        self.assertEqual(preference["feature_id"], "pace")
        self.assertEqual(preference["parameter_source"], "STRUCTURAL_SINGLETON")

        singleton_guide = self.advisor_context(guide_book_ids=("B01",))
        singleton_guide["action_cards"][2]["parameters"][
            "guide_feature_ids"
        ]["domains_by_book"] = {"B01": ["pace"]}
        guide = select_uniform_valid_action(
            rng=NoParameterRng(),
            valid_actions=["GUIDED_REVIEW"],
            advisor_context=singleton_guide,
        )
        self.assertEqual(guide["guide_order"], ["B01"])
        self.assertEqual(guide["guide_feature_ids"], {"B01": "pace"})
        self.assertEqual(guide["parameter_source"], "STRUCTURAL_SINGLETON")

        singleton_query = self.advisor_context(query_feature_ids=("pace",))
        query = select_uniform_valid_action(
            rng=NoParameterRng(),
            valid_actions=["QUERY_REFORMULATION"],
            advisor_context=singleton_query,
        )
        self.assertEqual(query["feature_id"], "pace")
        self.assertEqual(query["parameter_source"], "STRUCTURAL_SINGLETON")

        empty_guide = self.advisor_context(guide_book_ids=())
        empty = select_uniform_valid_action(
            rng=NoParameterRng(),
            valid_actions=["GUIDED_REVIEW"],
            advisor_context=empty_guide,
        )
        self.assertEqual(empty["guide_order"], [])
        self.assertEqual(empty["guide_feature_ids"], {})
        self.assertEqual(empty["parameter_source"], "STRUCTURAL_SINGLETON")
        self.assertEqual(empty["structural_singleton_reason"], "EMPTY_DOMAIN")

    def test_fixed_and_heuristic_mark_the_same_guide_singleton(self):
        context = self.advisor_context(guide_book_ids=("B01",))
        context["action_cards"][2]["parameters"][
            "guide_feature_ids"
        ]["domains_by_book"] = {"B01": ["pace"]}
        fixed = select_fixed_priority_action(
            valid_actions=["GUIDED_REVIEW"],
            advisor_context=context,
            interaction_history=self.history(1),
        )
        self.assertEqual(fixed["parameter_source"], "STRUCTURAL_SINGLETON")

        heuristic_context = {
            **context,
            "session": {
                "revealed_preferences": {},
                "guide_order_domain": ["B01"],
                "current_process_queue": ["B02"],
                "user_transition": {"processing_feasibility": {}},
            },
        }
        heuristic = select_heuristic_action(
            valid_actions=["GUIDED_REVIEW"],
            advisor_context=heuristic_context,
        )
        self.assertEqual(heuristic["action"], "GUIDED_REVIEW")
        self.assertEqual(heuristic["parameter_source"], "STRUCTURAL_SINGLETON")

    def test_uniform_is_reproducible_and_can_repeat(self):
        context = self.advisor_context()
        first_rng = random.Random("paired-seed")
        second_rng = random.Random("paired-seed")
        first = [
            select_uniform_valid_action(
                rng=first_rng,
                valid_actions=list(SELECTOR_ACTIONS),
                advisor_context=context,
            )
            for _ in range(8)
        ]
        second = [
            select_uniform_valid_action(
                rng=second_rng,
                valid_actions=list(SELECTOR_ACTIONS),
                advisor_context=context,
            )
            for _ in range(8)
        ]
        self.assertEqual(first, second)

        repeated = [
            select_uniform_valid_action(
                rng=LastRng(),
                valid_actions=["PREFERENCE_ELICITATION"],
                advisor_context=context,
            )
            for _ in range(2)
        ]
        self.assertEqual(repeated[0], repeated[1])

    def test_uniform_samples_only_structurally_executable_actions(self):
        rng = RecordingRng()
        executable = [
            "STAY_SILENT",
            "PREFERENCE_ELICITATION",
            "GUIDED_REVIEW",
        ]
        selection = select_uniform_valid_action(
            rng=rng,
            valid_actions=executable,
            advisor_context=self.advisor_context(query_feature_ids=()),
        )

        self.assertEqual(rng.choice_domains[0], sorted(executable))
        self.assertIn(selection["action"], executable)
        self.assertNotIn("QUERY_REFORMULATION", rng.choice_domains[0])

    def test_parameterless_query_is_a_contract_error_not_a_silent_fallback(self):
        context = self.advisor_context(query_feature_ids=())
        with self.assertRaisesRegex(ValueError, "requires feature_id values"):
            select_uniform_valid_action(
                rng=LastRng(),
                valid_actions=["QUERY_REFORMULATION"],
                advisor_context=context,
            )

    def test_parameterless_endorsement_is_a_contract_error_not_a_silent_fallback(self):
        context = self.advisor_context(endorse_book_ids=())
        with self.assertRaisesRegex(ValueError, "requires book_id values"):
            select_uniform_valid_action(
                rng=LastRng(),
                valid_actions=["ENDORSE_BOOK"],
                advisor_context=context,
            )
        with self.assertRaisesRegex(ValueError, "requires book_id values"):
            select_fixed_priority_action(
                valid_actions=list(SELECTOR_ACTIONS),
                advisor_context=context,
                interaction_history=self.history(2),
            )

    def test_fixed_skips_unavailable_endorsement_and_consumes_its_cycle_position(self):
        history = self.history(2)
        executable = [
            "STAY_SILENT",
            "PREFERENCE_ELICITATION",
            "GUIDED_REVIEW",
        ]
        skipped = select_fixed_priority_action(
            valid_actions=executable,
            advisor_context=self.advisor_context(endorse_book_ids=()),
            interaction_history=history,
        )

        self.assertEqual(skipped["action"], "STAY_SILENT")
        self.assertEqual(skipped["fixed_cycle_positions_consumed"], 2)
        self.assertEqual(
            skipped["fixed_skipped_unavailable"],
            [{
                "cycle_position": 2,
                "action": "ENDORSE_BOOK",
                "feature_id": "",
            }],
        )

        next_selection = select_fixed_priority_action(
            valid_actions=executable,
            advisor_context=self.advisor_context(endorse_book_ids=()),
            interaction_history=[
                *history,
                {
                    "actor": "ADVISOR",
                    "action": skipped["action"],
                    "fixed_cycle_positions_consumed": skipped[
                        "fixed_cycle_positions_consumed"
                    ],
                },
            ],
        )
        self.assertEqual(next_selection["action"], "PREFERENCE_ELICITATION")

    def test_fixed_endorses_the_queue_head_when_available(self):
        selection = select_fixed_priority_action(
            valid_actions=list(SELECTOR_ACTIONS),
            advisor_context=self.advisor_context(),
            interaction_history=self.history(2),
        )
        self.assertEqual(selection["action"], "ENDORSE_BOOK")
        self.assertEqual(selection["book_id"], "B01")
        self.assertEqual(selection["feature_id"], "")
        self.assertEqual(selection["fixed_cycle_positions_consumed"], 1)
        self.assertEqual(selection["fixed_skipped_unavailable"], [])

    def test_fixed_follows_the_complete_documented_sequence(self):
        context = self.advisor_context()
        for index, (expected_action, expected_feature) in enumerate(FIXED_SEQUENCE):
            with self.subTest(index=index):
                selection = select_fixed_priority_action(
                    valid_actions=list(SELECTOR_ACTIONS),
                    advisor_context=context,
                    interaction_history=self.history(index),
                )
                self.assertEqual(selection["action"], expected_action)
                self.assertEqual(
                    selection["feature_id"],
                    expected_feature,
                )
                self.assertEqual(
                    selection["guide_order"],
                    ["B01", "B02"]
                    if expected_action == "GUIDED_REVIEW" else [],
                )
                self.assertEqual(
                    selection["guide_feature_ids"],
                    {"B01": "pace", "B02": "pace"}
                    if expected_action == "GUIDED_REVIEW" else {},
                )
                self.assertEqual(
                    selection["book_id"],
                    "B01" if expected_action == "ENDORSE_BOOK" else "",
                )

        repeated = select_fixed_priority_action(
            valid_actions=list(SELECTOR_ACTIONS),
            advisor_context=context,
            interaction_history=self.history(len(FIXED_SEQUENCE)),
        )
        self.assertEqual(repeated["action"], "PREFERENCE_ELICITATION")
        self.assertEqual(repeated["feature_id"], "pace")

    def test_fixed_order_ignores_catalog_features_and_revealed_preferences(self):
        first_context = self.advisor_context(features={
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        })
        second_context = self.advisor_context(features={
            feature: values[-1]
            for feature, values in FEATURE_DOMAINS.items()
        })
        second_context["session"]["revealed_preferences"] = {
            "pace": ["fast"],
        }
        first = select_fixed_priority_action(
            valid_actions=list(SELECTOR_ACTIONS),
            advisor_context=first_context,
            interaction_history=self.history(1),
        )
        second = select_fixed_priority_action(
            valid_actions=list(SELECTOR_ACTIONS),
            advisor_context=second_context,
            interaction_history=self.history(1),
        )
        self.assertEqual(first, second)
        self.assertEqual(first["guide_order"], ["B01", "B02"])


if __name__ == "__main__":
    unittest.main()
