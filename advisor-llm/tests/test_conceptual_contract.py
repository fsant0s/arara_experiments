import sys
import unittest
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.canonical_evidence import undisclosed_feature_ids
from advisor.selector_contract import (
    DELIBERATION_RECORD_SCOPE,
    DELIBERATION_USES_TRAINING,
    INTERNAL_DELIBERATION_ROLES,
    INTERNAL_DELIBERATION_STAGES,
    SELECTOR_ACTIONS,
    assert_advisor_context,
    assert_internal_deliberation_context,
)
from feature_space import FEATURE_DOMAINS
from session import run_advisor_decision
from user import User


def make_user():
    preferences = {
        feature: values[0]
        for feature, values in FEATURE_DOMAINS.items()
    }
    user = User(latent_preferences=preferences)
    user.start_session()
    return user


def advisor_turn_state():
    return {
        "status": "RUNNING",
        "initiative": "ADVISOR",
        "books": [],
        "exposures": [],
        "query_constraints": {},
        "current_query": "Recommend a thriller.",
        "query_history": ["Recommend a thriller."],
        "incorporated_query_context": {
            "constraints": {},
            "revealed_preferences": {},
        },
        "advisor_state": None,
        "user_turns": 0,
        "progress": [],
        "unproductive_steps": 0,
        "search_willingness": 1.0,
        "interaction_effort_units": 0,
    }


class ConceptualContractTests(unittest.TestCase):
    def test_advisor_context_allows_canonical_catalog_features(self):
        assert_advisor_context({
            "advisor_catalog": [{
                "book_id": "B01",
                "features": {
                    feature: values[0]
                    for feature, values in FEATURE_DOMAINS.items()
                },
            }],
        })

    def test_advisor_context_rejects_user_private_values_recursively(self):
        for field, value in (
            ("latent_preferences", {"pace": "fast"}),
            ("perceived_utility", 0.75),
            ("complete_utility", 0.75),
            ("choice_acceptance_k", 4),
            ("draw", 0.2),
        ):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    assert_advisor_context({"nested": {field: value}})

    def test_revealing_only_a_user_preference_does_not_change_book_utility(self):
        user = make_user()
        before = user.perceived_utility({})

        user.reveal_preference("pace", "slow")

        self.assertEqual(user.perceived_utility({}), before)

    def test_revealing_a_book_fact_updates_perceived_utility(self):
        user = make_user()
        before = user.perceived_utility({})

        user.update_book_evidence("B01", {"pace": "slow"})

        self.assertGreater(
            user.book_states["B01"]["perceived_utility"],
            before,
        )

    def test_guide_feature_domain_is_the_book_specific_undisclosed_domain(self):
        domain = undisclosed_feature_ids({
            "B01": {"pace": "fast", "mood": "dark"},
        }, "B01")

        self.assertNotIn("pace", domain)
        self.assertNotIn("mood", domain)
        self.assertIn("point_of_view", domain)
        self.assertIn("background_detail", domain)

    def test_internal_deliberation_contract_is_episode_local_and_untrained(self):
        self.assertEqual(
            SELECTOR_ACTIONS,
            (
                "STAY_SILENT",
                "PREFERENCE_ELICITATION",
                "GUIDED_REVIEW",
                "QUERY_REFORMULATION",
                "ENDORSE_BOOK",
            ),
        )
        self.assertEqual(
            INTERNAL_DELIBERATION_ROLES,
            ("PLANNER",),
        )
        self.assertEqual(
            INTERNAL_DELIBERATION_STAGES,
            ("PROPOSAL", "FINAL_SELECTION"),
        )
        self.assertEqual(DELIBERATION_RECORD_SCOPE, "EPISODE")
        self.assertFalse(DELIBERATION_USES_TRAINING)

    def test_planner_has_the_internal_deliberation_privacy_boundary(self):
        safe_context = {
            "advisor_catalog": [{
                "book_id": "B01",
                "canonical_features": {"pace": "fast"},
            }],
        }
        for role in INTERNAL_DELIBERATION_ROLES:
            with self.subTest(role=role):
                assert_internal_deliberation_context(safe_context, role=role)
                with self.assertRaisesRegex(ValueError, "latent_preferences"):
                    assert_internal_deliberation_context(
                        {
                            **safe_context,
                            "latent_preferences": {"pace": "fast"},
                        },
                        role=role,
                    )

    def test_only_final_deliberated_selection_can_change_the_session(self):
        state = advisor_turn_state()
        user = make_user()
        features = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        state.update({
            "books": [
                {
                    "book_id": "B01",
                    "title": "First",
                    "author": "Author",
                    "features": features,
                    "advisor_constraint_violations": [],
                },
                {
                    "book_id": "B02",
                    "title": "Second",
                    "author": "Author",
                    "features": features,
                    "advisor_constraint_violations": [],
                },
            ],
            "exposures": [
                {
                    "exposure_id": "E01",
                    "book_id": "B01",
                    "recommender_id": "R1",
                    "rank": 1,
                    "request_id": "Q01",
                    "active": True,
                    "seen": False,
                    "visible_features": {},
                    "violated_constraints": [],
                },
                {
                    "exposure_id": "E02",
                    "book_id": "B02",
                    "recommender_id": "R1",
                    "rank": 2,
                    "request_id": "Q01",
                    "active": True,
                    "seen": False,
                    "visible_features": {},
                    "violated_constraints": [],
                },
            ],
            "guided_review_order": None,
        })
        user.reveal_preference("pace", features["pace"])
        before = {
            "query": state["current_query"],
            "exposures": deepcopy(state["exposures"]),
            "evidence": deepcopy(user.book_states),
            "guide_order": state["guided_review_order"],
            "willingness": state["search_willingness"],
            "effort": state["interaction_effort_units"],
        }
        internal_roles = []

        def planner_only_policy(**kwargs):
            context = kwargs["advisor_context"]
            assert_internal_deliberation_context(context, role="PLANNER")
            final_selection = {
                "action": "STAY_SILENT",
                "feature_id": "",
                "guide_order": [],
            }
            internal_roles.append(("PLANNER", final_selection))
            return final_selection

        result = run_advisor_decision(
            state,
            user,
            trigger_type="RECOMMENDER_RESPONSE",
            advisor_policy=planner_only_policy,
            print_fn=lambda _: None,
        )

        self.assertEqual(
            [role for role, _ in internal_roles],
            ["PLANNER"],
        )
        self.assertEqual(result["last_action"], "STAY_SILENT")
        self.assertEqual(result["current_query"], before["query"])
        self.assertEqual(result["exposures"], before["exposures"])
        self.assertEqual(user.book_states, before["evidence"])
        self.assertEqual(result["guided_review_order"], before["guide_order"])
        self.assertEqual(result["search_willingness"], before["willingness"])
        self.assertEqual(
            result["interaction_effort_units"],
            before["effort"],
        )
        events = result["evaluation_events"]
        self.assertEqual(
            [event["data"]["action"] for event in events
             if event["type"] == "ADVISOR_ACTION_SELECTED"],
            ["STAY_SILENT"],
        )
        self.assertEqual(
            [event["data"]["action"] for event in events
             if event["type"] == "ADVISOR_ACTION_COMPLETED"],
            ["STAY_SILENT"],
        )
        self.assertFalse(any(
            event["type"] == "VISIBLE_MESSAGE"
            for event in events
        ))
