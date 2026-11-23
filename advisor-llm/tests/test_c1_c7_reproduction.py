"""Reproductions for the C1--C7 audit findings.

Each test exercises the production contract that closed a C1--C7 finding.
They are regressions, not permissive alternatives or expected failures.
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.actions.query_reformulation import unincorporated_query_context
from advisor.policy.fixed_priority import select_fixed_priority_action
from completion import capture_llm_usage, current_llm_usage_events, usage_snapshot
from config import ADVISOR_LLM
from experiment.recommender_ledger import RecommenderResponseLedger
from experiment.snapshot import advisor_policy_snapshot, environment_version
from feature_space import FEATURE_DOMAINS
from session import (
    _initial_session_state,
    _selector_decision_usage,
    run_advisor_after_item_detail,
    run_recommender_round,
    run_user_decisions,
)
from user import User, user_realization_key


def _preferences():
    return {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}


def _book(book_id="B01", *, features=None):
    return {
        "book_id": book_id,
        "title": book_id,
        "author": "Author",
        "features": dict(features or _preferences()),
        "advisor_constraint_violations": [],
    }


def _exposure(book_id="B01", *, visible_features=None, seen=True):
    return {
        "exposure_id": f"E-{book_id}",
        "book_id": book_id,
        "recommender_id": "R1",
        "rank": 1,
        "request_id": "Q01",
        "active": True,
        "seen": seen,
        "visible_features": dict(visible_features or {}),
        "violated_constraints": [],
    }


class C1C7ReproductionTests(unittest.TestCase):
    def test_c1_policy_only_planner_change_does_not_change_environment_version(self):
        """The Planner budget is policy configuration, not shared environment."""
        before = environment_version()
        policy_before = advisor_policy_snapshot()
        parameters = ADVISOR_LLM["task_parameters"]["selector"]
        with patch.dict(
            parameters,
            {"max_tokens": parameters["max_tokens"] + 1},
        ):
            after = environment_version()
            policy_after = advisor_policy_snapshot()
        self.assertEqual(before["sha256"], after["sha256"])
        self.assertNotEqual(policy_before["sha256"], policy_after["sha256"])

    def test_c2_total_only_provider_cost_is_not_discarded(self):
        """A provider total is a known total even when its split is unknown."""
        usage = _selector_decision_usage({
            "validation_attempts": [{
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 3,
                    "total_tokens": 13,
                    "total_cost_usd": 0.125,
                },
            }],
        })
        self.assertIsNone(usage["input_cost_usd"])
        self.assertIsNone(usage["output_cost_usd"])
        self.assertEqual(usage["total_cost_usd"], 0.125)
        snapshot = usage_snapshot([{
            "actor": "ADVISOR",
            "task": "selector",
            "model": "provider/model",
            "status": "OK",
            "duration_seconds": 0.0,
            "input_tokens": 10,
            "output_tokens": 3,
            "total_tokens": 13,
            "total_cost_usd": 0.125,
        }], [])
        self.assertEqual(snapshot["llm_total_cost_usd"], 0.125)
        self.assertIsNone(snapshot["llm_input_cost_usd"])
        self.assertIsNone(snapshot["llm_output_cost_usd"])

    def test_c3_lazy_environment_cost_has_shared_provenance_in_cold_and_warm_arms(self):
        """The materialization cost belongs to the shared Q key, never first arm."""
        def materialize_environment(*_args, **_kwargs):
            events = current_llm_usage_events()
            self.assertIsNotNone(events)
            events.append({
                "actor": "R1",
                "task": "initial_recommendation",
                "model": "test-model",
                "max_tokens": 1,
                "source": "TEST",
                "status": "OK",
                "duration_seconds": 0.0,
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
                "input_cost_usd": 0.10,
                "output_cost_usd": 0.15,
                "total_cost_usd": 0.25,
            })
            return []

        with tempfile.TemporaryDirectory() as directory, \
             patch("session.run_recommenders", side_effect=materialize_environment), \
             patch("session.extract_recommendation_batch", return_value={"books": []}), \
             patch("session._profile_books", return_value=[]):
            ledger = RecommenderResponseLedger(directory)
            cold_user = User(_preferences(), choice_acceptance_k=4)
            cold_user.start_session()
            cold = _initial_session_state("Find a book.", {}, cold_user)
            cold.update({
                "episode_id": "E1",
                "environment_version": "env",
                "current_query_key": "PREFERENCE:pace=fast",
                "current_query": "Find a fast book.",
            })
            cold_events = []
            with capture_llm_usage(cold_events):
                run_recommender_round(
                    cold, cold_user, advisor_enabled=False,
                    recommender_response_ledger=ledger,
                )

            warm_user = User(_preferences(), choice_acceptance_k=4)
            warm_user.start_session()
            warm = _initial_session_state("Find a book.", {}, warm_user)
            warm.update({
                "episode_id": "E1",
                "environment_version": "env",
                "current_query_key": "PREFERENCE:pace=fast",
                "current_query": "Find a fast book.",
            })
            warm_events = []
            with capture_llm_usage(warm_events):
                run_recommender_round(
                    warm, warm_user, advisor_enabled=False,
                    recommender_response_ledger=ledger,
                )

        self.assertEqual(len(cold_events), 1)
        self.assertEqual(warm_events, [])
        self.assertEqual(
            [unit["usage"] for unit in cold["shared_lazy_environment_units"]],
            [unit["usage"] for unit in warm["shared_lazy_environment_units"]],
        )
        self.assertEqual(
            cold["shared_lazy_environment_units"][0]["usage"]["llm_total_cost_usd"],
            0.25,
        )
        self.assertTrue(cold["shared_lazy_environment_units"][0]["materialized"])
        self.assertFalse(warm["shared_lazy_environment_units"][0]["materialized"])

    def test_c4_visible_item_detail_names_the_feature_and_value(self):
        """A User cannot interpret a bare JSON value as a book detail."""
        preferences = _preferences()
        user = User(preferences, choice_acceptance_k=10)
        user.start_session()
        unknown = {"characterization", "storyline"}
        visible = {
            feature: preferences[feature]
            for feature in FEATURE_DOMAINS
            if feature not in unknown
        }
        canonical = dict(preferences)
        for feature in unknown:
            canonical[feature] = next(
                value for value in FEATURE_DOMAINS[feature]
                if value != preferences[feature]
            )
        user.update_book_evidence("B01", visible)
        user.evaluate_book("B01")
        state = _initial_session_state("Find a book.", {}, user)
        state.update({
            "initiative": "USER",
            "books": [_book(features=canonical)],
            "exposures": [_exposure(visible_features=visible)],
        })
        state = run_user_decisions(state, user, advisor_enabled=True)
        self.assertEqual(state["initiative"], "ITEM_DETAIL")
        state = run_advisor_after_item_detail(
            state, user, advisor_policy=select_fixed_priority_action,
        )
        detail = state["item_detail_history"][-1]
        message = next(
            event["data"]["text"]
            for event in state["evaluation_events"]
            if event["type"] == "VISIBLE_MESSAGE"
            and event["data"]["message_type"] == "ITEM_DETAIL_RESPONSE"
        )
        self.assertIn(detail["feature"], message)
        self.assertIn(detail["value"].replace("_", " "), message)
        self.assertIn(detail["book_id"], message)
        self.assertIn("B01", message)
        self.assertNotIn('{"value"', message)
        self.assertEqual(detail["technical_response"], {
            "value": detail["value"],
        })

    def test_c5_request_identity_scopes_latent_profile_and_user_draws(self):
        """Replications share a seed, but distinct requests must not share a User."""
        common = {
            "profile_id": "reader-1",
            "source": {"dataset": "TEST", "record_id": "record-1"},
            "eligible_prior_history": [],
            "seed": 42,
        }
        left_key = user_realization_key(
            **common,
            request={"query": "Find a mystery."},
        )
        right_key = user_realization_key(
            **common,
            request={"query": "Find a romance."},
        )
        left = User(seed=42, user_id="reader-1", user_realization_key=left_key)
        right = User(seed=42, user_id="reader-1", user_realization_key=right_key)
        left.start_session()
        right.start_session()
        self.assertNotEqual(left.user_realization_key, right.user_realization_key)
        self.assertNotEqual(
            left.continuation_rng.random(), right.continuation_rng.random()
        )

    def test_c6_preference_already_explicit_in_q0_cannot_create_later_query(self):
        """Q0 has already incorporated this exact public preference."""
        user = User(
            latent_preferences={"pace": "fast"},
            choice_acceptance_k=4,
        )
        user.start_session({"pace": ["fast"]})
        self.assertEqual(
            unincorporated_query_context(
                user,
                {},
                ["Q0"],
                {"revealed_preferences": {"pace": ["fast"]}},
            ),
            {"constraints": {}, "revealed_preferences": {}},
        )

    def test_c7_current_snapshot_declares_a2_and_endorsement_contract(self):
        """The machine-readable snapshot is the source of replay semantics."""
        policy = advisor_policy_snapshot()
        self.assertIn(
            "ENDORSE_BOOK: a librarian's book talk",
            policy["roles"]["planner"]["prompt"]["text"],
        )
        self.assertEqual(
            set(policy["roles"]),
            {
                "planner",
                "guide_specialist",
                "item_detail_common_rule",
            },
        )

    def test_c7_documentation_matches_the_current_contract(self):
        """The human protocol must mirror the current A2/User contract."""
        plan = (ROOT / "EXPERIMENT_PLAN.md").read_text(encoding="utf-8")
        self.assertNotIn("horizonte 70", plan)
        self.assertNotIn("Não revela fatos novos", plan)
        self.assertNotIn("no máximo uma vez por obra em cada fase", plan)
        self.assertIn("`episode_horizon_steps=45`", plan)
        self.assertIn("`abandonment_reference_steps=70`", plan)
        self.assertIn("divulga exatamente uma feature canônica", plan)
        self.assertIn("não é incorporada como evidência", plan)
        self.assertIn("chave finita `Q(feature=preferência pública exata)`", plan)
        self.assertIn("Planner → Guide specialist", plan)
        self.assertIn("regra determinística do ambiente", plan)
        self.assertIn("iniciado genericamente pelo User", plan)
        self.assertIn("custo ambiental compartilhado", plan)


if __name__ == "__main__":
    unittest.main()
