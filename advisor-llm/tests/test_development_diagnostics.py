import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_space import FEATURE_DOMAINS
from metrics.development_diagnostics import calculate_development_diagnostics


def features(index):
    return {feature: values[index] for feature, values in FEATURE_DOMAINS.items()}


def episode(identifier, *, stratum, acceptance_k):
    return {
        "episode_id": identifier,
        "user": {
            "attention_stratum": stratum,
            "choice_acceptance_k": acceptance_k,
            "latent_preferences": features(0),
        },
    }


def run(identifier, *, chosen, robust, feature_index=0):
    attempts = []
    if chosen:
        attempts.append({
            "book_id": "B1",
            "request_id": "R1",
            "response": "YES",
            "acceptance_k": 4,
            "choice_evidence_status": "ROBUST" if robust else "FORCED_W0",
        })
    return {
        "episode_id": identifier,
        "terminal_status": "CHOSEN" if chosen else "ABANDONED",
        "usage": {
            "shared_preparation": {},
            "condition_execution": {},
            "actually_paid": {},
        },
        "events": [
            {"type": "SESSION_STARTED", "request_id": "R1", "user_step": 0, "data": {
                "latent_preferences": features(0),
            }},
            {"type": "RECOMMENDER_ROUND_INTEGRATED", "request_id": "R1", "user_step": 0, "data": {
                "books": [{
                    "book_id": "B1", "title": "Book", "author": "Author",
                    "features": features(feature_index),
                    "advisor_constraint_violations": [],
                }],
            }},
            {"type": "CHOICE_ATTEMPTED", "request_id": "R1", "user_step": 1, "data": {
                "attempts": attempts,
            }},
        ],
    }


def first_selection(context, action, feature_id=""):
    return {
        "type": "ADVISOR_ACTION_SELECTED",
        "request_id": "R1",
        "user_step": 0,
        "data": {
            "policy_decision_context": context,
            "final_selection": {
                "action": action,
                "feature_id": feature_id,
                "guide_order": [],
                "guide_feature_ids": {},
            },
        },
    }


class DevelopmentDiagnosticTests(unittest.TestCase):
    def test_measures_first_selection_stability_only_for_identical_public_contexts(self):
        episodes = {
            identifier: episode(identifier, stratum="T2", acceptance_k=4)
            for identifier in ("e1", "e2", "e3", "e4")
        }
        runs = [
            run("e1", chosen=False, robust=False),
            run("e2", chosen=False, robust=False),
            run("e3", chosen=False, robust=False),
            run("e4", chosen=False, robust=False),
        ]
        shared_context = {"queue": ["B1"], "valid_actions": ["STAY_SILENT"]}
        runs[0]["events"].insert(0, first_selection(
            shared_context, "STAY_SILENT",
        ))
        runs[1]["events"].insert(0, first_selection(
            shared_context, "STAY_SILENT",
        ))
        runs[2]["events"].insert(0, first_selection(
            shared_context, "GUIDED_REVIEW",
        ))
        runs[3]["events"].insert(0, first_selection(
            {"queue": ["B2"]}, "STAY_SILENT",
        ))

        report = calculate_development_diagnostics({"LLM": runs}, episodes)
        stability = report["policy_reports"]["LLM"]["first_selection_stability"]
        self.assertEqual(stability["recorded_first_selection_count"], 4)
        self.assertEqual(stability["comparable_context_group_count"], 1)
        self.assertEqual(stability["comparable_run_count"], 3)
        self.assertEqual(stability["stable_context_group_count"], 0)
        self.assertEqual(stability["unstable_context_group_count"], 1)
        self.assertEqual(stability["groups"][0]["distinct_selection_count"], 2)

    def test_reports_policy_and_observed_oracle_by_stratum_and_k(self):
        episodes = {
            "e1": episode("e1", stratum="T1", acceptance_k=2),
            "e2": episode("e2", stratum="T3", acceptance_k=6),
        }
        report = calculate_development_diagnostics({
            "LLM": [
                run("e1", chosen=True, robust=True),
                run("e2", chosen=False, robust=False),
            ],
            "BASELINE": [
                run("e1", chosen=False, robust=False),
                run("e2", chosen=True, robust=True),
            ],
        }, episodes)

        self.assertEqual(report["scope"], "OFFLINE_EVALUATION_ONLY")
        self.assertEqual(
            report["policy_reports"]["LLM"]["correct_completion_robust_only_count"],
            1,
        )
        self.assertEqual(
            report["observed_policy_oracle"]["correct_completion_robust_only_count"],
            2,
        )
        self.assertEqual(
            report["observed_policy_oracle"]["by_attention_stratum_and_k"],
            [
                {
                    "attention_stratum": "T1", "choice_acceptance_k": 2,
                    "run_count": 1, "correct_completion_robust_only_count": 1,
                    "correct_completion_robust_only_rate": 1.0,
                    "correct_completion_total_count": 1,
                    "correct_completion_total_rate": 1.0,
                },
                {
                    "attention_stratum": "T3", "choice_acceptance_k": 6,
                    "run_count": 1, "correct_completion_robust_only_count": 1,
                    "correct_completion_robust_only_rate": 1.0,
                    "correct_completion_total_count": 1,
                    "correct_completion_total_rate": 1.0,
                },
            ],
        )

    def test_rejects_a_policy_that_does_not_cover_every_frozen_episode(self):
        episodes = {"e1": episode("e1", stratum="T1", acceptance_k=2)}
        with self.assertRaisesRegex(ValueError, "exactly the frozen episode set"):
            calculate_development_diagnostics({"LLM": []}, episodes)
