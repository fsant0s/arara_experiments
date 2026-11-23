import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metrics import (
    audit_episode_reachability,
    calculate_condition_metrics,
    calculate_reachability_metrics,
    calculate_paired_policy_metrics,
    calculate_run_metrics,
    validate_comparable_summaries,
)
from metrics.experiment_metrics import _cost_layers
from feature_space import FEATURE_DOMAINS
from completion import usage_snapshot


def event(event_id, event_type, request_id, user_step, data):
    return {
        "event_id": event_id,
        "type": event_type,
        "request_id": request_id,
        "user_step": user_step,
        "data": data,
    }


def full_features(value_index=0):
    return {
        feature: values[value_index]
        for feature, values in FEATURE_DOMAINS.items()
    }


def book(book_id, title, features, advisor_constraint_violations=None):
    return {
        "book_id": book_id,
        "title": title,
        "author": "Author",
        "features": features,
        "advisor_constraint_violations": advisor_constraint_violations or [],
    }


def exposure(exposure_id, book_id, request_id, active=True):
    return {
        "exposure_id": exposure_id,
        "book_id": book_id,
        "request_id": request_id,
        "recommender_id": "R1",
        "rank": 1,
        "active": active,
        "seen": False,
        "visible_features": {},
        "violated_constraints": [],
    }


def run(events, status="CHOSEN"):
    return {
        "terminal_status": status,
        "events": events,
        "usage": {
            "shared_preparation": {},
            "condition_execution": {
                "llm_call_count": 4,
                "llm_total_tokens": 240,
                "llm_duration_seconds": 1.25,
                "llm_cost_usd": 0.03,
                "cache_hit_count": 2,
                "cache_miss_count": 3,
            },
            "actually_paid": {"llm_cost_usd": 0.04},
        },
    }


class ExperimentMetricTests(unittest.TestCase):
    def test_choice_metrics_distinguish_multiple_selection_quality_and_forcing(self):
        latent = full_features(0)
        mismatches = full_features(1)
        current = run([
            event(1, "SESSION_STARTED", "Q01", 0, {
                "latent_preferences": latent,
            }),
            event(2, "RECOMMENDER_ROUND_INTEGRATED", "Q01", 0, {
                "books": [
                    {
                        **book("B01", "Match", latent),
                        "constraint_assessments": [{"outcome": "UNKNOWN"}],
                    },
                    book("B02", "Mismatch", mismatches),
                ],
                "exposures": [
                    exposure("E01", "B01", "Q01"),
                    exposure("E02", "B02", "Q01"),
                ],
            }),
            event(3, "CHOICE_ATTEMPTED", "Q01", 7, {
                "chosen_book_ids": ["B01", "B02"],
                "attempts": [
                    {
                        "book_id": "B01", "response": "YES",
                        "acceptance_k": 6,
                        "choice_evidence_status": "ROBUST",
                    },
                    {
                        "book_id": "B02", "response": "YES",
                        "acceptance_k": 6,
                        "choice_evidence_status": "FORCED_UNANSWERED",
                    },
                ],
            }),
            event(4, "SESSION_ENDED", "Q01", 7, {
                "status": "CHOSEN", "chosen_book_ids": ["B01", "B02"],
                "choice_terminal_reason": None,
            }),
        ])

        metrics = calculate_run_metrics(current)

        self.assertEqual(metrics["selected_book_count"], 2)
        self.assertEqual(metrics["selection_quality"], "MIXED")
        self.assertEqual(metrics["first_choice_attempt_step"], 7)
        self.assertEqual(metrics["first_selection_step"], 7)
        self.assertEqual(metrics["robust_accept_count"], 1)
        self.assertEqual(metrics["forced_accept_count"], 1)
        self.assertEqual(metrics["selected_book_canonical_min_utility"], 0.0)
        self.assertEqual(metrics["selected_book_canonical_mean_utility"], 0.5)
        self.assertEqual(metrics["selected_unknown_constraint_count"], 1)
        self.assertEqual(metrics["selected_books_with_unknown_constraints"], 1)

    def test_model1_primary_outcome_requires_correct_robust_completion(self):
        latent = full_features(0)
        mismatches = full_features(1)
        current = run([
            event(1, "SESSION_STARTED", "Q01", 0, {
                "latent_preferences": latent,
            }),
            event(2, "RECOMMENDER_ROUND_INTEGRATED", "Q01", 0, {
                "books": [
                    book("B01", "Match", latent),
                    book("B02", "Mismatch", mismatches),
                ],
                "exposures": [
                    exposure("E01", "B01", "Q01"),
                    exposure("E02", "B02", "Q01"),
                ],
            }),
            event(3, "CHOICE_ATTEMPTED", "Q01", 3, {
                "chosen_book_ids": ["B01", "B02"],
                "attempts": [
                    {
                        "book_id": "B01", "response": "YES",
                        "acceptance_k": 6, "choice_evidence_status": "ROBUST",
                    },
                    {
                        "book_id": "B02", "response": "YES",
                        "acceptance_k": 6,
                        "choice_evidence_status": "FORCED_UNANSWERED",
                    },
                ],
            }),
        ])

        outcomes = calculate_run_metrics(current)["model1_outcomes"]

        self.assertFalse(outcomes["correct_completion_robust_only"])
        self.assertFalse(outcomes["correct_completion_total"])
        self.assertEqual(outcomes["selection_quality"], "MIXED")
        self.assertEqual(outcomes["precision"], 0.5)
        self.assertEqual(outcomes["first_selection"]["book_id"], "B01")
        self.assertEqual(len(outcomes["subsequent_selections"]), 1)
        self.assertEqual(outcomes["forced_selection_count"], 1)
        self.assertEqual(outcomes["forced_incorrect_selection_count"], 1)
        self.assertEqual(outcomes["max_regret"], 1.0)

    def test_model1_no_choice_and_llm_poststratification_use_frozen_episodes(self):
        latent = full_features(0)

        def llm_run(episode_id, *, chosen, robust):
            attempts = []
            chosen_ids = []
            if chosen:
                chosen_ids = ["B01"]
                attempts = [{
                    "book_id": "B01", "response": "YES", "acceptance_k": 6,
                    "choice_evidence_status": "ROBUST" if robust else "FORCED_W0",
                }]
            value = run([
                event(1, "SESSION_STARTED", "Q01", 0, {
                    "latent_preferences": latent,
                }),
                event(2, "RECOMMENDER_ROUND_INTEGRATED", "Q01", 0, {
                    "books": [book("B01", "Match", latent)],
                    "exposures": [exposure("E01", "B01", "Q01")],
                }),
                event(3, "CHOICE_ATTEMPTED", "Q01", 2, {
                    "chosen_book_ids": chosen_ids, "attempts": attempts,
                }),
            ], status="CHOSEN" if chosen else "ABANDONED")
            value["condition"] = "LLM_ADVISOR_POLICY"
            value["episode_id"] = episode_id
            return value

        runs = [
            llm_run("e1", chosen=True, robust=True),
            llm_run("e2", chosen=False, robust=False),
            llm_run("e3", chosen=True, robust=True),
        ]
        episodes = {
            "e1": {"user": {"attention_stratum": "T1", "choice_acceptance_k": 6}},
            "e2": {"user": {"attention_stratum": "T2", "choice_acceptance_k": 6}},
            "e3": {"user": {"attention_stratum": "T3", "choice_acceptance_k": 6}},
        }

        metrics = calculate_condition_metrics(runs, episodes)

        self.assertEqual(metrics["model1_outcomes"]["primary_outcome"], "CORRECT_COMPLETION_ROBUST_ONLY")
        self.assertEqual(
            metrics["model1_outcomes"]["no_choice_classification_counts"],
            {"NO_CHOICE_MISSED_OPPORTUNITY": 1},
        )
        self.assertTrue(metrics["poststratified_model1"]["applicable"])
        self.assertAlmostEqual(
            metrics["poststratified_model1"]["correct_completion_robust_only_poststratified"],
            0.649,
        )

    def test_cost_layers_separate_guide_specialist_and_preserve_unreported_cost(self):
        task = lambda total, reported: {
            "calls": 1,
            "errors": 0,
            "reported_cost_calls": reported,
            "input_cost_usd": total / 2 if total is not None else 0.0,
            "output_cost_usd": total / 2 if total is not None else 0.0,
            "cache_read_cost_usd": 0.0,
            "cache_write_cost_usd": 0.0,
            "total_cost_usd": total or 0.0,
        }
        layers = _cost_layers(
            {},
            {
                "selector": task(0.01, 1),
                "guide_specialist": task(0.02, 1),
                "book_profile": task(0.03, 1),
            },
            {}, {},
        )["modeled"]
        self.assertEqual(
            layers["selector"]["planner"]["total_cost_usd"],
            0.01,
        )
        self.assertEqual(
            layers["selector"]["guide_specialist"]["total_cost_usd"],
            0.02,
        )
        self.assertEqual(layers["selector"]["total"]["total_cost_usd"], 0.03)
        self.assertEqual(
            layers["environment_execution"]["total_cost_usd"],
            0.03,
        )
        unknown = _cost_layers(
            {}, {"selector": task(None, 0)}, {}, {},
        )["modeled"]
        self.assertIsNone(
            unknown["selector"]["planner"]["total_cost_usd"]
        )
        self.assertIsNone(unknown["execution_total"]["total_cost_usd"])

    def test_cost_report_rebuilds_raw_events_and_reconciles_totals(self):
        preparation = usage_snapshot([{
            "actor": "ADVISOR",
            "task": "book_profile",
            "model": "advisor-model",
            "status": "OK",
            "source": "RECORD",
            "duration_seconds": 0.1,
            "input_tokens": 10,
            "output_tokens": 2,
            "total_tokens": 12,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "input_cost_usd": 0.01,
            "output_cost_usd": 0.02,
            "total_cost_usd": 0.03,
            "cost_usd": 0.03,
        }], [])
        execution = usage_snapshot([{
            "actor": "ADVISOR",
            "task": "selector",
            "model": "advisor-model",
            "status": "OK",
            "source": "RECORD",
            "duration_seconds": 0.1,
            "input_tokens": 20,
            "output_tokens": 4,
            "total_tokens": 24,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "input_cost_usd": 0.04,
            "output_cost_usd": 0.05,
            "total_cost_usd": 0.09,
            "cost_usd": 0.09,
        }], [])
        execution["llm_by_task"] = {"0.09": {"cost_usd": 0.09}}
        current = run([
            event(1, "ADVISOR_ACTION_SELECTED", "Q01", 1, {
                "action": "STAY_SILENT",
                "selection_origin": "LLM_STAY_SILENT",
                "selector_validation_attempts": [{
                    "validation_status": "VALID",
                    "usage": {
                        "input_cost_usd": 0.04,
                        "output_cost_usd": 0.05,
                        "total_cost_usd": 0.09,
                    },
                }],
                "selector_decision_usage": {
                    "call_count": 1,
                    "input_cost_usd": 0.04,
                    "output_cost_usd": 0.05,
                    "total_cost_usd": 0.09,
                },
            }),
            event(2, "CHOICE_ATTEMPTED", "Q01", 1, {
                "chosen_book_ids": ["B01"],
                "attempts": [{"book_id": "B01", "response": "YES"}],
            }),
        ])
        current["usage"] = {
            "shared_preparation": preparation,
            "condition_execution": execution,
            "actually_paid": execution,
        }

        metrics = calculate_condition_metrics([current])
        self.assertEqual(set(metrics["llm_by_task"]), {"selector"})
        self.assertEqual(set(metrics["llm_by_actor"]), {"ADVISOR"})
        self.assertEqual(metrics["cost"]["modeled"]["preparation"]["total_cost_usd"], 0.03)
        self.assertEqual(metrics["cost"]["modeled"]["execution"]["total_cost_usd"], 0.09)
        self.assertEqual(metrics["cost"]["modeled"]["experiment"]["total_cost_usd"], 0.12)
        self.assertEqual(metrics["cost"]["paid"]["experiment"]["total_cost_usd"], 0.12)
        self.assertEqual(
            metrics["cost"]["by_terminal_status"]["CHOSEN"]
            ["modeled_policy_cost"]["total_cost_usd"],
            0.09,
        )
        self.assertEqual(metrics["cost"]["chosen_book_count"], 1)
        self.assertEqual(metrics["cost"]["modeled_policy_cost_per_chosen_book"], 0.09)
        self.assertEqual(
            metrics["selector_cost_by_attempt_stage"]["INITIAL_SELECTION"]
            ["total_cost_usd"],
            0.09,
        )
        self.assertEqual(
            metrics["selector_cost_by_applied_action"]["STAY_SILENT"]
            ["total_cost_usd"],
            0.09,
        )
        self.assertEqual(
            metrics["selector_cost_by_selection_origin"]["LLM_STAY_SILENT"]
            ["total_cost_usd"],
            0.09,
        )
        self.assertEqual(
            metrics["advisor_trigger_counts"]["UNKNOWN/NONE"],
            1,
        )
        layers = metrics["cost"]["layers"]["modeled"]
        self.assertEqual(
            layers["shared_preparation"]["total_cost_usd"],
            0.03,
        )
        self.assertEqual(
            layers["selector"]["planner"]["total_cost_usd"],
            0.09,
        )
        self.assertEqual(layers["selector"]["item_detail"]["calls"], 0)
        self.assertEqual(
            layers["environment_execution"]["total_cost_usd"],
            0.0,
        )
        self.assertEqual(
            layers["execution_total"]["total_cost_usd"],
            0.09,
        )
        self.assertEqual(
            layers["experiment_total"]["total_cost_usd"],
            0.12,
        )
        self.assertEqual(
            layers["selector"]["total"]["total_cost_usd"]
            + layers["environment_execution"]["total_cost_usd"],
            layers["execution_total"]["total_cost_usd"],
        )
        self.assertEqual(
            layers["shared_preparation"]["total_cost_usd"]
            + layers["execution_total"]["total_cost_usd"],
            layers["experiment_total"]["total_cost_usd"],
        )


    def test_selector_attempt_costs_are_separated_by_stage_and_validity(self):
        metrics = calculate_run_metrics(run([
            event(1, "ADVISOR_ACTION_SELECTED", "Q01", 1, {
                "action": "GUIDED_REVIEW",
                "selector_validation_attempts": [
                    {
                        "stage": "INITIAL_SELECTION",
                        "validation_status": "INVALID",
                        "validation_violations": ["MISSING_GUIDE_BOOK"],
                        "usage": {
                            "input_cost_usd": 0.02,
                            "output_cost_usd": 0.01,
                            "total_cost_usd": 0.03,
                        },
                    },
                ],
            }),
        ]))
        self.assertEqual(
            metrics["selector_cost_by_attempt_stage"]["INITIAL_SELECTION"]
            ["total_cost_usd"],
            0.03,
        )
        self.assertEqual(
            metrics["selector_cost_by_outcome"]["INVALID_ATTEMPT"]
            ["total_cost_usd"],
            0.03,
        )

    def test_metrics_report_created_and_applied_guided_review_orders(self):
        guided_run = run([
            event(1, "GUIDED_REVIEW_ORDER_CREATED", "Q01", 1, {
                "ordered_book_ids": ["B02", "B01"],
            }),
            event(2, "GUIDED_REVIEW_ORDER_APPLIED", "Q01", 1, {
                "ordered_book_ids": ["B02", "B01"],
                "first_processed_book_id": "B02",
                "processed_exposure_ids": ["E02"],
                "new_evidence": {"E02": {"pace": "fast"}},
                "newly_revealed_preferences": {"pace": "fast"},
            }),
        ])
        metrics = calculate_run_metrics(guided_run)

        self.assertEqual(metrics["guided_review_order_creation_count"], 1)
        self.assertEqual(metrics["guided_review_order_application_count"], 1)
        self.assertEqual(metrics["guided_review_applied_evidence_count"], 1)
        condition = calculate_condition_metrics([guided_run])
        self.assertEqual(condition["guided_review_order_creation_count"], 1)
        self.assertEqual(condition["guided_review_order_application_count"], 1)
        self.assertEqual(condition["guided_review_applied_evidence_count"], 1)
        self.assertEqual(metrics["empty_guided_review_count"], 0)

    def test_empty_guide_is_counted_apart_from_created_orders(self):
        guided_run = run([
            event(1, "GUIDED_REVIEW_EMPTY", "Q01", 1, {
                "order_created": False,
                "previous_ordered_book_ids": [],
            }),
            event(2, "GUIDED_REVIEW_ORDER_CREATED", "Q01", 2, {
                "ordered_book_ids": ["B01"],
            }),
        ])

        metrics = calculate_run_metrics(guided_run)
        condition = calculate_condition_metrics([guided_run])
        self.assertEqual(metrics["guided_review_order_creation_count"], 1)
        self.assertEqual(metrics["empty_guided_review_count"], 1)
        self.assertEqual(condition["guided_review_order_creation_count"], 1)
        self.assertEqual(condition["empty_guided_review_count"], 1)

    def test_metrics_count_explicitly_recorded_selector_truncation(self):
        observed = run([
            event(1, "ADVISOR_ACTION_SELECTED", "Q01", 1, {
                "selector_truncated_attempt_count": 1,
            }),
        ])
        self.assertEqual(
            calculate_run_metrics(observed)["selector_truncated_attempt_count"],
            1,
        )

    def test_metrics_separate_cognitive_units_from_utility(self):
        observed = run([
            event(1, "EXPOSURE_PROCESSED", "Q01", 1, {
                "book_id": "B01",
                "first_book_evaluation": True,
                "cognitive_processing": True,
                "cognitive_units": 1,
                "perceived_utility": 0.75,
            }),
            event(2, "EXPOSURE_PROCESSED", "Q01", 2, {
                "book_id": "B02",
                "first_book_evaluation": True,
                "cognitive_processing": True,
                "cognitive_units": 1,
                "perceived_utility": 0.25,
            }),
        ])

        metrics = calculate_run_metrics(observed)
        condition = calculate_condition_metrics([observed])
        self.assertEqual(metrics["cognitive_processing_count"], 2)
        self.assertEqual(metrics["cumulative_cognitive_units"], 2)
        self.assertEqual(condition["cumulative_cognitive_units"], 2)

    def test_metrics_reconstruct_item_detail_outcome_without_private_utility(self):
        observed = run([
            event(1, "USER_ACTION_COMPLETED", "Q01", 1, {
                "action": "ITEM_DETAIL_REQUEST",
            }),
            event(2, "ITEM_DETAIL_RESPONSE_INTEGRATED", "Q01", 1, {
                "book_id": "B01",
                "phase": "PROCESS",
                "outcome": "MATCH",
                "previous_perceived_utility": 0.4,
                "perceived_utility": 0.6,
                "previous_status": "SET_ASIDE",
                "status": "SHORTLISTED",
            }),
            event(3, "CHOICE_ATTEMPTED", "Q01", 2, {
                "attempts": [{"book_id": "B01", "response": "YES"}],
            }),
        ])

        observation = calculate_run_metrics(observed)[
            "item_detail_observations"
        ][0]
        self.assertEqual(observation["phase"], "PROCESS")
        self.assertEqual(observation["status_before"], "SET_ASIDE")
        self.assertEqual(observation["status_after"], "SHORTLISTED")
        self.assertEqual(observation["choice_attempts_after"][0]["response"], "YES")
        self.assertNotIn("perceived_utility", observation)
        self.assertFalse(observation["causal_claim"])

    def test_decision_observability_metrics_match_serialized_events(self):
        observed = run([
            event(1, "ADVISOR_ACTION_COMPLETED", "Q01", 1, {
                "action": "GUIDED_REVIEW",
                "selection_origin": "LLM",
                "redundant": False,
                "productive": True,
                "guide_productivity": {
                    "evidence_progress": True,
                    "queue_progress": True,
                    "next_book_progress": True,
                    "status_progress": True,
                    "first_orientation": True,
                    "cosmetic": False,
                    "evidence_redundant": False,
                    "queue_redundant": False,
                },
                "guide_first_book_diagnostic": {
                    "before": {
                        "book_id": "B01",
                        "diagnostic_match_count": 0,
                    },
                    "after": {
                        "book_id": "B02",
                        "diagnostic_match_count": 1,
                    },
                    "next_book_changed": True,
                    "next_book_processed_after_guide": True,
                    "diagnostic_only": True,
                },
                "interaction_effort_units": 1,
                "revealed_book_facts": [{
                    "book_id": "B01",
                    "new_visible_evidence": {"pace": "fast", "mood": "dark"},
                }, {
                    "book_id": "B02",
                    "new_visible_evidence": {"pace": "slow"},
                }],
                "book_status_changes": [{
                    "book_id": "B01",
                    "before": "SET_ASIDE",
                    "after": "SHORTLISTED",
                }],
                "query_outcome": None,
                "decision_usage": {
                    "call_count": 1,
                    "input_cost_usd": 0.02,
                    "output_cost_usd": 0.01,
                    "total_cost_usd": 0.03,
                },
                "result": {},
            }),
            event(2, "ADVISOR_ACTION_COMPLETED", "Q01", 1, {
                "action": "QUERY_REFORMULATION",
                "selection_origin": "FIXED",
                "redundant": True,
                "productive": False,
                "interaction_effort_units": 1,
                "revealed_book_facts": [],
                "book_status_changes": [],
                "query_outcome": "REDUNDANT",
                "result": {},
            }),
            event(3, "ADVISOR_ACTION_COMPLETED", "Q02", 2, {
                "action": "QUERY_REFORMULATION",
                "selection_origin": "UNIFORM",
                "redundant": False,
                "productive": True,
                "interaction_effort_units": 1,
                "revealed_book_facts": [],
                "book_status_changes": [],
                "query_outcome": "NEW",
                "result": {},
            }),
        ])

        metrics = calculate_run_metrics(observed)

        self.assertEqual(metrics["advisor_productive_action_count"], 2)
        self.assertEqual(metrics["advisor_redundant_action_count"], 1)
        self.assertEqual(metrics["advisor_interaction_effort_units"], 3)
        self.assertEqual(metrics["advisor_selection_origin_counts"], {
            "FIXED": 1, "LLM": 1, "UNIFORM": 1,
        })
        self.assertEqual(
            metrics["decision_cost_by_applied_action"]["GUIDED_REVIEW"]
            ["total_cost_usd"],
            0.03,
        )
        self.assertEqual(
            metrics["decision_cost_by_selection_origin"]["LLM"]
            ["total_cost_usd"],
            0.03,
        )
        self.assertEqual(metrics["guided_review_disclosed_feature_count"], 3)
        self.assertEqual(metrics["guided_review_evidence_progress_count"], 1)
        self.assertEqual(metrics["guided_review_queue_progress_count"], 1)
        self.assertEqual(metrics["guided_review_next_book_progress_count"], 1)
        self.assertEqual(metrics["guided_review_next_book_change_rate"], 1.0)
        self.assertEqual(metrics["guided_review_disclosure_only_count"], 0)
        self.assertEqual(metrics["guided_review_disclosure_only_rate"], 0.0)
        self.assertEqual(metrics["guided_review_status_progress_count"], 1)
        self.assertEqual(metrics["guided_review_first_orientation_count"], 1)
        self.assertEqual(metrics["guided_review_cosmetic_count"], 0)
        self.assertEqual(metrics["guided_review_evidence_redundant_count"], 0)
        self.assertEqual(metrics["guided_review_queue_redundant_count"], 0)
        self.assertEqual(
            metrics["guided_review_first_book_diagnostics"][0]["after"][
                "book_id"
            ],
            "B02",
        )
        self.assertEqual(metrics["book_status_transition_counts"], {
            "SET_ASIDE->SHORTLISTED": 1,
        })
        self.assertEqual(metrics["query_new_count"], 1)
        self.assertEqual(metrics["query_redundant_count"], 1)
        self.assertEqual(
            metrics["advisor_action_observations"][0]["action"],
            "GUIDED_REVIEW",
        )
        self.assertFalse(
            metrics["advisor_action_observations"][0]["causal_claim"]
        )

    def test_reachability_respects_shortlist_and_choice_thresholds(self):
        latent = full_features()
        episode = {
            "episode_id": "episode-1",
            "user": {
                "choice_acceptance_k": 6,
                "latent_preferences": latent,
            },
        }
        integrated = event(1, "RECOMMENDER_ROUND_INTEGRATED", "Q01", 0, {
            "books": [book("B01", "A", latent)],
        })
        insufficient_evidence = run([
            integrated,
            event(2, "EXPOSURE_PROCESSED", "Q01", 1, {
                "book_state": {"perceived_utility": 0.4},
            }),
        ], status="ABANDONED")
        no_attempt = run([
            integrated,
            event(2, "EXPOSURE_PROCESSED", "Q01", 1, {
                "book_state": {"perceived_utility": 0.75},
            }),
        ], status="ABANDONED")
        for current in (insufficient_evidence, no_attempt):
            current["episode_id"] = "episode-1"

        evidence_audit = audit_episode_reachability(episode, insufficient_evidence)
        attempt_audit = audit_episode_reachability(episode, no_attempt)
        aggregate = calculate_reachability_metrics(
            [insufficient_evidence, no_attempt],
            {"episode-1": episode},
        )

        self.assertTrue(evidence_audit["full_evidence_actionable"])
        self.assertFalse(evidence_audit["observed_actionable"])
        self.assertTrue(
            evidence_audit["reachability_questions"][
                "A_canonical_full_utility_above_threshold"
            ]
        )
        self.assertEqual(
            evidence_audit["reachability_questions"][
                "C_disclosure_sequence_can_cross_threshold"
            ],
            "NOT_EVALUATED",
        )
        self.assertFalse(evidence_audit["impossibility_proven"])
        self.assertEqual(
            evidence_audit["classification"],
            "INSUFFICIENT_VISIBLE_EVIDENCE",
        )
        self.assertEqual(
            attempt_audit["classification"],
            "NO_CHOICE_ATTEMPT_DESPITE_ACTIONABLE_EVIDENCE",
        )
        self.assertNotIn("reserve_bands", aggregate)
        self.assertEqual(
            aggregate["full_evidence_actionable_noncompletion_count"],
            2,
        )
        self.assertEqual(
            aggregate["disclosure_sequence_evaluation_count"],
            0,
        )
        self.assertFalse(aggregate["impossibility_proven"])

    def test_selection_quality_is_offline_and_records_evidence_coverage(self):
        latent = full_features()
        episode = {
            "episode_id": "episode-1",
            "user": {
                "choice_acceptance_k": 6,
                "latent_preferences": latent,
            },
        }
        current = run([
            event(1, "RECOMMENDER_ROUND_INTEGRATED", "Q01", 0, {
                "books": [book("B01", "A", latent)],
            }),
            event(2, "EXPOSURE_PROCESSED", "Q01", 1, {
                "book_id": "B01",
                "book_state": {
                    "visible_features": {
                        "pace": latent["pace"],
                        "mood": latent["mood"],
                    },
                },
            }),
            event(3, "CHOICE_ATTEMPTED", "Q01", 1, {
                "forced_by_attention_exhaustion": False,
                "chosen_book_ids": ["B01"],
                "attempts": [{
                    "book_id": "B01",
                    "perceived_utility": 0.75,
                    "response": "YES",
                }],
            }),
        ])
        current["episode_id"] = "episode-1"

        audit = audit_episode_reachability(episode, current)
        aggregate = calculate_reachability_metrics(
            [current], {"episode-1": episode},
        )

        assessment = audit["selected_book_assessments"][0]
        self.assertEqual(
            assessment["canonical_status"], "CANONICALLY_ACCEPTABLE",
        )
        self.assertEqual(assessment["visible_feature_count_at_choice"], 2)
        self.assertAlmostEqual(
            assessment["visible_feature_coverage_at_choice"],
            2 / len(FEATURE_DOMAINS),
        )
        self.assertFalse(assessment["forced_by_attention_exhaustion"])
        self.assertEqual(
            aggregate["selected_book_quality"]["canonically_acceptable_count"],
            1,
        )
        self.assertEqual(
            aggregate[
                "chosen_run_with_canonically_acceptable_book_count"
            ],
            1,
        )

    def test_selection_quality_distinguishes_below_threshold_and_forced_choice(self):
        latent = full_features()
        episode = {
            "episode_id": "episode-1",
            "user": {
                "choice_acceptance_k": 2,
                "latent_preferences": latent,
            },
        }
        current = run([
            event(1, "RECOMMENDER_ROUND_INTEGRATED", "Q01", 0, {
                "books": [book("B01", "A", full_features(1))],
            }),
            event(2, "CHOICE_ATTEMPTED", "Q01", 1, {
                "forced_by_attention_exhaustion": True,
                "chosen_book_ids": ["B01"],
                "attempts": [{
                    "book_id": "B01",
                    "perceived_utility": 0.6,
                    "response": "YES",
                }],
            }),
        ])
        current["episode_id"] = "episode-1"

        aggregate = calculate_reachability_metrics(
            [current], {"episode-1": episode},
        )

        quality = aggregate["selected_book_quality"]
        self.assertEqual(quality["canonically_below_threshold_count"], 1)
        self.assertEqual(
            quality["forced_by_attention_exhaustion_count"], 1,
        )
        self.assertEqual(
            quality["forced_by_attention_exhaustion_observed_count"], 1,
        )

    def test_selection_quality_does_not_attribute_a_conflicting_book_profile(self):
        latent = full_features()
        episode = {
            "episode_id": "episode-1",
            "user": {
                "choice_acceptance_k": 2,
                "latent_preferences": latent,
            },
        }
        current = run([
            event(1, "RECOMMENDER_ROUND_INTEGRATED", "Q01", 0, {
                "books": [book("B01", "A", latent)],
            }),
            event(2, "RECOMMENDER_ROUND_INTEGRATED", "Q02", 1, {
                "books": [book("B01", "A revised", full_features(1))],
            }),
            event(3, "CHOICE_ATTEMPTED", "Q02", 1, {
                "chosen_book_ids": ["B01"],
                "attempts": [{"book_id": "B01", "response": "YES"}],
            }),
        ])

        audit = audit_episode_reachability(episode, current)

        self.assertEqual(
            audit["selected_book_assessments"][0]["canonical_status"],
            "CANONICAL_PROFILE_UNAVAILABLE",
        )

    def test_reachability_does_not_call_below_shortlist_utility_actionable(self):
        latent = full_features()
        episode = {
            "episode_id": "episode-1",
            "user": {
                "choice_acceptance_k": 2,
                "latent_preferences": latent,
            },
        }
        abandoned = run([
            event(1, "RECOMMENDER_ROUND_INTEGRATED", "Q01", 0, {
                "books": [book("B01", "A", full_features(1))],
            }),
            event(2, "EXPOSURE_PROCESSED", "Q01", 1, {
                "book_state": {"perceived_utility": 0.3},
            }),
        ], status="ABANDONED")

        audit = audit_episode_reachability(episode, abandoned)

        self.assertNotIn("choice_threshold", audit)
        self.assertFalse(audit["observed_actionable"])
        self.assertEqual(
            audit["classification"],
            "NO_OBSERVED_ACTIONABLE_CANDIDATE",
        )

    def test_full_evidence_is_diagnostic_not_an_impossibility_claim(self):
        latent = full_features()
        episode = {
            "episode_id": "episode-1",
            "user": {
                "choice_acceptance_k": 7,
                "latent_preferences": latent,
            },
        }
        abandoned = run([
            event(1, "RECOMMENDER_ROUND_INTEGRATED", "Q01", 0, {
                "books": [book("B01", "A", full_features(1))],
            }),
            event(2, "EXPOSURE_PROCESSED", "Q01", 1, {
                "book_state": {"perceived_utility": 0.7},
            }),
        ], status="ABANDONED")

        audit = audit_episode_reachability(episode, abandoned)

        self.assertFalse(audit["full_evidence_actionable"])
        self.assertTrue(audit["observed_actionable"])
        self.assertEqual(
            audit["classification"],
            "NO_CHOICE_ATTEMPT_DESPITE_ACTIONABLE_EVIDENCE",
        )

    def test_comparisons_reject_different_frozen_experiment_families(self):
        validate_comparable_summaries(
            {"comparison_fingerprint": "same"},
            {"comparison_fingerprint": "same"},
        )
        with self.assertRaisesRegex(ValueError, "identical"):
            validate_comparable_summaries(
                {"comparison_fingerprint": "left"},
                {"comparison_fingerprint": "right"},
            )

    def test_paired_policy_metrics_average_seeds_within_each_request(self):
        baseline_runs = [
            run([], status="CHOSEN"),
            run([], status="ABANDONED"),
        ]
        policy_runs = [
            run([], status="ABANDONED"),
            run([], status="CHOSEN"),
        ]
        comparisons = calculate_paired_policy_metrics(
            {"NO_ADVISOR": baseline_runs, "POLICY": policy_runs},
            [
                {"record_id": "R1", "seed": 1, "policy": "NO_ADVISOR"},
                {"record_id": "R1", "seed": 2, "policy": "NO_ADVISOR"},
                {"record_id": "R1", "seed": 1, "policy": "POLICY"},
                {"record_id": "R1", "seed": 2, "policy": "POLICY"},
            ],
            baseline_policy="NO_ADVISOR",
        )

        comparison = comparisons["POLICY"]
        self.assertEqual(comparison["unit_of_analysis"], "REQUEST")
        self.assertEqual(comparison["requests"][0]["seed_count"], 2)
        self.assertEqual(
            comparison["aggregate"]["choice_completed"]["request_count"],
            1,
        )
        self.assertEqual(
            comparison["aggregate"]["choice_completed"]["mean_paired_difference"],
            0.0,
        )

    def test_principal_comparison_uses_always_silent_and_never_no_advisor(self):
        runs_by_policy = {
            "ALWAYS_SILENT": [run([], status="ABANDONED")],
            "NO_ADVISOR": [run([], status="CHOSEN")],
            "LLM_ADVISOR_POLICY": [run([], status="CHOSEN")],
        }
        records = [
            {"record_id": "R1", "seed": 1, "policy": policy}
            for policy in runs_by_policy
        ]

        comparisons = calculate_paired_policy_metrics(runs_by_policy, records)

        self.assertEqual(set(comparisons), {"NO_ADVISOR", "LLM_ADVISOR_POLICY"})
        self.assertEqual(
            {comparison["baseline_policy"] for comparison in comparisons.values()},
            {"ALWAYS_SILENT"},
        )
        without_control = {
            policy: runs for policy, runs in runs_by_policy.items()
            if policy != "ALWAYS_SILENT"
        }
        self.assertEqual(
            calculate_paired_policy_metrics(
                without_control,
                [record for record in records if record["policy"] in without_control],
            ),
            {},
        )

    def test_choice_completion_rate_aggregates_session_indicators(self):
        empty_events = [
            event(1, "SESSION_STARTED", "Q01", 0, {
                "latent_preferences": full_features(),
            }),
        ]

        metrics = calculate_condition_metrics([
            run(empty_events, status="CHOSEN"),
            run(empty_events, status="ABANDONED"),
            run(empty_events, status="ERROR"),
        ])

        self.assertEqual(metrics["session_count"], 3)
        self.assertEqual(metrics["technical_error_count"], 1)
        self.assertEqual(metrics["choice_completion_rate"], 0.5)

    def test_empty_condition_metrics_are_reported_as_incomplete(self):
        metrics = calculate_condition_metrics([])

        self.assertEqual(metrics["session_count"], 0)
        self.assertEqual(metrics["choice_completion_rate"], None)
        self.assertEqual(metrics["run_metrics"], [])

    def test_metrics_cover_reformulation_and_semantic_book_repetition(self):
        latent = full_features()
        events = [
            event(1, "SESSION_STARTED", "Q01", 0, {
                "latent_preferences": latent,
            }),
            event(2, "RECOMMENDER_ROUND_INTEGRATED", "Q01", 0, {
                "books": [
                    book("B01", "A", full_features()),
                    book("B02", "B", full_features()),
                    book("B03", "C", full_features()),
                ],
                "exposures": [
                    exposure("E01", "B01", "Q01"),
                    exposure("E02", "B02", "Q01"),
                    exposure("E03", "B03", "Q01"),
                ],
            }),
            event(3, "PROCESS_DECIDED", "Q01", 1, {}),
            event(4, "EXPOSURE_PROCESSED", "Q01", 1, {
                "book_id": "B02",
                "title": "B",
                "author": "Author",
                "first_book_evaluation": True,
                "hard_constraint_violated": False,
            }),
            event(5, "EXPOSURE_PROCESSED", "Q01", 1, {
                "book_id": "B03",
                "title": "C",
                "author": "Author",
                "first_book_evaluation": True,
                "hard_constraint_violated": False,
            }),
            event(6, "QUERY_REFORMULATED", "Q01", 1, {}),
            event(6, "REFORMULATION_CONTINUITY", "Q02", 1, {
                "shortlisted_book_ids_before": ["B01", "B02"],
                "shortlisted_book_ids_after": ["B01", "B02", "B03"],
                "retained_shortlist_ids": ["B01", "B02"],
                "lost_shortlist_ids": [],
                "lost_shortlist_reasons": {},
                "repeated_book_ids_without_effective_evidence": ["B01"],
                "set_aside_reopened_book_ids": ["B03"],
            }),
            event(7, "RECOMMENDER_ROUND_INTEGRATED", "Q02", 1, {
                "books": [
                    book("B01", "B", full_features()),
                    book("B02", "D", full_features()),
                    book("B03", "E", full_features(1)),
                ],
                "exposures": [
                    exposure("E04", "B01", "Q02"),
                    exposure("E05", "B02", "Q02"),
                    exposure("E06", "B03", "Q02"),
                ],
            }),
            event(8, "PROCESS_DECIDED", "Q02", 2, {}),
            event(9, "EXPOSURE_PROCESSED", "Q02", 2, {
                "book_id": "B02",
                "title": "D",
                "author": "Author",
                "first_book_evaluation": True,
                "hard_constraint_violated": False,
            }),
            event(10, "ADVISOR_ACTION_COMPLETED", "Q02", 3, {
                "action": "PREFERENCE_ELICITATION",
                "result": {"steps": [{}, {}]},
            }),
            event(10, "ADVISOR_ACTION_SELECTED", "Q02", 3, {
                "action": "PREFERENCE_ELICITATION",
                "selection_mode": "DISCRETIONARY",
                "selection_origin": "LLM",
                "selector_validation_attempts": [{
                    "validation_status": "INVALID",
                    "validation_violations": ["INVALID_FEATURE"],
                }],
            }),
            event(11, "ADVISOR_ACTION_COMPLETED", "Q02", 3, {
                "action": "PREFERENCE_ELICITATION",
                "result": {"steps": [{}]},
            }),
            event(11, "ADVISOR_ACTION_SELECTED", "Q02", 3, {
                "action": "STAY_SILENT",
                "selection_mode": "FORCED",
                "selection_origin": "INVALID_SELECTION_FALLBACK",
                "invalid_selection_fallback": True,
                "failure_origin": "PLANNER",
                "silence_kind": "INVALID_PLANNER_FALLBACK",
                "planner": {"validation_status": "INVALID"},
                "selector_validation_attempts": [{
                    "validation_status": "INVALID",
                    "validation_violations": ["INVALID_JSON"],
                }],
            }),
            event(12, "USER_ACTION_COMPLETED", "Q02", 3, {
                "action": "ITEM_DETAIL_REQUEST",
            }),
            event(13, "CHOICE_ATTEMPTED", "Q02", 3, {
                "chosen_book_ids": ["B02"],
                "attempts": [
                    {"book_id": "B01", "response": "NO"},
                    {"book_id": "B02", "response": "YES"},
                ],
            }),
            event(14, "SESSION_ENDED", "Q02", 3, {"status": "CHOSEN"}),
        ]

        metrics = calculate_run_metrics(run(events))

        self.assertTrue(metrics["choice_completed"])
        self.assertEqual(metrics["selected_book_count"], 1)
        self.assertEqual(metrics["selected_book_utility"], 1.0)
        self.assertEqual(metrics["user_decision_steps"], 3)
        self.assertEqual(metrics["semantic_books_processed"], 3)
        self.assertEqual(metrics["exposures_processed"], 3)
        self.assertEqual(metrics["reformulation_count"], 1)
        self.assertEqual(metrics["shortlisted_before_reformulation_count"], 2)
        self.assertEqual(
            metrics["shortlist_retained_after_reformulation_count"], 2
        )
        self.assertEqual(
            metrics["shortlist_retention_rate_after_reformulation"], 1.0
        )
        self.assertEqual(
            metrics["repeated_book_without_effective_evidence_count"], 1
        )
        self.assertEqual(metrics["set_aside_reopened_by_new_evidence_count"], 1)
        self.assertEqual(metrics["advisor_selection_count"], 2)
        self.assertEqual(metrics["forced_advisor_selection_count"], 1)
        self.assertEqual(metrics["discretionary_advisor_selection_count"], 1)
        self.assertEqual(metrics["invalid_planner_fallback_count"], 1)
        self.assertEqual(metrics["invalid_guide_specialist_fallback_count"], 0)
        self.assertEqual(metrics["deliberate_stay_silent_count"], 0)
        self.assertEqual(metrics["selector_validation_attempt_count"], 2)
        self.assertEqual(metrics["selector_invalid_attempt_count"], 2)
        self.assertEqual(metrics["selector_validation_reason_counts"], {
            "INVALID_FEATURE": 1,
            "INVALID_JSON": 1,
        })
        condition = calculate_condition_metrics([run(events)])
        self.assertEqual(condition["selector_invalid_attempt_count"], 2)
        self.assertEqual(condition["selector_validation_reason_counts"], {
            "INVALID_FEATURE": 1,
            "INVALID_JSON": 1,
        })
        self.assertEqual(condition["invalid_planner_fallback_count"], 1)
        self.assertEqual(
            metrics["advisor_selection_counts"],
            {"PREFERENCE_ELICITATION": 1, "STAY_SILENT": 1},
        )
        self.assertEqual(metrics["preference_question_count"], 2)
        self.assertEqual(metrics["item_detail_request_count"], 1)
        self.assertEqual(metrics["opg"], 3 / 5)
        self.assertEqual(metrics["opg_final"], 2 / 3)
        self.assertEqual(metrics["llm_duration_seconds"], 1.25)
        self.assertEqual(metrics["modeled_policy_cost_usd"], 0.03)
        self.assertEqual(metrics["actually_paid_cost_usd"], 0.04)

    def test_noncompletion_and_empty_eligibility_remain_undefined(self):
        events = [
            event(1, "SESSION_STARTED", "Q01", 0, {
                "latent_preferences": full_features(),
            }),
            event(2, "RECOMMENDER_ROUND_INTEGRATED", "Q01", 0, {
                "books": [book("B01", "Inactive", full_features())],
                "exposures": [exposure("E01", "B01", "Q01", active=False)],
            }),
            event(3, "SESSION_ENDED", "Q01", 1, {"status": "ABANDONED"}),
        ]

        metrics = calculate_run_metrics(run(events, status="ABANDONED"))

        self.assertFalse(metrics["choice_completed"])
        self.assertIsNone(metrics["selected_book_utility"])
        self.assertIsNone(metrics["constraint_violation_rate"])
        self.assertIsNone(metrics["opg"])
        self.assertIsNone(metrics["opg_final"])

    def test_empty_final_request_does_not_reuse_the_previous_request(self):
        events = [
            event(1, "SESSION_STARTED", "Q01", 0, {
                "latent_preferences": full_features(),
            }),
            event(2, "RECOMMENDER_ROUND_INTEGRATED", "Q01", 0, {
                "books": [book("B01", "Initial", full_features())],
                "exposures": [exposure("E01", "B01", "Q01")],
            }),
            event(3, "EXPOSURE_PROCESSED", "Q01", 1, {
                "book_id": "B01",
                "title": "Initial",
                "author": "Author",
                "first_book_evaluation": True,
                "hard_constraint_violated": False,
            }),
            event(4, "RECOMMENDER_ROUND_INTEGRATED", "Q02", 2, {
                "books": [],
                "exposures": [],
            }),
        ]

        metrics = calculate_run_metrics(run(events, status="HORIZON_END"))

        self.assertEqual(metrics["opg"], 1.0)
        self.assertIsNone(metrics["opg_final"])

    def test_constraint_violations_use_canonical_book_assessment(self):
        events = [
            event(1, "SESSION_STARTED", "Q01", 0, {
                "latent_preferences": full_features(),
            }),
            event(2, "RECOMMENDER_ROUND_INTEGRATED", "Q01", 0, {
                "books": [book(
                    "B01",
                    "A",
                    full_features(),
                    advisor_constraint_violations=["language"],
                )],
                "exposures": [exposure("E01", "B01", "Q01")],
            }),
            event(3, "EXPOSURE_PROCESSED", "Q01", 1, {
                "book_id": "B01",
                "title": "A",
                "author": "Author",
                "first_book_evaluation": True,
                "hard_constraint_violated": False,
            }),
            event(4, "CHOICE_ATTEMPTED", "Q01", 2, {
                "chosen_book_ids": ["B01"],
                "attempts": [{"book_id": "B01", "response": "YES"}],
            }),
        ]

        metrics = calculate_run_metrics(run(events))

        self.assertEqual(metrics["constraint_violation_count"], 1)
        self.assertEqual(metrics["constraint_violation_rate"], 1.0)

    def test_constraint_filter_removes_books_from_operational_eligibility(self):
        events = [
            event(1, "SESSION_STARTED", "Q01", 0, {
                "latent_preferences": full_features(),
            }),
            event(2, "RECOMMENDER_ROUND_INTEGRATED", "Q01", 0, {
                "books": [
                    book(
                        "B01",
                        "Filtered",
                        full_features(),
                        advisor_constraint_violations=["language"],
                    ),
                    book("B02", "Eligible", full_features()),
                ],
                "exposures": [
                    exposure("E01", "B01", "Q01"),
                    exposure("E02", "B02", "Q01"),
                ],
            }),
            event(3, "CONSTRAINT_FILTER_APPLIED", "Q01", 0, {
                "filtered_books": [{"book_id": "B01"}],
            }),
            event(4, "EXPOSURE_PROCESSED", "Q01", 1, {
                "book_id": "B02",
                "title": "Eligible",
                "author": "Author",
                "first_book_evaluation": True,
                "hard_constraint_violated": False,
            }),
        ]

        metrics = calculate_run_metrics(run(events, status="HORIZON_END"))

        self.assertEqual(metrics["recommended_book_count"], 2)
        self.assertEqual(
            metrics["recommended_constraint_violation_count"],
            1,
        )
        self.assertEqual(metrics["recommended_constraint_violation_rate"], 0.5)
        self.assertEqual(metrics["constraint_filter_application_count"], 1)
        self.assertEqual(metrics["constraint_filtered_book_count"], 1)
        self.assertEqual(metrics["constraint_filter_coverage"], 1.0)
        self.assertEqual(metrics["opg"], 1.0)
        self.assertEqual(metrics["opg_final"], 1.0)

    def test_books_from_two_recommender_rounds_participate_in_opg(self):
        events = [
            event(1, "SESSION_STARTED", "Q01", 0, {
                "latent_preferences": full_features(),
            }),
            event(2, "RECOMMENDER_ROUND_INTEGRATED", "Q01", 0, {
                "books": [book("B01", "Initial", full_features())],
                "exposures": [exposure("E01", "B01", "Q01")],
            }),
            event(3, "RECOMMENDER_ROUND_INTEGRATED", "Q02", 1, {
                "books": [book("B02", "Clarified", full_features())],
                "exposures": [exposure("E02", "B02", "Q02")],
            }),
            event(4, "EXPOSURE_PROCESSED", "Q02", 1, {
                "book_id": "B02",
                "title": "Second round",
                "author": "Author",
                "first_book_evaluation": True,
                "hard_constraint_violated": False,
            }),
        ]

        metrics = calculate_run_metrics(run(events, status="HORIZON_END"))

        self.assertEqual(metrics["opg"], 1 / 2)
        self.assertEqual(metrics["opg_final"], 1.0)

    def test_role_metrics_reconstruct_planner_specialist_and_unanswered(self):
        events = [
            event(1, "ADVISOR_ACTION_SELECTED", "Q01", 1, {
                "action": "STAY_SILENT",
                "advisor_trigger": {
                    "trigger_type": "USER_REQUEST",
                    "request_reason": "USER_STUCK",
                },
                "planner": {
                    "output": {"action": "GUIDED_REVIEW"},
                    "validation_status": "VALID",
                },
                "specialists": {
                    "guide": {"validation_status": "INVALID"},
                },
                "guide_intent_audit": {
                    "status": "SATISFIABLE_NOT_SATISFIED",
                    "objective": "REVEAL_NEW_FACTS",
                    "avoidable_confirmation_count": 3,
                },
                "failure_origin": "GUIDE_SPECIALIST",
                "selector_validation_reason": "REFUSAL",
                "selector_validation_attempts": [],
            }),
            event(2, "ITEM_DETAIL_UNANSWERED", "Q01", 1, {
                "phase": "CHOOSE",
                "failure_origin": "ITEM_DETAIL_SPECIALIST",
                "failure_reason": "REFUSAL",
            }),
        ]

        metrics = calculate_run_metrics(run(events, status="ABANDONED"))

        self.assertEqual(metrics["planned_vs_executed_action_counts"], {
            "GUIDED_REVIEW->STAY_SILENT": 1,
        })
        self.assertEqual(metrics["invalidity_by_role_and_trigger"], {
            "GUIDE_SPECIALIST/USER_REQUEST/USER_STUCK": 1,
            "ITEM_DETAIL_SPECIALIST/ITEM_DETAIL/CHOOSE": 1,
        })
        self.assertEqual(metrics["content_refusal_by_origin"], {
            "GUIDE_SPECIALIST": 1,
            "ITEM_DETAIL_SPECIALIST": 1,
        })
        self.assertEqual(metrics["content_refusal_by_origin_and_trigger"], {
            "GUIDE_SPECIALIST/USER_REQUEST/USER_STUCK": 1,
            "ITEM_DETAIL_SPECIALIST/ITEM_DETAIL/CHOOSE": 1,
        })
        self.assertEqual(metrics["guide_intent_audit_counts"], {
            "SATISFIABLE_NOT_SATISFIED": 1,
        })
        self.assertEqual(metrics["guide_avoidable_confirmation_count"], 3)
        self.assertEqual(
            metrics["guide_avoidable_confirmation_decision_count"], 1,
        )
        self.assertEqual(metrics["forced_unanswered_count"], 1)

    def test_k2_refusals_are_grouped_by_selection_origin_and_trigger(self):
        metrics = calculate_run_metrics(run([
            event(1, "ADVISOR_ACTION_COMPLETED", "Q01", 2, {
                "action": "STAY_SILENT",
                "selection_origin": "LLM",
                "advisor_trigger": {
                    "trigger_type": "USER_REQUEST",
                    "request_reason": "USER_STUCK",
                },
                "result": {"same_state_refusal": True},
            }),
            event(2, "ADVISOR_ACTION_COMPLETED", "Q01", 3, {
                "action": "STAY_SILENT",
                "selection_origin": "FIXED",
                "advisor_trigger": {
                    "trigger_type": "USER_REQUEST",
                    "request_reason": "CHOICE_FAILED",
                },
                "result": {"same_state_refusal": True},
            }),
        ], status="ABANDONED"))

        self.assertEqual(metrics["advisor_k2_refusal_by_origin_and_trigger"], {
            "FIXED/USER_REQUEST/CHOICE_FAILED": 1,
            "LLM/USER_REQUEST/USER_STUCK": 1,
        })

    def test_guide_disclosure_only_is_distinct_from_a_next_book_change(self):
        metrics = calculate_run_metrics(run([
            event(1, "ADVISOR_ACTION_COMPLETED", "Q01", 1, {
                "action": "GUIDED_REVIEW",
                "selection_origin": "LLM",
                "guide_productivity": {
                    "evidence_progress": True,
                    "next_book_progress": False,
                },
                "result": {},
            }),
        ]))

        self.assertEqual(metrics["guided_review_next_book_progress_count"], 0)
        self.assertEqual(metrics["guided_review_next_book_change_rate"], 0.0)
        self.assertEqual(metrics["guided_review_disclosure_only_count"], 1)
        self.assertEqual(metrics["guided_review_disclosure_only_rate"], 1.0)

    def test_silence_taxonomy_and_invalid_planner_matrix_are_distinct(self):
        events = [
            event(1, "ADVISOR_ACTION_SELECTED", "Q01", 1, {
                "action": "STAY_SILENT",
                "silence_kind": "DELIBERATE_STAY_SILENT",
                "planner": {"output": {"action": "STAY_SILENT"}},
            }),
            event(2, "ADVISOR_ACTION_SELECTED", "Q01", 1, {
                "action": "STAY_SILENT",
                "silence_kind": "INVALID_PLANNER_FALLBACK",
                "failure_origin": "PLANNER",
                "planner": {"validation_status": "INVALID"},
            }),
            event(3, "ADVISOR_ACTION_SELECTED", "Q01", 1, {
                "action": "STAY_SILENT",
                "silence_kind": "INVALID_GUIDE_SPECIALIST_FALLBACK",
                "failure_origin": "GUIDE_SPECIALIST",
                "planner": {
                    "output": {"action": "GUIDED_REVIEW"},
                    "validation_status": "VALID",
                },
                "specialists": {"guide": {"validation_status": "INVALID"}},
            }),
        ]

        metrics = calculate_run_metrics(run(events, status="ABANDONED"))

        self.assertEqual(metrics["deliberate_stay_silent_count"], 1)
        self.assertEqual(metrics["invalid_planner_fallback_count"], 1)
        self.assertEqual(metrics["invalid_guide_specialist_fallback_count"], 1)
        self.assertEqual(metrics["planned_vs_executed_action_counts"], {
            "GUIDED_REVIEW->STAY_SILENT": 1,
            "INVALID_PLANNER->STAY_SILENT": 1,
            "STAY_SILENT->STAY_SILENT": 1,
        })


if __name__ == "__main__":
    unittest.main()
