import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_space import FEATURE_DOMAINS
from advisor.policy.fixed_priority import select_fixed_priority_action
from advisor.policy.item_detail import _valid_selection
from config import USER_BEHAVIOR_PARAMETERS
from experiment import create_episode
from experiment.snapshot import environment_version
from experiment.artifacts import MODEL1_SNAPSHOT_CONTRACT
from session import (
    _choice_terminal_reason,
    _end_at_horizon,
    _initial_session_state,
    _next_item_detail_request,
    _record_recommender_environment,
    _select_item_detail_feature,
    run_advisor_after_item_detail,
    run_prepared_episode,
    run_recommender_round,
    run_user_decisions,
)
from user import User, attempt_choose, next_user_action


def specialist_choosing(choose):
    """Offline stand-in for the ablation-only LLM Item Detail specialist."""
    def select(context, **_):
        feature_id = choose(context["effective_detail_feature_ids"])
        return {
            **_valid_selection(context["book"]["book_id"], feature_id, "LLM_ADVISOR_POLICY"),
            "attempt_count": 1,
            "logical_call_count": 1,
        }
    return select


def started_user(seed=42):
    latent = {
        feature: values[0]
        for feature, values in FEATURE_DOMAINS.items()
    }
    user = User(latent_preferences=latent, seed=seed)
    user.start_session()
    return user


def prepared_episode():
    user = started_user()
    initialization = {
        feature: {
            "feature": feature,
            "source": "PREPARED",
            "allowed_values": list(values),
            "historical_books": [],
            "counts": {value: 0 for value in values},
            "probabilities": {
                value: 1 / len(values)
                for value in values
            },
            "sampled_value": user.latent_preferences[feature],
            "seed": 42,
        }
        for feature, values in FEATURE_DOMAINS.items()
    }
    return create_episode(
        episode_id="dataset-request-1-rep-1",
        source={
            "dataset": "DATASET",
            "record_id": "request-1",
            "author_id": "requester-1",
            "request_date": None,
        },
        request={
            "query": "Recommend a book.",
            "recipient": "SELF",
            "constraints": {},
            "constraint_evidence": {},
            "initially_revealed_preferences": {},
            "initially_incorporated_preferences": {},
        },
        replication={"replication_id": 1, "seed": 42},
        user={
            "profile_id": "reader-1",
            "eligible_prior_history": [],
            "latent_preferences": user.latent_preferences,
            "preference_initialization": initialization,
            "preference_generation": user.preference_generation,
            "choice_acceptance_k": user.choice_acceptance_k,
        },
        initial_environment={
            "recommender_outputs": [],
            "books": [],
            "exposures": [],
        },
        configuration={
            "simulation_contract": MODEL1_SNAPSHOT_CONTRACT,
            "models": {"USER": "provider/user-model"},
            "parameters": {"user_behavior": USER_BEHAVIOR_PARAMETERS},
            "code_revision": "abc123",
            "environment_version": environment_version(),
        },
    )


class SessionEventTests(unittest.TestCase):
    @patch("session.select_llm_item_detail_feature")
    def test_principal_item_detail_uses_common_rule_for_every_policy(self, select):
        """The User request is resolved before any policy-specific selector."""
        user = started_user()
        user.choice_acceptance_k = 6
        visible_features = {
            feature: user.latent_preferences[feature]
            for feature in list(FEATURE_DOMAINS)[:5]
        }
        user.update_book_evidence("B01", visible_features)
        state = {
            "books": [{
                "book_id": "B01", "title": "Book", "author": "Author",
                "features": dict(user.latent_preferences),
            }],
            "canonical_disclosures": {},
        }

        for policy_name in (
            "LLM", "FIXED", "UNIFORM", "HEURISTIC", "ALWAYS_SILENT",
        ):
            context, selection = _select_item_detail_feature(
                state,
                user,
                "B01",
                advisor_policy=policy_name,
                advisor_model="not-used",
            )
            self.assertEqual(
                selection["feature_id"],
                context["effective_detail_feature_ids"][0],
            )
            self.assertEqual(
                selection["parameter_source"],
                "COMMON_ITEM_DETAIL_RULE",
            )
            self.assertEqual(selection["logical_call_count"], 0)

        select.assert_not_called()

    def test_horizon_after_a_choice_preserves_chosen_status_and_reason(self):
        state = {
            "status": "RUNNING",
            "initiative": "USER",
            "chosen_book_ids": ["B01"],
            "choice_passage_active": True,
            "search_willingness": 1.0,
            "evaluation_events": [],
        }

        result = _end_at_horizon(
            state, trigger_action="ATTEMPT_CHOOSE", response_completed=True,
        )

        self.assertEqual(result["status"], "CHOSEN")
        terminal = next(
            event["data"] for event in result["evaluation_events"]
            if event["type"] == "SESSION_ENDED"
        )
        self.assertEqual(terminal["choice_terminal_reason"], "HORIZON_AFTER_CHOICE")

    def test_choice_terminal_reason_uses_the_closed_precedence(self):
        state = {
            "choice_passage_active": True,
            "chosen_book_ids": [],
            "status": "HORIZON_END",
            "search_willingness": 0.0,
            "last_user_action_result": {"abandonment_reason": "USER_DISENGAGED"},
        }
        self.assertEqual(_choice_terminal_reason(state), "HORIZON_AFTER_CHOICE")

        state["status"] = "ABANDONED"
        self.assertEqual(
            _choice_terminal_reason(state),
            "ATTENTION_EXHAUSTED_AFTER_CHOICE",
        )

        state["search_willingness"] = 1.0
        state["exposures"] = [{"active": True, "seen": False}]
        self.assertEqual(_choice_terminal_reason(state), "USER_STOPPED_AFTER_CHOICE")
        state["last_user_action_result"] = {
            "abandonment_reason": "NO_FURTHER_INFORMATIVE_ACTION"
        }
        state["exposures"] = []
        self.assertEqual(_choice_terminal_reason(state), "SHORTLIST_EXHAUSTED")
    def test_recommender_environment_records_received_and_unavailable_outputs(self):
        state = {
            "recommender_outputs": [{
                "recommender_id": "R1",
                "response": "A recommendation.",
            }],
            "unavailable_recommender_outputs": [{
                "recommender_id": "R2",
                "error": "Unavailable.",
            }],
            "evaluation_events": [],
            "current_request_id": "Q01",
            "current_request_query": "A request.",
            "user_turns": 0,
            "books": [],
            "exposures": [],
        }
        _record_recommender_environment(
            state,
            visible_recommender_ids={"R1"},
        )
        received, unavailable, _ = state["evaluation_events"]
        self.assertEqual(received["type"], "RECOMMENDER_RESPONSE_RECEIVED")
        self.assertTrue(received["data"]["user_visible"])
        self.assertEqual(unavailable["type"], "RECOMMENDER_RESPONSE_UNAVAILABLE")

    def test_item_detail_rejects_a_process_phase(self):
        user = started_user()
        state = {
            "books": [{"book_id": "B01", "title": "Book", "author": "Author"}],
            "exposures": [{
                "exposure_id": "E01", "book_id": "B01", "active": True,
                "seen": False, "rank": 1, "recommender_id": "R1",
                "visible_features": {}, "violated_constraints": [],
            }],
            "item_detail_candidate_book_ids": ["B01"],
            "item_detail_phase": "PROCESS",
            "search_willingness": 1.0,
            "evaluation_events": [],
            "current_request_id": "Q01",
            "user_turns": 0,
        }

        with self.assertRaisesRegex(ValueError, "only during CHOOSE"):
            _next_item_detail_request(state, user)
        with self.assertRaisesRegex(ValueError, "only during CHOOSE"):
            run_advisor_after_item_detail(
                {
                    "last_user_action_result": {
                        "action": "ITEM_DETAIL_REQUEST",
                        "detail_decision": {"phase": "PROCESS"},
                    },
                },
                user,
            )

    @patch(
        "session.select_llm_item_detail_feature",
        side_effect=specialist_choosing(lambda feature_ids: feature_ids[0]),
    )
    def test_choose_detail_retains_the_same_k_under_uncertainty(self, _select):
        user = started_user()
        visible_features = {
            feature: values[0]
            for feature, values in list(FEATURE_DOMAINS.items())[1:6]
        }
        user.update_book_evidence("B01", visible_features)
        user.evaluate_book("B01")
        user.choice_acceptance_k = 6
        user.continuation_rng = Mock()
        user.continuation_rng.random.return_value = 0.0
        state = {
            "status": "RUNNING",
            "books": [{
                "book_id": "B01",
                "title": "Book One",
                "author": "Author One",
                "features": {
                    feature: user.latent_preferences[feature]
                    for feature in FEATURE_DOMAINS
                },
            }],
            "exposures": [{
                "exposure_id": "E01", "book_id": "B01", "active": True,
                "seen": True, "rank": 1, "recommender_id": "R1",
                "visible_features": visible_features,
                "violated_constraints": [],
            }],
            "item_detail_candidate_book_ids": ["B01"],
            "item_detail_history": [],
            "item_detail_phase": "CHOOSE",
            "item_detail_sequence_active": True,
            "item_detail_specialist_ablation": True,
            "search_willingness": 1.0,
            "interaction_effort_units": 0,
            "progress": [],
            "unproductive_steps": 0,
            "pending_progress": None,
            "evaluation_events": [],
            "current_request_id": "Q01",
            "user_turns": 0,
            "evidence_version": 0,
        }
        initial = attempt_choose(user, state["exposures"])
        self.assertEqual(initial["chosen_book_ids"], [])

        request = _next_item_detail_request(state, user)
        state["last_user_action_result"] = request
        run_advisor_after_item_detail(
            state,
            user,
            advisor_policy=select_fixed_priority_action,
        )
        updated = attempt_choose(user, state["exposures"])

        self.assertEqual(
            state["item_detail_history"][0]["phase"], "CHOOSE"
        )
        self.assertEqual(
            updated["choice_acceptance_k"], user.choice_acceptance_k
        )
        self.assertEqual(updated["chosen_book_ids"], [])
        self.assertEqual(updated["attempts"][0]["response"], "UNCERTAIN")
        state["item_detail_phase"] = "CHOOSE"
        state["item_detail_candidate_book_ids"] = ["B01"]
        follow_up = _next_item_detail_request(state, user)
        self.assertIsNotNone(follow_up)
        self.assertNotIn("feature", follow_up)
        self.assertEqual(follow_up["book_id"], "B01")

    @patch(
        "session.select_llm_item_detail_feature",
        # The canonically mismatching feature is the case a re-triage would expose.
        side_effect=specialist_choosing(
            lambda feature_ids: feature_ids[feature_ids.index("storyline")]
        ),
    )
    def test_choose_detail_does_not_reapply_triage_to_a_fixed_candidate(self, _select):
        user = started_user()
        visible_features = {
            "characterization": user.latent_preferences["characterization"],
        }
        canonical_features = {
            feature: user.latent_preferences[feature]
            for feature in FEATURE_DOMAINS
        }
        canonical_features["storyline"] = next(
            value for value in FEATURE_DOMAINS["storyline"]
            if value != user.latent_preferences["storyline"]
        )
        user.update_book_evidence("B01", visible_features)
        user.evaluate_book("B01")
        self.assertEqual(user.book_states["B01"]["status"], "SHORTLISTED")
        state = {
            "status": "RUNNING",
            "initiative": "ITEM_DETAIL",
            "books": [{
                "book_id": "B01",
                "title": "Book One",
                "author": "Author One",
                "features": canonical_features,
            }],
            "exposures": [{
                "exposure_id": "E01",
                "book_id": "B01",
                "active": True,
                "seen": True,
                "rank": 1,
                "recommender_id": "R1",
                "visible_features": visible_features,
                "violated_constraints": [],
            }],
            "last_user_action_result": {
                "action": "ITEM_DETAIL_REQUEST",
                "book_id": "B01",
                "detail_decision": {"phase": "CHOOSE"},
            },
            "choice_sequence_active": True,
            "choice_current_book_id": "B01",
            "choice_candidate_book_ids": [],
            "choice_failed_pending": False,
            "chosen_book_ids": [],
            "item_detail_candidate_book_ids": ["B01"],
            "item_detail_history": [],
            "item_detail_phase": "CHOOSE",
            "item_detail_sequence_active": True,
            "item_detail_specialist_ablation": True,
            "search_willingness": 1.0,
            "interaction_effort_units": 0,
            "progress": [],
            "unproductive_steps": 0,
            "pending_progress": None,
            "evaluation_events": [],
            "current_request_id": "Q01",
            "user_turns": 0,
            "evidence_version": 0,
        }

        run_advisor_after_item_detail(
            state,
            user,
            advisor_policy=select_fixed_priority_action,
        )

        self.assertEqual(state["item_detail_history"][-1]["feature"], "storyline")
        self.assertEqual(user.book_states["B01"]["status"], "SHORTLISTED")
        self.assertEqual(state["choice_current_book_id"], "B01")
        self.assertFalse(state["choice_failed_pending"])
        self.assertEqual(
            next_user_action(
                user=user,
                exposures=state["exposures"],
                user_steps=0,
                choice_sequence_active=state["choice_sequence_active"],
                choice_current_book_id=state["choice_current_book_id"],
                choice_candidate_book_ids=state["choice_candidate_book_ids"],
                choice_failed_pending=state["choice_failed_pending"],
                has_reconsiderable_shortlist=False,
                search_willingness=state["search_willingness"],
            ),
            "ATTEMPT_CHOOSE",
        )

    @patch("session.select_llm_item_detail_feature")
    def test_invalid_detail_is_forced_without_disclosure_or_second_call(self, select):
        user = started_user()
        user.choice_acceptance_k = 6
        visible_features = {
            feature: user.latent_preferences[feature]
            for feature in list(FEATURE_DOMAINS)[:5]
        }
        user.update_book_evidence("B01", visible_features)
        user.evaluate_book("B01")
        state = {
            "status": "RUNNING",
            "books": [{
                "book_id": "B01", "title": "Book", "author": "Author",
                "features": dict(user.latent_preferences),
            }],
            "exposures": [{
                "exposure_id": "E01", "book_id": "B01", "active": True,
                "seen": True, "rank": 1, "recommender_id": "R1",
                "visible_features": visible_features,
                "violated_constraints": [],
            }],
            "canonical_disclosures": {},
            "item_detail_candidate_book_ids": ["B01"],
            "item_detail_history": [],
            "item_detail_phase": "CHOOSE",
            "item_detail_sequence_active": True,
            # The invalid-specialist path is retained solely for the explicit
            # architecture ablation.  The principal path is deterministic.
            "item_detail_specialist_ablation": True,
            "search_willingness": 1.0,
            "interaction_effort_units": 0,
            "progress": [], "unproductive_steps": 0,
            "pending_progress": None, "evaluation_events": [],
            "current_request_id": "Q01", "user_turns": 0,
        }
        request = _next_item_detail_request(state, user)
        state["last_user_action_result"] = request
        select.return_value = {
            "validation_status": "INVALID",
            "validation_reason": "INVALID_OUTPUT",
            "logical_call_count": 1,
            "validation_attempts": [],
        }

        run_advisor_after_item_detail(state, user)

        self.assertEqual(select.call_count, 1)
        self.assertEqual(state["canonical_disclosures"], {})
        self.assertEqual(
            state["item_detail_history"][-1]["failure_reason"],
            "INVALID_OUTPUT",
        )
        self.assertEqual(state["interaction_effort_units"], 1)
        forced = next(
            event["data"]
            for event in state["evaluation_events"]
            if event["type"] == "CHOICE_ATTEMPTED"
        )
        self.assertEqual(
            forced["attempts"][0]["choice_evidence_status"],
            "FORCED_UNANSWERED",
        )
        self.assertIsNone(state["choice_current_book_id"])

    def test_non_shortlisted_book_cannot_request_choose_phase_detail(self):
        user = started_user()
        user.update_book_evidence("B01", {"pace": "fast"})
        user.evaluate_book("B01")
        user.book_states["B01"]["status"] = "CHOSEN"
        state = {
            "books": [{"book_id": "B01", "title": "Book", "author": "Author"}],
            "exposures": [{
                "exposure_id": "E01", "book_id": "B01", "active": True,
                "seen": True, "rank": 1, "recommender_id": "R1",
                "visible_features": {"pace": "fast"},
                "violated_constraints": [],
            }],
            "item_detail_candidate_book_ids": ["B01"],
            "item_detail_history": [],
            "item_detail_phase": "CHOOSE",
            "search_willingness": 1.0,
            "evaluation_events": [],
            "current_request_id": "Q01",
            "user_turns": 0,
        }

        self.assertIsNone(_next_item_detail_request(state, user))
        self.assertEqual(state["item_detail_history"], [])

        user.book_states["B01"]["status"] = "SET_ASIDE"
        state["item_detail_candidate_book_ids"] = ["B01"]

        self.assertIsNone(_next_item_detail_request(state, user))
        self.assertEqual(state["item_detail_history"], [])

    def test_prepared_session_records_structured_evaluator_only_trajectory(self):
        episode = prepared_episode()

        state = run_prepared_episode(
            episode,
            advisor_policy=None,
            print_fn=lambda _: None,
        )

        events = state["evaluation_events"]
        self.assertEqual(
            [event["event_id"] for event in events],
            list(range(1, len(events) + 1)),
        )
        self.assertEqual(events[0]["type"], "SESSION_STARTED")
        self.assertIn("RECOMMENDER_ROUND_INTEGRATED", {
            event["type"] for event in events
        })
        self.assertEqual(events[-1]["type"], "SESSION_ENDED")
        self.assertEqual(events[-1]["data"]["status"], "ABANDONED")
        self.assertTrue(all("data" in event for event in events))
        self.assertTrue(all("user_step" in event for event in events))
        self.assertIn("factual_intervention_records", state)

    def test_process_records_each_exposure_and_book_state(self):
        user = started_user()
        state = _initial_session_state("Recommend a book", {}, user)
        state["current_request_id"] = "Q01"
        state["current_request_query"] = state["current_query"]
        state["books"] = [{
            "book_id": "B01",
            "title": "Book One",
            "author": "Author One",
            "exposures": [],
        }]
        state["exposures"] = [{
            "exposure_id": "E01",
            "book_id": "B01",
            "recommender_id": "R1",
            "request_id": "Q01",
            "rank": 1,
            "active": True,
            "seen": False,
            "visible_features": {
                "pace": user.latent_preferences["pace"],
            },
            "violated_constraints": [],
        }]
        state["canonical_disclosures"] = {
            "B01": {"pace": user.latent_preferences["pace"]},
        }

        run_user_decisions(state, user, advisor_enabled=False)

        event = next(
            event
            for event in state["evaluation_events"]
            if event["type"] == "EXPOSURE_PROCESSED"
        )
        self.assertEqual(event["request_id"], "Q01")
        self.assertEqual(event["data"]["exposure_id"], "E01")
        self.assertTrue(event["data"]["first_book_evaluation"])
        self.assertIsNone(event["data"]["previous_book_state"])
        self.assertEqual(
            event["data"]["book_state"]["status"],
            "SHORTLISTED",
        )
        decision_event = next(
            event
            for event in state["evaluation_events"]
            if event["type"] == "USER_ACTION_SELECTED"
        )
        decision_state = decision_event["data"]["processing_decision_state"]
        self.assertEqual(decision_event["data"]["action"], "PROCESS")
        self.assertEqual(decision_state["unprocessed_book_count"], 1)
        self.assertEqual(decision_state["processed_book_count"], 0)
        self.assertNotIn("modeled_choice_overload", decision_state)

    @patch("session.get_valid_actions", return_value=[])
    def test_process_does_not_call_advisor_until_the_block_finishes(
        self,
        valid_actions,
    ):
        user = started_user()
        user.continuation_rng = Mock()
        user.continuation_rng.random.return_value = 0.0
        features = dict(user.latent_preferences)
        state = _initial_session_state("Recommend a book", {}, user)
        state["current_request_id"] = "Q01"
        state["current_request_query"] = state["current_query"]
        state["books"] = [
            {"book_id": "B01", "title": "Book One", "author": "Author One"},
            {"book_id": "B02", "title": "Book Two", "author": "Author Two"},
        ]
        state["exposures"] = [
            {
                "exposure_id": "E01",
                "book_id": "B01",
                "recommender_id": "R1",
                "request_id": "Q01",
                "rank": 1,
                "active": True,
                "seen": False,
                "visible_features": features,
                "violated_constraints": [],
            },
            {
                "exposure_id": "E02",
                "book_id": "B02",
                "recommender_id": "R1",
                "request_id": "Q01",
                "rank": 2,
                "active": True,
                "seen": False,
                "visible_features": features,
                "violated_constraints": [],
            },
        ]
        state["canonical_disclosures"] = {
            "B01": dict(features),
            "B02": dict(features),
        }
        def valid_actions_after_processing(*_args, **_kwargs):
            self.assertTrue(all(
                exposure["seen"] for exposure in state["exposures"]
            ))
            return []

        valid_actions.side_effect = valid_actions_after_processing

        run_user_decisions(state, user, advisor_enabled=True)

        # A shortlist proceeds directly to CHOOSE without an Advisor window.
        valid_actions.assert_not_called()
        self.assertTrue(all(
            exposure["seen"] for exposure in state["exposures"]
        ))
        processed = [
            event for event in state["evaluation_events"]
            if event["type"] == "EXPOSURE_PROCESSED"
        ]
        self.assertEqual([event["data"]["exposure_id"] for event in processed], [
            "E01", "E02",
        ])
        self.assertEqual(state["status"], "CHOSEN")
        revealed_features = {
            feature
            for event in state["evaluation_events"]
            if event["type"] == "USER_PREFERENCES_REVEALED"
            for feature in event["data"]["preferences"]
        }
        self.assertIn("pace", revealed_features)
        self.assertIn("storyline", revealed_features)

    @patch(
        "session.stuck_decision",
        return_value={
            "action": "ASK_ADVISOR",
            "quality": 0.0,
            "difficulty": 0.0,
            "probability": 1.0,
            "draw": 0.0,
            "terminal_status": None,
            "abandonment_reason": None,
            "user_steps": 1,
        },
    )
    @patch("session.get_valid_actions", return_value=[{"action": "STAY_SILENT"}])
    def test_user_stuck_can_still_return_initiative_to_advisor(
        self,
        valid_actions,
        _stuck_decision,
    ):
        user = started_user()
        state = _initial_session_state("Recommend a book", {}, user)

        run_user_decisions(state, user, advisor_enabled=True)

        self.assertTrue(valid_actions.called)
        self.assertEqual(state["last_user_action"], "ASK_ADVISOR")
        self.assertEqual(state["initiative"], "ADVISOR")

    @patch("session._profile_books", return_value=[])
    @patch(
        "session.extract_recommendation_batch",
        return_value={"books": []},
    )
    @patch("session.run_recommenders", return_value=[])
    def test_reformulation_archives_previous_global_request_without_erasing_user_memory(
        self,
        _run_recommenders,
        _extract,
        _profile,
    ):
        user = started_user()
        state = _initial_session_state("Old query", {}, user)
        state["recommender_round"] = 1
        state["current_request_id"] = "Q01"
        state["current_request_query"] = "Old query"
        state["current_query"] = "Reformulated query"
        state["books"] = [{"book_id": "B01", "title": "Old Book"}]
        state["exposures"] = [{
            "exposure_id": "E01",
            "book_id": "B01",
            "active": True,
        }]
        user.book_states["B01"] = {"status": "SHORTLISTED"}

        run_recommender_round(state, user)

        archived = next(
            event
            for event in state["evaluation_events"]
            if event["type"] == "GLOBAL_REQUEST_ARCHIVED"
        )
        self.assertEqual(archived["request_id"], "Q01")
        self.assertEqual(archived["data"]["query"], "Old query")
        self.assertEqual(
            archived["data"]["book_states"]["B01"]["status"],
            "SHORTLISTED",
        )
        self.assertEqual(state["current_request_id"], "Q02")
        self.assertEqual(state["current_request_query"], "Reformulated query")
        self.assertEqual(
            user.book_states,
            {"B01": {"status": "SHORTLISTED"}},
        )


if __name__ == "__main__":
    unittest.main()
