import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from requests import HTTPError


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from experiment import create_episode, load_run, write_episode
from experiment.snapshot import environment_version
from experiment.artifacts import MODEL1_SNAPSHOT_CONTRACT
from completion import (
    LlmRequestTimeoutError,
    current_llm_usage_events,
    usage_snapshot,
)
from advisor.context.books.knowledge import ExternalDependencyError
from recommenders import RecommenderTransportError
from experiment.runner import (
    ALWAYS_SILENT,
    FIXED_PRIORITY_POLICY,
    HEURISTIC_ACTION_POLICY,
    LLM_ADVISOR_POLICY,
    NO_ADVISOR,
    UNIFORM_ACTION_POLICY,
    execute_condition,
    execute_condition_file,
)
from advisor.policy import (
    select_always_silent_action,
    select_heuristic_action,
    select_fixed_priority_action,
    select_uniform_valid_action,
)
from advisor.policy.llm_selector import select_llm_advisor_action_with_model
from feature_space import FEATURE_DOMAINS
from config import USER_BEHAVIOR_PARAMETERS


def episode_record():
    latent_preferences = {
        feature: values[0]
        for feature, values in FEATURE_DOMAINS.items()
    }
    preference_initialization = {
        feature: {
            "probabilities": {
                value: 1 / len(values)
                for value in values
            },
        }
        for feature, values in FEATURE_DOMAINS.items()
    }
    return create_episode(
        episode_id="dataset-request-1-rep-1",
        source={
            "dataset": "DATASET",
            "record_id": "request-1",
            "author_id": "reader-1",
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
            "latent_preferences": latent_preferences,
            "preference_initialization": preference_initialization,
            "preference_generation": {
                "model": "INDEPENDENT_CONDITIONAL_CATEGORICAL",
                "correlations": "NOT_MODELED",
                "history_prior": "LAPLACE_SMOOTHED_PER_FEATURE",
                "query_conditioning": "RESTRICT_SUPPORT_TO_REVEALED_VALUES",
            },
            "choice_acceptance_k": 6,
        },
        initial_environment={
            "recommender_outputs": [],
            "books": [],
            "exposures": [],
        },
        configuration={
            "simulation_contract": MODEL1_SNAPSHOT_CONTRACT,
            "models": {"USER": "provider/user"},
            "parameters": {"user_behavior": USER_BEHAVIOR_PARAMETERS},
            "code_revision": "abc123",
            "environment_version": environment_version(),
        },
    )


def prepared_episode_record():
    episode = episode_record()
    episode["preparation_usage"] = {
        "llm_call_count": 3,
        "llm_cost_usd": 0.12,
        "llm_input_cost_usd": 0.04,
        "llm_output_cost_usd": 0.08,
        "llm_total_cost_usd": 0.12,
    }
    return episode


def completed_state():
    return {
        "status": "ABANDONED",
        "evaluation_events": [{
            "event_id": 1,
            "type": "SESSION_ENDED",
            "request_id": "Q01",
            "user_step": 0,
            "data": {"status": "ABANDONED"},
        }],
        "user_turns": 0,
        "final_user_state": {
            "latent_preferences": {},
            "revealed_preferences": {},
            "book_states": {},
        },
    }


class ExperimentRunnerTests(unittest.TestCase):
    @patch("advisor.policy.llm_selector.select_llm_planner")
    def test_policy_model_wrapper_replaces_the_session_model(
        self, planner,
    ):
        planner.return_value = {
            "validation_status": "INVALID",
            "action": "STAY_SILENT",
            "feature_id": "",
            "logical_call_count": 1,
            "planner_proposal": {},
            "planner_audit": {},
        }

        select_llm_advisor_action_with_model(
            policy_model="openai/gpt-5.4",
            model="openai/gpt-5.4-mini",
            valid_actions=["STAY_SILENT"],
            trigger_type="USER_TURN",
            advisor_context={},
            request_reason=None,
        )

        self.assertEqual(planner.call_args.kwargs["model"], "openai/gpt-5.4")

    @patch("experiment.runner.run_prepared_episode", return_value=completed_state())
    def test_policy_model_override_changes_only_planner_and_guide(
        self, run_episode,
    ):
        run = execute_condition(
            episode_record(),
            LLM_ADVISOR_POLICY,
            advisor_policy_model="openai/gpt-5.4",
        )

        selected_policy = run_episode.call_args.kwargs["advisor_policy"]
        self.assertEqual(
            selected_policy.keywords["policy_model"], "openai/gpt-5.4",
        )
        self.assertEqual(
            run["configuration"]["parameters"]["advisor_policy_task_models"],
            {
                "selector": "openai/gpt-5.4",
                "guide_specialist": "openai/gpt-5.4",
            },
        )
        options = run["configuration"]["policy_configuration"]["options"]
        self.assertEqual(options["planner"]["model"], "openai/gpt-5.4")
        self.assertEqual(options["guide_specialist"]["model"], "openai/gpt-5.4")

    @patch("experiment.runner.run_prepared_episode", return_value=completed_state())
    def test_no_policy_model_override_preserves_the_normal_snapshot(
        self, _run_episode,
    ):
        run = execute_condition(episode_record(), LLM_ADVISOR_POLICY)

        self.assertNotIn(
            "advisor_policy_task_models", run["configuration"]["parameters"],
        )


    def test_no_advisor_executes_a_prepared_episode_without_llm_calls(self):
        run = execute_condition(episode_record(), NO_ADVISOR)

        self.assertEqual(run["terminal_status"], "ABANDONED")
        self.assertEqual(run["events"][0]["type"], "SESSION_STARTED")
        self.assertEqual(run["events"][-1]["type"], "SESSION_ENDED")
        self.assertEqual(
            run["final_state"]["final_user_state"]["book_states"],
            {},
        )
        self.assertEqual(
            run["usage"]["condition_execution"]["llm_call_count"],
            0,
        )

    @patch("experiment.runner.run_prepared_episode")
    def test_timeout_becomes_a_resumable_technical_error(self, run_episode):
        run_episode.side_effect = LlmRequestTimeoutError(
            "LLM request timed out for ADVISOR/book_extraction using example/model"
        )

        run = execute_condition(episode_record(), LLM_ADVISOR_POLICY)

        self.assertEqual(run["terminal_status"], "ERROR")
        self.assertEqual(
            run["final_state"]["technical_failure"]["type"],
            "TIMEOUT",
        )
        self.assertIn(
            "ADVISOR/book_extraction",
            run["final_state"]["technical_failure"]["message"],
        )
        failure = run["final_state"]["technical_failure"]
        self.assertEqual(failure["failure_scope"], "CONDITION")
        self.assertEqual(failure["actor"], "ADVISOR")
        self.assertFalse(failure["shared_transport_failure"])
        self.assertTrue(failure["paired_rerun_required"])

    @patch("experiment.runner.run_prepared_episode")
    def test_timeout_records_the_policy_model_override(self, run_episode):
        run_episode.side_effect = LlmRequestTimeoutError("timed out")

        run = execute_condition(
            episode_record(),
            LLM_ADVISOR_POLICY,
            advisor_policy_model="openai/gpt-5.4",
        )

        self.assertEqual(run["terminal_status"], "ERROR")
        self.assertEqual(
            run["configuration"]["parameters"]["advisor_policy_task_models"],
            {
                "selector": "openai/gpt-5.4",
                "guide_specialist": "openai/gpt-5.4",
            },
        )

    @patch("experiment.runner.run_prepared_episode")
    def test_provider_400_aborts_instead_of_becoming_transport_error(
        self, run_episode,
    ):
        error = HTTPError("invalid structured output schema")
        error.response = SimpleNamespace(status_code=400)
        run_episode.side_effect = error

        with self.assertRaisesRegex(ValueError, "HTTP 400"):
            execute_condition(episode_record(), LLM_ADVISOR_POLICY)

    @patch("experiment.runner.run_prepared_episode")
    def test_external_dependency_failure_is_limited_to_one_run(self, run_episode):
        run_episode.side_effect = ExternalDependencyError("missing snapshot")

        run = execute_condition(episode_record(), LLM_ADVISOR_POLICY)

        self.assertEqual(run["terminal_status"], "ERROR")
        self.assertEqual(
            run["final_state"]["technical_failure"]["type"],
            "ExternalDependencyError",
        )
        self.assertTrue(
            run["final_state"]["technical_failure"]["shared_transport_failure"]
        )
        self.assertEqual(
            run["final_state"]["technical_failure"]["actor"], "ENVIRONMENT"
        )
        self.assertEqual(
            run["final_state"]["technical_failure"]["task"], "BOOK_KNOWLEDGE"
        )

    @patch("experiment.runner.run_prepared_episode")
    def test_transport_subclasses_are_marked_as_shared_failures(self, run_episode):
        class ProviderConnectionFailure(RecommenderTransportError):
            pass

        run_episode.side_effect = ProviderConnectionFailure("connection closed")

        run = execute_condition(episode_record(), LLM_ADVISOR_POLICY)

        self.assertEqual(run["terminal_status"], "ERROR")
        self.assertEqual(
            run["final_state"]["technical_failure"]["type"],
            "ProviderConnectionFailure",
        )
        self.assertTrue(
            run["final_state"]["technical_failure"]["shared_transport_failure"]
        )
        self.assertEqual(
            run["final_state"]["technical_failure"]["actor"], "RECOMMENDER"
        )
        self.assertEqual(
            run["final_state"]["technical_failure"]["task"], "RECOMMENDER_RESPONSE"
        )

    @patch("experiment.runner.run_prepared_episode")
    def test_llm_output_validation_failure_propagates_as_an_invariant_error(self, run_episode):
        run_episode.side_effect = ValueError("invalid structured model output")

        with self.assertRaisesRegex(ValueError, "invalid structured model output"):
            execute_condition(episode_record(), LLM_ADVISOR_POLICY)

    @patch("experiment.runner.run_prepared_episode")
    def test_condition_run_uses_preparation_usage_stored_in_episode(
        self,
        run_episode,
    ):
        run_episode.return_value = completed_state()

        run = execute_condition(prepared_episode_record(), LLM_ADVISOR_POLICY)

        self.assertEqual(
            run["usage"]["shared_preparation"]["llm_call_count"],
            3,
        )
        self.assertEqual(
            run["usage"]["shared_preparation"]["llm_cost_usd"],
            0.12,
        )
        self.assertEqual(run["usage"]["episode_modeled_cost"], {
            "input_cost_usd": 0.04,
            "output_cost_usd": 0.08,
            "cache_read_cost_usd": None,
            "cache_write_cost_usd": None,
            "total_cost_usd": 0.12,
            "cost_usd": 0.12,
        })
        self.assertEqual(run["usage"]["episode_paid_cost"], {
            "input_cost_usd": 0.04,
            "output_cost_usd": 0.08,
            "cache_read_cost_usd": None,
            "cache_write_cost_usd": None,
            "total_cost_usd": 0.12,
            "cost_usd": 0.12,
        })

    @patch("experiment.runner.run_prepared_episode")
    def test_llm_advisor_policy_uses_default_policy_and_builds_run(self, run_episode):
        run_episode.return_value = completed_state()

        run = execute_condition(episode_record(), LLM_ADVISOR_POLICY)

        self.assertNotIn("advisor_policy", run_episode.call_args.kwargs)
        self.assertEqual(run["condition"], LLM_ADVISOR_POLICY)
        self.assertEqual(
            run["configuration"]["policy"],
            LLM_ADVISOR_POLICY,
        )
        planner = run["configuration"]["policy_configuration"]["roles"][
            "planner"
        ]["prompt"]
        self.assertEqual(len(planner["sha256"]), 64)
        self.assertIn(
            "You are the internal PLANNER for one conversational book-recommendation turn",
            planner["text"],
        )
        self.assertEqual(run["terminal_status"], "ABANDONED")
        self.assertEqual(len(run["events"]), 1)
        self.assertNotIn("evaluation_events", run["final_state"])
        self.assertIn("final_user_state", run["final_state"])
        self.assertEqual(
            run["usage"]["condition_execution"]["llm_call_count"],
            0,
        )
        self.assertEqual(
            run["usage"]["actually_paid"]["llm_cost_usd"],
            0.0,
        )

    @patch("experiment.runner.run_prepared_episode")
    def test_no_advisor_passes_disabled_policy(self, run_episode):
        run_episode.return_value = completed_state()

        execute_condition(episode_record(), NO_ADVISOR)

        self.assertIsNone(run_episode.call_args.kwargs["advisor_policy"])

    @patch("experiment.runner.run_prepared_episode")
    def test_uniform_action_policy_uses_its_baseline_policy(self, run_episode):
        run_episode.return_value = completed_state()

        execute_condition(episode_record(), UNIFORM_ACTION_POLICY)

        self.assertIs(
            run_episode.call_args.kwargs["advisor_policy"],
            select_uniform_valid_action,
        )

    @patch("experiment.runner.run_prepared_episode")
    def test_always_silent_is_a_principal_explicit_policy(self, run_episode):
        run_episode.return_value = completed_state()

        execute_condition(episode_record(), ALWAYS_SILENT)

        self.assertIs(
            run_episode.call_args.kwargs["advisor_policy"],
            select_always_silent_action,
        )

    @patch("experiment.runner.run_prepared_episode")
    def test_fixed_priority_policy_uses_its_baseline_policy(self, run_episode):
        run_episode.return_value = completed_state()

        execute_condition(episode_record(), FIXED_PRIORITY_POLICY)

        self.assertIs(
            run_episode.call_args.kwargs["advisor_policy"],
            select_fixed_priority_action,
        )

    @patch("experiment.runner.run_prepared_episode")
    def test_heuristic_policy_uses_its_baseline_policy(self, run_episode):
        run_episode.return_value = completed_state()

        execute_condition(episode_record(), HEURISTIC_ACTION_POLICY)

        self.assertIs(
            run_episode.call_args.kwargs["advisor_policy"],
            select_heuristic_action,
        )

    @patch("experiment.runner.run_prepared_episode")
    def test_custom_condition_requires_and_receives_a_policy(self, run_episode):
        run_episode.return_value = completed_state()
        policy = lambda **_: {"action": "STAY_SILENT"}

        execute_condition(
            episode_record(),
            "CUSTOM_BASELINE",
            advisor_policy=policy,
        )

        self.assertIs(run_episode.call_args.kwargs["advisor_policy"], policy)
        with self.assertRaisesRegex(ValueError, "Unknown built-in policy"):
            execute_condition(episode_record(), "MISSING_POLICY")

    @patch("experiment.runner.run_prepared_episode")
    def test_condition_passes_the_shared_recommender_ledger(self, run_episode):
        run_episode.return_value = completed_state()
        ledger = object()

        execute_condition(
            episode_record(),
            LLM_ADVISOR_POLICY,
            recommender_response_ledger=ledger,
        )

        self.assertIs(
            run_episode.call_args.kwargs["recommender_response_ledger"],
            ledger,
        )

    @patch("experiment.runner.run_prepared_episode")
    def test_lazy_environment_cost_is_shared_not_charged_as_policy_work(
        self,
        run_episode,
    ):
        environment_event = {
            "actor": "R1",
            "task": "initial_recommendation",
            "model": "recommender",
            "status": "OK",
            "source": "RECORD",
            "duration_seconds": 0.0,
            "input_tokens": 1,
            "output_tokens": 1,
            "total_tokens": 2,
            "input_cost_usd": 0.10,
            "output_cost_usd": 0.15,
            "total_cost_usd": 0.25,
        }
        policy_event = {
            "actor": "ADVISOR",
            "task": "selector",
            "model": "advisor",
            "status": "OK",
            "source": "RECORD",
            "duration_seconds": 0.0,
            "input_tokens": 1,
            "output_tokens": 1,
            "total_tokens": 2,
            "input_cost_usd": 0.01,
            "output_cost_usd": 0.02,
            "total_cost_usd": 0.03,
        }

        def state_with_lazy_environment(*, materialized):
            state = completed_state()
            state["shared_lazy_environment_units"] = [{
                "scope": {
                    "episode_id": "dataset-request-1-rep-1",
                    "query_key": "PREFERENCE:pace=fast",
                    "environment_version": "env",
                },
                "usage": usage_snapshot([environment_event], []),
                "materialized": materialized,
                "event_indexes": [0] if materialized else [],
            }]
            return state

        def cold_arm(*_args, **_kwargs):
            current_llm_usage_events().extend([environment_event, policy_event])
            return state_with_lazy_environment(materialized=True)

        def warm_arm(*_args, **_kwargs):
            current_llm_usage_events().append(policy_event)
            return state_with_lazy_environment(materialized=False)

        arms = iter((cold_arm, warm_arm))
        run_episode.side_effect = lambda *args, **kwargs: next(arms)(
            *args, **kwargs,
        )
        cold = execute_condition(episode_record(), LLM_ADVISOR_POLICY)
        warm = execute_condition(episode_record(), LLM_ADVISOR_POLICY)

        self.assertEqual(
            cold["usage"]["condition_execution"]["llm_total_cost_usd"], 0.03,
        )
        self.assertEqual(
            cold["usage"]["shared_lazy_environment"]["llm_total_cost_usd"],
            0.25,
        )
        self.assertEqual(
            cold["usage"]["paid_shared_lazy_environment"]["llm_total_cost_usd"],
            0.25,
        )
        self.assertEqual(
            cold["usage"]["paid_condition_execution"]["llm_total_cost_usd"],
            0.03,
        )
        self.assertEqual(cold["usage"]["actually_paid"]["llm_total_cost_usd"], 0.28)
        self.assertEqual(cold["usage"]["episode_modeled_cost"]["total_cost_usd"], 0.28)
        # Both arms consumed the same frozen Q(feature), so their modeled
        # environmental allocation is identical. Only the cold arm paid for
        # materialization; arm order cannot alter the policy cost.
        self.assertEqual(
            warm["usage"]["condition_execution"]["llm_total_cost_usd"], 0.03,
        )
        self.assertEqual(
            warm["usage"]["shared_lazy_environment"]["llm_total_cost_usd"], 0.25,
        )
        self.assertEqual(
            warm["usage"]["paid_shared_lazy_environment"]["llm_total_cost_usd"],
            0.0,
        )
        self.assertEqual(warm["usage"]["actually_paid"]["llm_total_cost_usd"], 0.03)

    @patch("experiment.runner.run_prepared_episode")
    def test_file_executor_writes_valid_run_and_refuses_overwrite(
        self,
        run_episode,
    ):
        run_episode.return_value = completed_state()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            episode_path = directory / "episode.json"
            output_path = directory / "run.json"
            write_episode(episode_path, episode_record())

            execute_condition_file(
                episode_path,
                output_path,
                LLM_ADVISOR_POLICY,
            )

            self.assertEqual(
                load_run(output_path)["condition"],
                LLM_ADVISOR_POLICY,
            )
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                execute_condition_file(
                    episode_path,
                    output_path,
                    LLM_ADVISOR_POLICY,
                )


if __name__ == "__main__":
    unittest.main()
