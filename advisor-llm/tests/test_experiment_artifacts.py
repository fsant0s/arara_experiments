import json
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from experiment import (
    create_episode,
    create_run,
    load_episode,
    load_run,
    write_episode,
    write_run,
)
from feature_space import FEATURE_DOMAINS
from config import USER_BEHAVIOR_PARAMETERS
from experiment.snapshot import (
    advisor_policy_snapshot,
    configuration_snapshot,
    environment_version,
)
from experiment.artifacts import MODEL1_SNAPSHOT_CONTRACT, SCHEMA_VERSION


def episode_sections():
    latent_preferences = {
        feature: ("fast" if feature == "pace" else values[0])
        for feature, values in FEATURE_DOMAINS.items()
    }
    preference_initialization = {
        feature: {
            "probabilities": (
                {"fast": 1.0}
                if feature == "pace"
                else {value: 1 / len(values) for value in values}
            ),
        }
        for feature, values in FEATURE_DOMAINS.items()
    }
    return {
        "episode_id": "dataset-request-1-rep-1",
        "source": {
            "dataset": "DATASET",
            "record_id": "post-1",
            "author_id": "author-1",
            "request_date": "2026-01-01",
        },
        "request": {
            "query": "Recommend a fast fantasy book.",
            "recipient": "SELF",
            "constraints": {},
            "constraint_evidence": {},
            "initially_revealed_preferences": {"pace": ["fast"]},
            "initially_incorporated_preferences": {"pace": ["fast"]},
        },
        "replication": {"replication_id": 1, "seed": 42},
        "user": {
            "profile_id": "author-1",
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
        "initial_environment": {
            "recommender_outputs": [],
            "books": [],
            "exposures": [],
        },
        "configuration": {
            "simulation_contract": MODEL1_SNAPSHOT_CONTRACT,
            "models": {"R1": "provider/model"},
            "parameters": {"user_behavior": USER_BEHAVIOR_PARAMETERS},
            "code_revision": "abc123",
            "environment_version": environment_version(),
        },
    }


class ExperimentArtifactTests(unittest.TestCase):
    def test_episode_rejects_a_tampered_user_realization_key(self):
        sections = episode_sections()
        sections["user"]["user_realization_key"] = "not-the-frozen-key"

        with self.assertRaisesRegex(ValueError, "does not match the frozen"):
            create_episode(**sections)

    def test_q0_without_candidates_is_a_valid_episode(self):
        episode = create_episode(**episode_sections())

        self.assertEqual(episode["initial_environment"]["books"], [])
        self.assertEqual(episode["initial_environment"]["exposures"], [])
        self.assertEqual(episode["initial_environment"]["recommender_outputs"], [])

    def test_episode_round_trip_is_independent_of_input_mutation(self):
        sections = episode_sections()
        episode = create_episode(**sections)
        sections["request"]["query"] = "Changed after creation"

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"
            write_episode(path, episode)
            loaded = load_episode(path)

        self.assertEqual(loaded, episode)
        self.assertEqual(
            loaded["request"]["query"],
            "Recommend a fast fantasy book.",
        )

    def test_episode_rejects_an_incomplete_initial_environment(self):
        sections = episode_sections()
        sections["initial_environment"].pop("exposures")

        with self.assertRaisesRegex(
            ValueError,
            "initial_environment is missing fields.*exposures",
        ):
            create_episode(**sections)

    def test_episode_rejects_preference_distribution_outside_query_support(self):
        sections = episode_sections()
        sections["user"]["preference_initialization"]["pace"] = {
            "probabilities": {"slow": 0.5, "fast": 0.5},
        }

        with self.assertRaisesRegex(
            ValueError,
            "probability distribution over canonical values",
        ):
            create_episode(**sections)

    def test_episode_rejects_initial_preferences_not_incorporated_in_query(self):
        sections = episode_sections()
        sections["request"]["initially_incorporated_preferences"] = {}

        with self.assertRaisesRegex(ValueError, "must match"):
            create_episode(**sections)

    def test_episode_rejects_latent_value_outside_frozen_distribution(self):
        sections = episode_sections()
        sections["user"]["latent_preferences"]["pace"] = "slow"

        with self.assertRaisesRegex(
            ValueError,
            "must belong to the frozen preference distribution",
        ):
            create_episode(**sections)

    def test_episode_rejects_invalid_choice_acceptance_k(self):
        sections = episode_sections()
        sections["user"]["choice_acceptance_k"] = 13

        with self.assertRaisesRegex(ValueError, "choice_acceptance_k"):
            create_episode(**sections)

    def test_episode_rejects_a_prompt_with_an_incorrect_hash(self):
        sections = episode_sections()
        sections["configuration"]["prompts"] = {
            "selector": {
                "sha256": sha256(b"different prompt").hexdigest(),
                "text": "Selector prompt.",
            },
        }

        with self.assertRaisesRegex(ValueError, "sha256 does not match text"):
            create_episode(**sections)

    def test_episode_rejects_an_environment_version_with_an_incorrect_hash(self):
        sections = episode_sections()
        sections["configuration"]["environment_version"]["sha256"] = "wrong"

        with self.assertRaisesRegex(
            ValueError,
            "environment_version.sha256 does not match components",
        ):
            create_episode(**sections)

    def test_episode_requires_frozen_user_behavior_parameters(self):
        sections = episode_sections()
        sections["configuration"]["parameters"] = {}

        with self.assertRaisesRegex(ValueError, "missing user_behavior"):
            create_episode(**sections)

    def test_snapshot_freezes_separate_horizon_and_abandonment_reference(self):
        snapshot = configuration_snapshot({"R1": "provider/model"})
        behavior = snapshot["parameters"]["user_behavior"]

        self.assertEqual(behavior["episode_horizon_steps"], 45)
        self.assertEqual(behavior["abandonment_reference_steps"], 70)
        self.assertEqual(set(behavior), set(USER_BEHAVIOR_PARAMETERS))

    def test_snapshot_has_a_hashed_environment_contract(self):
        snapshot = configuration_snapshot({"R1": "provider/model"})
        environment = snapshot["environment_version"]

        self.assertEqual(len(environment["sha256"]), 64)
        self.assertIn("feature_domains", environment["components"])
        self.assertIn("canonical_task_options", environment["components"])
        self.assertIn("bibliographic_lookup", environment["components"])
        self.assertIn("extraction", environment["components"])
        self.assertIn("canonical_profile", environment["components"])
        self.assertIn("constraints", environment["components"])
        self.assertNotIn(
            "selector", environment["components"]["canonical_task_options"],
        )

    def test_policy_snapshot_is_separate_and_freezes_all_a2_roles(self):
        snapshot = configuration_snapshot(
            {"ADVISOR": "provider/model"},
            policy="LLM_ADVISOR_POLICY",
        )
        policy = snapshot["policy_configuration"]

        self.assertEqual(policy, advisor_policy_snapshot("provider/model"))
        self.assertEqual(
            set(policy["roles"]),
            {
                "planner",
                "guide_specialist",
                "item_detail_common_rule",
            },
        )
        for role in policy["roles"].values():
            self.assertEqual(len(role["prompt"]["sha256"]), 64)
            self.assertEqual(len(role["schema"]["sha256"]), 64)

    def test_policy_snapshot_can_record_a_planner_and_guide_model_override(self):
        task_models = {
            "selector": "openai/gpt-5.4",
            "guide_specialist": "openai/gpt-5.4",
        }
        snapshot = configuration_snapshot(
            {"ADVISOR": "provider/episode-model"},
            policy="LLM_ADVISOR_POLICY",
            advisor_policy_task_models=task_models,
        )

        self.assertEqual(
            snapshot["parameters"]["advisor_policy_task_models"], task_models,
        )
        options = snapshot["policy_configuration"]["options"]
        self.assertEqual(options["planner"]["model"], "openai/gpt-5.4")
        self.assertEqual(
            options["guide_specialist"]["model"], "openai/gpt-5.4",
        )

    def test_run_round_trip_keeps_cost_categories_separate(self):
        run = create_run(
            episode_id="dataset-request-1-rep-1",
            condition="LLM_ADVISOR_POLICY",
            events=[{
                "event_id": 1,
                "type": "SESSION_STARTED",
                "request_id": None,
                "user_step": 0,
                "data": {},
            }],
            terminal_status="CHOSEN",
            final_state={"chosen_book_ids": ["B01"]},
            usage={
                "shared_preparation": {"cost_usd": 0.01},
                "condition_execution": {"cost_usd": 0.02},
                "actually_paid": {"cost_usd": 0.03},
            },
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            write_run(path, run)
            loaded = load_run(path)

        self.assertEqual(loaded, run)
        self.assertEqual(
            loaded["usage"]["shared_preparation"]["cost_usd"],
            0.01,
        )
        self.assertEqual(
            loaded["usage"]["condition_execution"]["cost_usd"],
            0.02,
        )

    def test_load_rejects_a_different_schema_version(self):
        episode = create_episode(**episode_sections())
        episode["schema_version"] = 1

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"
            path.write_text(json.dumps(episode), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError,
                "Episode snapshot predates Model 1.*schema_version=1",
            ):
                load_episode(path)

    def test_snapshot_declares_the_model1_contract(self):
        snapshot = configuration_snapshot({"R1": "provider/model"})
        self.assertEqual(
            snapshot["simulation_contract"],
            MODEL1_SNAPSHOT_CONTRACT,
        )
        self.assertEqual(SCHEMA_VERSION, 2)

    def test_episode_rejects_configuration_without_model1_contract(self):
        sections = episode_sections()
        sections["configuration"].pop("simulation_contract")
        with self.assertRaisesRegex(ValueError, "simulation_contract"):
            create_episode(**sections)

    def test_run_rejects_nonsequential_event_ids(self):
        with self.assertRaisesRegex(
            ValueError,
            "event_id values must be sequential",
        ):
            create_run(
                episode_id="dataset-request-1-rep-1",
                condition="UNIFORM_ACTION_POLICY",
                events=[{
                    "event_id": 2,
                    "type": "SESSION_STARTED",
                    "request_id": None,
                    "user_step": 0,
                    "data": {},
                }],
                terminal_status="ABANDONED",
                final_state={},
                usage={
                    "shared_preparation": {},
                    "condition_execution": {},
                    "actually_paid": {},
                },
            )


if __name__ == "__main__":
    unittest.main()
