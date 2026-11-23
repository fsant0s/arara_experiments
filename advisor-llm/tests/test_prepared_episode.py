import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from experiment import create_episode
from experiment.snapshot import environment_version
from experiment.artifacts import MODEL1_SNAPSHOT_CONTRACT
from config import USER_BEHAVIOR_PARAMETERS
from feature_space import FEATURE_DOMAINS
from session import run_prepared_episode
from user import PREFERENCE_GENERATION


def prepared_episode():
    latent = {
        feature: values[0]
        for feature, values in FEATURE_DOMAINS.items()
    }
    exposure = {
        "exposure_id": "E01",
        "book_id": "B01",
        "recommender_id": "R1",
        "request_id": "Q01",
        "rank": 1,
        "active": True,
        "seen": False,
        "visible_features": {"pace": latent["pace"]},
    }
    book = {
        "book_id": "B01",
        "title": "Prepared Book",
        "author": "Prepared Author",
        "features": latent,
        "exposures": [dict(exposure)],
    }
    initialization = {
        feature: {
            "feature": feature,
            "source": "PREPARED",
            "allowed_values": (
                ["slow"] if feature == "pace" else list(values)
            ),
            "historical_books": [],
            "counts": {value: 0 for value in values},
            "probabilities": (
                {"slow": 1.0}
                if feature == "pace"
                else {value: 1 / len(values) for value in values}
            ),
            "sampled_value": latent[feature],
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
            "query": "Recommend a slow book.",
            "recipient": "SELF",
            "constraints": {},
            "constraint_evidence": {},
            "initially_revealed_preferences": {"pace": ["slow"]},
            "initially_incorporated_preferences": {"pace": ["slow"]},
        },
        replication={"replication_id": 1, "seed": 42},
        user={
            "profile_id": "reader-1",
            "eligible_prior_history": [],
            "latent_preferences": latent,
            "preference_initialization": initialization,
            "preference_generation": PREFERENCE_GENERATION,
            "choice_acceptance_k": 6,
        },
        initial_environment={
            "recommender_outputs": [{
                "recommender_id": "R1",
                "model": "provider/model",
                "response": "Prepared Book by Prepared Author.",
            }],
            "books": [book],
            "exposures": [exposure],
        },
        configuration={
            "simulation_contract": MODEL1_SNAPSHOT_CONTRACT,
            "models": {"USER": "provider/user-model"},
            "parameters": {"user_behavior": USER_BEHAVIOR_PARAMETERS},
            "code_revision": "abc123",
            "environment_version": environment_version(),
        },
    )


class PreparedEpisodeTests(unittest.TestCase):
    @patch("session.run_advisor_decision")
    def test_legacy_empty_recommender_response_is_not_visible_or_used(
        self,
        advisor_decision,
    ):
        episode = prepared_episode()
        episode["initial_environment"]["recommender_outputs"].append(
            {"recommender_id": "R2", "model": "provider/r2", "response": ""}
        )

        def finish(state, **_):
            state["status"] = "ABANDONED"
            state["initiative"] = "NONE"
            return state

        advisor_decision.side_effect = finish
        trace = []
        state = run_prepared_episode(
            episode,
            print_fn=lambda _: None,
            trace_fn=lambda *event: trace.append(event),
        )

        self.assertNotIn(("R2", "USER", ""), trace)
        self.assertEqual(
            state["unavailable_recommender_outputs"],
            [{
                "recommender_id": "R2",
                "model": "provider/r2",
                "reason": "EMPTY_VISIBLE_RESPONSE",
                "outcome": "UNAVAILABLE",
            }],
        )
        self.assertTrue(any(
            event["type"] == "RECOMMENDER_RESPONSE_UNAVAILABLE"
            for event in state["evaluation_events"]
        ))

    @patch("session.run_advisor_decision")
    def test_uses_behavior_parameters_frozen_in_the_episode(
        self,
        advisor_decision,
    ):
        episode = prepared_episode()
        behavior = dict(USER_BEHAVIOR_PARAMETERS)
        behavior["episode_horizon_steps"] = 45
        behavior["abandonment_reference_steps"] = 70
        episode["configuration"]["parameters"]["user_behavior"] = behavior
        observed = {}

        def finish(state, **_):
            observed["search_willingness"] = state["search_willingness"]
            observed["behavior"] = state["behavior_parameters"]
            state["status"] = "CHOSEN"
            state["initiative"] = "NONE"
            return state

        advisor_decision.side_effect = finish

        run_prepared_episode(episode, advisor_policy=lambda *_: "STAY_SILENT")

        self.assertEqual(observed["search_willingness"], 1.0)
        self.assertEqual(observed["behavior"], behavior)

    @patch("experiment.preparation.extract_query_context")
    @patch("session.run_recommender_round")
    @patch("session.run_advisor_decision")
    def test_starts_from_frozen_environment_without_repeating_preparation(
        self,
        advisor_decision,
        recommender_round,
        extract_query_context,
    ):
        episode = prepared_episode()
        observed = {}

        def finish(state, user, **_):
            observed["state"] = state
            observed["user"] = user
            state["status"] = "CHOSEN"
            state["initiative"] = "NONE"
            return state

        advisor_decision.side_effect = finish
        trace = []

        state = run_prepared_episode(
            episode,
            print_fn=lambda _: None,
            trace_fn=lambda sender, recipient, message: trace.append(
                (sender, recipient, message)
            ),
        )

        extract_query_context.assert_not_called()
        recommender_round.assert_not_called()
        self.assertEqual(state["status"], "CHOSEN")
        self.assertEqual(observed["state"]["recommender_round"], 1)
        self.assertEqual(observed["state"]["books"][0]["book_id"], "B01")
        self.assertIs(
            observed["state"]["books"][0]["exposures"][0],
            observed["state"]["exposures"][0],
        )
        self.assertEqual(observed["user"].user_id, "reader-1")
        self.assertEqual(
            observed["user"].latent_preferences,
            episode["user"]["latent_preferences"],
        )
        self.assertEqual(
            observed["user"].preference_initialization,
            episode["user"]["preference_initialization"],
        )
        self.assertEqual(
            observed["user"].choice_acceptance_k,
            episode["user"]["choice_acceptance_k"],
        )
        self.assertEqual(trace[0], (
            "USER",
            "RECOMMENDERS",
            "Recommend a slow book.",
        ))
        self.assertEqual(trace[1][0:2], ("R1", "USER"))
        self.assertEqual(trace[2], (
            "RECOMMENDERS",
            "ADVISOR",
            "1 responses",
        ))

    @patch("session.run_user_decisions")
    @patch("session.run_advisor_decision")
    def test_disabled_advisor_uses_the_same_loop_without_advisor_decisions(
        self,
        advisor_decision,
        user_decisions,
    ):
        def abandon(state, user, **kwargs):
            self.assertFalse(kwargs["advisor_enabled"])
            state["status"] = "ABANDONED"
            state["initiative"] = "NONE"
            return state

        user_decisions.side_effect = abandon

        state = run_prepared_episode(
            prepared_episode(),
            advisor_policy=None,
            print_fn=lambda _: None,
        )

        advisor_decision.assert_not_called()
        user_decisions.assert_called_once()
        self.assertEqual(state["status"], "ABANDONED")


if __name__ == "__main__":
    unittest.main()
