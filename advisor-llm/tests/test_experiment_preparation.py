import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from experiment import create_episode, load_episode
from experiment.preparation import (
    EpisodePreparationError,
    prepare_episode,
    replicate_episode,
    write_prepared_episode,
)
from experiment.snapshot import configuration_snapshot, environment_version
from experiment.artifacts import MODEL1_SNAPSHOT_CONTRACT, SCHEMA_VERSION
from advisor.context.books.knowledge import UnresolvedBookIdentityError
from advisor.context.books.errors import EnvironmentContentError
from advisor.context.query_context import (
    QueryContextSemanticError,
    QueryContextTechnicalError,
)
from feature_space import FEATURE_DOMAINS
from config import USER_BEHAVIOR_PARAMETERS
from user import User, user_realization_key


def extracted_book():
    return {
        "book_id": "B01",
        "title": "Prepared Book",
        "author": "Prepared Author",
        "exposures": [{
            "exposure_id": "E01",
            "book_id": "B01",
            "request_id": "Q01",
            "recommender_id": "R1",
            "rank": 1,
            "active": True,
            "seen": False,
            "visible_features": {"pace": "fast"},
            "violated_constraints": [],
        }],
    }


class ExperimentPreparationTests(unittest.TestCase):

    @patch("experiment.preparation.run_recommenders", side_effect=RuntimeError("503"))
    @patch("advisor.context.query_context.create_llm_client")
    def test_late_technical_failure_reuses_the_first_valid_q0(self, client, _recommenders):
        raw = (
            '{"constraints":[{"name":"genre","value":"thriller",'
            '"evidence":"Recommend thrillers"}],"revealed_preferences":[]}'
        )
        create = MagicMock(return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=raw))]
        ))
        client.return_value.chat.completions.create = create

        with tempfile.TemporaryDirectory() as directory:
            for _ in range(2):
                with self.assertRaises(EpisodePreparationError) as raised:
                    prepare_episode(
                        episode_id="dataset-1-rep-1",
                        source={"dataset": "DATASET", "record_id": "record-1"},
                        query="Recommend thrillers.",
                        profile_id="reader-1",
                        historical_books=[],
                        seed=42,
                        replication_id=1,
                        query_cache_dir=directory,
                    )
                self.assertEqual(
                    raised.exception.failure_class, "RETRYABLE_PREPARATION"
                )

        self.assertEqual(create.call_count, 1)

    @patch(
        "experiment.preparation._build_episode",
        side_effect=QueryContextSemanticError("invalid Q0"),
    )
    def test_invalid_q0_is_classified_as_a_terminal_semantic_failure(self, _build):
        with self.assertRaises(EpisodePreparationError) as raised:
            prepare_episode(
                episode_id="dataset-1-rep-1",
                source={"dataset": "DATASET", "record_id": "record-1"},
                query="Recommend a book.",
                profile_id="reader-1",
                historical_books=[],
                seed=42,
                replication_id=1,
            )

        self.assertEqual(raised.exception.failure_class, "SEMANTIC_Q0")
        self.assertTrue(raised.exception.terminal)

    @patch(
        "experiment.preparation._build_episode",
        side_effect=QueryContextTechnicalError("truncated structured output"),
    )
    def test_incomplete_structured_output_is_a_retryable_preparation_failure(self, _build):
        with self.assertRaises(EpisodePreparationError) as raised:
            prepare_episode(
                episode_id="dataset-1-rep-1",
                source={"dataset": "DATASET", "record_id": "record-1"},
                query="Recommend a book.",
                profile_id="reader-1",
                historical_books=[],
                seed=42,
                replication_id=1,
            )

        self.assertEqual(raised.exception.failure_class, "RETRYABLE_PREPARATION")
        self.assertFalse(raised.exception.terminal)

    @patch("experiment.preparation.profile_recommended_books")
    @patch("experiment.preparation.extract_recommendation_batch")
    @patch("experiment.preparation.run_recommenders")
    @patch(
        "experiment.preparation.extract_query_context",
        return_value={
            "constraints": {},
            "constraint_evidence": {},
            "revealed_preferences": {},
        },
    )
    def test_invalid_q0_content_becomes_a_frozen_empty_environment(
        self,
        _context,
        run_recommenders,
        extract_batch,
        profile_books,
    ):
        run_recommenders.return_value = [{
            "recommender_id": "R1",
            "model": "provider/r1",
            "response": "Malformed recommendation.",
        }]
        extract_batch.side_effect = EnvironmentContentError(
            "invalid extraction", stage="extraction"
        )

        episode, _ = prepare_episode(
            episode_id="dataset-1-rep-1",
            source={
                "dataset": "DATASET",
                "record_id": "record-1",
                "author_id": "reader-1",
                "request_date": None,
            },
            query="Recommend a book.",
            profile_id="reader-1",
            historical_books=[],
            seed=42,
            replication_id=1,
            code_revision="abc123",
        )

        self.assertEqual(episode["initial_environment"]["books"], [])
        self.assertEqual(
            episode["initial_environment"]["environment_content_failure"],
            {
                "reason": "ENVIRONMENT_CONTENT_UNUSABLE",
                "stage": "extraction",
                "message": "invalid extraction",
            },
        )
        self.assertEqual(
            episode["initial_environment"]["recommender_outputs"][0]["outcome"],
            "DECLINED",
        )
        profile_books.assert_not_called()

    @patch("experiment.preparation.profile_recommended_books", return_value=[])
    @patch(
        "experiment.preparation.extract_recommendation_batch",
        return_value={"books": [extracted_book()]},
    )
    @patch("experiment.preparation.run_recommenders", return_value=[{
        "recommender_id": "R1", "model": "provider/r1", "response": "Book.",
    }])
    @patch(
        "experiment.preparation.extract_query_context",
        return_value={
            "constraints": {}, "constraint_evidence": {}, "revealed_preferences": {},
        },
    )
    def test_all_book_content_failures_are_recorded_as_empty_environment(
        self, _context, _recommenders, _batch, profile_books,
    ):
        unresolved = [{
            "book_id": "B01", "title": "Prepared Book", "author": "Prepared Author",
            "stage": "knowledge", "reason": "invalid knowledge",
        }]

        def profile_side_effect(*_args, **kwargs):
            kwargs["unresolved_books"].extend(unresolved)
            return []

        profile_books.side_effect = profile_side_effect
        episode, _ = prepare_episode(
            episode_id="dataset-1-rep-1",
            source={"dataset": "DATASET", "record_id": "record-1", "author_id": "reader-1", "request_date": None},
            query="Recommend a book.", profile_id="reader-1", historical_books=[],
            seed=42, replication_id=1, code_revision="abc123",
        )

        self.assertEqual(episode["initial_environment"]["books"], [])
        self.assertEqual(episode["initial_environment"]["unresolved_books"], unresolved)
        self.assertEqual(episode["initial_environment"]["environment_content_failure"], {
            "reason": "ENVIRONMENT_CONTENT_UNUSABLE",
            "stage": "book_enrichment",
            "message": "No extracted Book could be enriched.",
        })

    @patch("experiment.preparation.profile_recommended_books", return_value=[])
    @patch(
        "experiment.preparation.extract_recommendation_batch",
        return_value={"books": []},
    )
    @patch("experiment.preparation.run_recommenders", return_value=[])
    @patch("experiment.preparation.extract_query_context")
    @patch("experiment.preparation.environment_version")
    def test_environment_version_is_frozen_before_q0(
        self,
        environment,
        extract_context,
        _recommenders,
        _batch,
        _profile_books,
    ):
        order = []
        frozen = environment_version()
        environment.side_effect = lambda **_kwargs: (
            order.append("environment") or frozen
        )
        extract_context.side_effect = lambda *_args, **_kwargs: (
            order.append("query_context") or {
                "constraints": {},
                "constraint_evidence": {},
                "revealed_preferences": {},
            }
        )

        episode, _ = prepare_episode(
            episode_id="dataset-1-rep-1",
            source={
                "dataset": "DATASET",
                "record_id": "record-1",
                "author_id": "reader-1",
                "request_date": None,
            },
            query="Recommend a book.",
            profile_id="reader-1",
            historical_books=[],
            seed=42,
            replication_id=1,
            code_revision="abc123",
        )

        self.assertEqual(order[:2], ["environment", "query_context"])
        self.assertEqual(
            episode["configuration"]["environment_version"]["sha256"],
            frozen["sha256"],
        )

    @patch("experiment.preparation.profile_recommended_books", return_value=[])
    @patch("experiment.preparation.extract_recommendation_batch")
    @patch("experiment.preparation.run_recommenders")
    @patch("experiment.preparation.extract_query_context")
    def test_excludes_empty_recommender_response_from_preparation(
        self,
        extract_context,
        run_recommenders,
        extract_batch,
        _profile_books,
    ):
        extract_context.return_value = {
            "constraints": {},
            "constraint_evidence": {},
            "revealed_preferences": {},
        }
        run_recommenders.return_value = [
            {"recommender_id": "R1", "model": "provider/r1", "response": "Book."},
            {"recommender_id": "R2", "model": "provider/r2", "response": ""},
        ]
        extract_batch.return_value = {"books": []}

        episode, _ = prepare_episode(
            episode_id="dataset-1-rep-1",
            source={"dataset": "DATASET", "record_id": "record-1", "author_id": "reader-1", "request_date": None},
            query="Recommend a book.",
            profile_id="reader-1",
            historical_books=[],
            seed=42,
            replication_id=1,
            code_revision="abc123",
        )

        extract_batch.assert_called_once()
        self.assertEqual(
            extract_batch.call_args.args[0],
            [{"recommender_id": "R1", "model": "provider/r1", "response": "Book."}],
        )
        self.assertEqual(
            episode["initial_environment"]["unavailable_recommender_outputs"],
            [{
                "recommender_id": "R2",
                "model": "provider/r2",
                "reason": "EMPTY_VISIBLE_RESPONSE",
                "outcome": "UNAVAILABLE",
            }],
        )
        self.assertEqual(
            episode["initial_environment"]["recommender_outputs"][0]["outcome"],
            "DECLINED",
        )

    @patch("experiment.preparation.profile_recommended_books", return_value=[])
    @patch(
        "experiment.preparation.extract_recommendation_batch",
        return_value={"books": []},
    )
    @patch("experiment.preparation.run_recommenders", return_value=[])
    @patch(
        "experiment.preparation.extract_query_context",
        return_value={
            "constraints": {},
            "constraint_evidence": {},
            "revealed_preferences": {},
        },
    )
    @patch("experiment.preparation.enrich_book")
    def test_profiles_linked_history_before_initializing_the_user(
        self,
        enrich_book,
        _context,
        _recommenders,
        _batch,
        _books,
    ):
        enriched = {
            "book_id": "H01",
            "title": "Historical Book",
            "author": "Historical Author",
            "features": {feature: values[0] for feature, values in FEATURE_DOMAINS.items()},
        }
        enrich_book.return_value = (enriched, False)

        episode, _ = prepare_episode(
            episode_id="dataset-1-rep-1",
            source={
                "dataset": "DATASET",
                "record_id": "record-1",
                "author_id": "reader-1",
                "request_date": None,
            },
            query="Recommend a book.",
            profile_id="reader-1",
            historical_books=[],
            profile_history_books=[
                {
                    "book_id": "H01",
                    "title": "Historical Book",
                    "author": "Historical Author",
                }
            ],
            seed=42,
            replication_id=1,
            code_revision="abc123",
        )

        self.assertEqual(episode["user"]["eligible_prior_history"], [enriched])
        enrich_book.assert_called_once()

    @patch("experiment.preparation.profile_recommended_books", return_value=[])
    @patch(
        "experiment.preparation.extract_recommendation_batch",
        return_value={"books": []},
    )
    @patch("experiment.preparation.run_recommenders", return_value=[])
    @patch(
        "experiment.preparation.extract_query_context",
        return_value={
            "constraints": {},
            "constraint_evidence": {},
            "revealed_preferences": {},
        },
    )
    @patch("experiment.preparation.enrich_book")
    def test_excludes_only_an_unresolved_profile_history_book(
        self,
        enrich_book,
        _context,
        _recommenders,
        _batch,
        _books,
    ):
        valid_history = {
            "book_id": "H01",
            "title": "Known Book",
            "author": "Known Author",
            "features": {
                feature: values[0]
                for feature, values in FEATURE_DOMAINS.items()
            },
        }

        def enrich(history_book, **_kwargs):
            if history_book["book_id"] == "H02":
                raise UnresolvedBookIdentityError("identity unavailable")
            return valid_history, False

        enrich_book.side_effect = enrich
        episode, _ = prepare_episode(
            episode_id="dataset-1-rep-1",
            source={
                "dataset": "DATASET",
                "record_id": "record-1",
                "author_id": "reader-1",
                "request_date": None,
            },
            query="Recommend a book.",
            profile_id="reader-1",
            historical_books=[],
            profile_history_books=[
                {"book_id": "H01", "title": "Known Book", "author": "Known Author"},
                {"book_id": "H02", "title": "Unknown Book", "author": "Unknown Author"},
            ],
            seed=42,
            replication_id=1,
            code_revision="abc123",
        )

        self.assertEqual(episode["user"]["eligible_prior_history"], [valid_history])
        self.assertEqual(
            episode["initial_environment"]["excluded_profile_history_books"],
            [{
                "book_id": "H02",
                "title": "Unknown Book",
                "author": "Unknown Author",
                "reason": "identity unavailable",
            }],
        )

    @patch("experiment.preparation.profile_recommended_books")
    @patch("experiment.preparation.extract_recommendation_batch")
    @patch("experiment.preparation.run_recommenders")
    @patch("experiment.preparation.extract_query_context")
    def test_prepares_one_frozen_episode_from_one_input(
        self,
        extract_context,
        run_recommenders,
        extract_batch,
        profile_books,
    ):
        extract_context.return_value = {
            "constraints": {"genre": "fantasy"},
            "constraint_evidence": {"genre": "fantasy"},
            "revealed_preferences": {"pace": ["fast"]},
        }
        run_recommenders.return_value = [{
            "recommender_id": "R1",
            "model": "provider/r1",
            "response": "Prepared Book by Prepared Author.",
        }]
        extract_batch.return_value = {
            "books": [extracted_book()],
        }
        profile_books.return_value = [extracted_book()]

        episode, usage = prepare_episode(
            episode_id="dataset-1-rep-1",
            source={
                "dataset": "DATASET",
                "record_id": "record-1",
                "author_id": "reader-1",
                "request_date": None,
            },
            query="Recommend a fast fantasy book.",
            profile_id="reader-1",
            historical_books=[],
            seed=42,
            replication_id=1,
            code_revision="abc123",
        )

        self.assertEqual(episode["request"]["constraints"], {"genre": "fantasy"})
        self.assertEqual(
            episode["request"]["constraint_evidence"], {"genre": "fantasy"}
        )
        self.assertEqual(
            episode["request"]["initially_revealed_preferences"],
            {"pace": ["fast"]},
        )
        self.assertEqual(
            episode["request"]["initially_incorporated_preferences"],
            {"pace": ["fast"]},
        )
        self.assertEqual(
            episode["user"]["preference_generation"]["model"],
            "INDEPENDENT_CONDITIONAL_CATEGORICAL",
        )
        self.assertEqual(
            episode["initial_environment"]["exposures"][0]["exposure_id"],
            "E01",
        )
        self.assertEqual(
            episode["configuration"]["models"]["RECOMMENDERS"],
            ["provider/r1"],
        )
        self.assertNotIn("ADVISOR", episode["configuration"]["models"])
        self.assertEqual(episode["configuration"]["code_revision"], "abc123")
        environment_components = episode["configuration"][
            "environment_version"
        ]["components"]
        self.assertNotIn("selector", environment_components["canonical_task_options"])
        self.assertIn("structured_output", episode["configuration"]["parameters"])
        self.assertEqual(
            episode["configuration"]["parameters"]["llm_provider"]["name"],
            "openrouter",
        )
        self.assertEqual(usage["llm_call_count"], 0)
        extract_context.assert_called_once()
        run_recommenders.assert_called_once_with(
            "Recommend a fast fantasy book.",
            models=None,
        )

    def test_replication_reuses_environment_and_resamples_only_the_user(self):
        user = User(
            user_id="reader-1",
            seed=42,
            user_realization_key=user_realization_key(
                profile_id="reader-1",
                source={
                    "dataset": "DATASET",
                    "record_id": "record-1",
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
                eligible_prior_history=[],
                seed=42,
            ),
        )
        user.start_session()
        frozen = create_episode(
            episode_id="dataset-1-rep-1",
            source={
                "dataset": "DATASET",
                "record_id": "record-1",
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
                "latent_preferences": user.initial_latent_preferences,
                "preference_initialization": user.preference_initialization,
                "preference_generation": user.preference_generation,
                "choice_acceptance_k": user.choice_acceptance_k,
            },
            initial_environment={
                "recommender_outputs": [],
                "books": [],
                "exposures": [],
            },
            configuration=configuration_snapshot({}, code_revision="abc123"),
        )

        replicated = replicate_episode(
            frozen,
            episode_id="dataset-1-rep-2",
            seed=43,
            replication_id=2,
        )

        self.assertEqual(replicated["request"], frozen["request"])
        self.assertEqual(
            replicated["initial_environment"],
            frozen["initial_environment"],
        )
        self.assertEqual(replicated["replication"], {"replication_id": 2, "seed": 43})
        self.assertNotEqual(
            replicated["user"]["user_realization_key"],
            frozen["user"]["user_realization_key"],
        )
        self.assertNotIn("choice_acceptance_quantile", replicated["user"])
        self.assertTrue(all(
            record["seed"] == 43
            for record in replicated["user"]["preference_initialization"].values()
        ))
        self.assertTrue(all(
            record["seed"] == 42
            for record in frozen["user"]["preference_initialization"].values()
        ))
        self.assertEqual(
            replicated["user"]["choice_acceptance_k"],
            User(
                user_id="reader-1",
                seed=43,
                user_realization_key=replicated["user"][
                    "user_realization_key"
                ],
            ).choice_acceptance_k,
        )

        paired = replicate_episode(
            frozen,
            episode_id="dataset-1-rep-1-paired",
            seed=42,
            replication_id=1,
        )
        self.assertEqual(
            paired["user"]["user_realization_key"],
            frozen["user"]["user_realization_key"],
        )
        self.assertEqual(
            paired["user"]["latent_preferences"],
            frozen["user"]["latent_preferences"],
        )
        self.assertEqual(
            paired["user"]["choice_acceptance_k"],
            frozen["user"]["choice_acceptance_k"],
        )

    @patch("experiment.preparation.profile_recommended_books", return_value=[])
    @patch(
        "experiment.preparation.extract_recommendation_batch",
        return_value={"books": []},
    )
    @patch(
        "experiment.preparation.run_recommenders",
        return_value=[],
    )
    @patch(
        "experiment.preparation.extract_query_context",
        return_value={
            "constraints": {},
            "constraint_evidence": {},
            "revealed_preferences": {},
        },
    )
    def test_explicit_advisor_model_is_frozen_for_later_reformulations(
        self,
        _context,
        _recommenders,
        _batch,
        _books,
    ):
        episode, _ = prepare_episode(
            episode_id="dataset-1-rep-1",
            source={
                "dataset": "DATASET",
                "record_id": "record-1",
                "author_id": "reader-1",
                "request_date": None,
            },
            query="Recommend a book.",
            profile_id="reader-1",
            historical_books=[],
            seed=42,
            replication_id=1,
            advisor_model="provider/advisor",
            code_revision="abc123",
        )

        self.assertEqual(
            episode["configuration"]["models"]["ADVISOR"],
            "provider/advisor",
        )

    def test_writes_episode_with_preparation_usage_inside_the_episode(self):
        prepared_user = User(user_id="reader", seed=42)
        prepared_user.start_session()
        episode = {
            "schema_version": SCHEMA_VERSION,
            "episode_id": "example",
            "source": {
                "dataset": "DATASET",
                "record_id": "record",
                "author_id": "reader",
                "request_date": None,
            },
            "request": {
                "query": "Recommend a book.",
                "recipient": "SELF",
                "constraints": {},
                "constraint_evidence": {},
                "initially_revealed_preferences": {},
                "initially_incorporated_preferences": {},
            },
            "replication": {"replication_id": 1, "seed": 42},
            "user": {
                "profile_id": "reader",
                "eligible_prior_history": [],
                "latent_preferences": prepared_user.latent_preferences,
                "preference_initialization": (
                    prepared_user.preference_initialization
                ),
                "preference_generation": prepared_user.preference_generation,
                "choice_acceptance_k": (
                    prepared_user.choice_acceptance_k
                ),
                "attention_budget_quantile": {
                    "numerator": prepared_user.attention_budget_quantile.numerator,
                    "denominator": prepared_user.attention_budget_quantile.denominator,
                },
                "attention_budget": prepared_user.attention_budget,
                "attention_stratum": prepared_user.attention_stratum,
            },
            "initial_environment": {
                "recommender_outputs": [],
                "books": [],
                "exposures": [],
            },
            "configuration": {
                "simulation_contract": MODEL1_SNAPSHOT_CONTRACT,
                "models": {},
                "parameters": {"user_behavior": USER_BEHAVIOR_PARAMETERS},
                "code_revision": "abc123",
                "prompts": {
                    "selector": {
                        "sha256": sha256(b"Selector prompt.").hexdigest(),
                        "text": "Selector prompt.",
                    },
                },
                "working_tree_sha256": None,
                "source_sha256": "abc123",
                "environment_version": environment_version(),
            },
        }
        episode["user"]["user_realization_key"] = user_realization_key(
            profile_id=episode["user"]["profile_id"],
            source=episode["source"],
            request=episode["request"],
            eligible_prior_history=episode["user"]["eligible_prior_history"],
            seed=episode["replication"]["seed"],
        )
        usage = {"llm_call_count": 0, "llm_cost_usd": 0.0}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"

            output_path = write_prepared_episode(path, episode, usage)
            loaded = load_episode(path)

            self.assertEqual(output_path, path)
            self.assertEqual(loaded["episode_id"], "example")
            self.assertEqual(loaded["preparation_usage"], usage)
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                write_prepared_episode(path, episode, usage)


if __name__ == "__main__":
    unittest.main()
