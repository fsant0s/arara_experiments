import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from requests import HTTPError


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from recommenders import (
    classify_recommender_outputs,
    partition_recommender_outputs,
    run_recommenders,
)
from completion import (
    capture_cache_usage,
    capture_llm_usage,
    llm_response_scope,
    paid_usage,
    use_llm_response_store,
    usage_snapshot,
)
from experiment.recommender_ledger import RecommenderResponseLedger


class RecommenderTests(unittest.TestCase):
    @patch("recommenders.create_llm_client")
    @patch("recommenders._complete_recommender")
    def test_frozen_openrouter_models_run_as_the_same_litellm_recommenders(
        self, complete, _client,
    ):
        from config import RECOMMENDER_LLMS, configure_llm_provider, current_llm_provider
        complete.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
        )
        frozen = [item["models"]["openrouter"] for item in RECOMMENDER_LLMS]
        previous = current_llm_provider()
        try:
            configure_llm_provider("litellm")
            outputs = run_recommenders("Recommend a book.", models=frozen)
        finally:
            configure_llm_provider(previous)
        self.assertEqual(
            [call.kwargs["model"] for call in complete.call_args_list],
            [item["models"]["litellm"] for item in RECOMMENDER_LLMS],
        )
        self.assertEqual(
            [output["model"] for output in outputs],
            [item["models"]["litellm"] for item in RECOMMENDER_LLMS],
        )

    @patch("recommenders.create_llm_client")
    @patch("recommenders._complete_recommender")
    def test_unknown_model_name_is_not_translated(self, complete, _client):
        complete.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
        )
        run_recommenders("Recommend a book.", models=["example/model"])
        self.assertEqual(complete.call_args.kwargs["model"], "example/model")

    @patch("recommenders._complete_recommender")
    def test_recommender_provider_400_is_not_reclassified_as_transport(
        self, complete,
    ):
        error = HTTPError("invalid provider configuration")
        error.response = SimpleNamespace(status_code=400)
        complete.side_effect = error

        with self.assertRaises(HTTPError):
            run_recommenders("Recommend a book.", models=["example/model"])

    def test_ledger_rejects_legacy_or_incomplete_scopes(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = RecommenderResponseLedger(directory)
            with self.assertRaisesRegex(ValueError, "Recommender ledger scope"):
                ledger.complete(
                    MagicMock(),
                    actor="R1",
                    task="initial_recommendation",
                    model="provider/r1",
                    messages=[],
                )
            with self.assertRaisesRegex(ValueError, "Environment ledger scope"):
                ledger.store_environment_unit(
                    {"episode_id": "E1", "query_key": "Q0"},
                    {"books": []},
                )

    def test_shared_ledger_reuses_only_an_identical_recommender_request(self):
        response = SimpleNamespace(
            model="provider/r1",
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="Book A by Author A"),
            )],
            usage=SimpleNamespace(
                prompt_tokens=120,
                completion_tokens=30,
                total_tokens=150,
                prompt_tokens_details=SimpleNamespace(cached_tokens=20),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=10),
                cost=0.0123,
            ),
        )
        client = MagicMock()
        client.chat.completions.create.return_value = response

        with tempfile.TemporaryDirectory() as directory:
            ledger = RecommenderResponseLedger(directory)
            scope = {
                "episode_id": "E1",
                "query_key": "Q0",
                "environment_version": "environment-a",
                "recommender_id": "R1",
            }
            cache_events = []
            usage_events = []
            with capture_cache_usage(cache_events), capture_llm_usage(usage_events):
                first = ledger.complete(
                    client,
                    actor="R1",
                    task="initial_recommendation",
                    model="provider/r1",
                    ledger_scope=scope,
                    messages=[{"role": "user", "content": "Recommend fantasy."}],
                )
                second = ledger.complete(
                    client,
                    actor="R1",
                    task="initial_recommendation",
                    model="provider/r1",
                    ledger_scope=scope,
                    messages=[{"role": "user", "content": "Recommend fantasy."}],
                )
                ledger.complete(
                    client,
                    actor="R1",
                    task="initial_recommendation",
                    model="provider/r1",
                    ledger_scope=scope,
                    messages=[{"role": "user", "content": "Recommend horror."}],
                )
                ledger.complete(
                    client,
                    actor="R1",
                    task="initial_recommendation",
                    model="provider/other",
                    ledger_scope=scope,
                    messages=[{"role": "user", "content": "Recommend fantasy."}],
                )

            self.assertEqual(first.choices[0].message.content, "Book A by Author A")
            self.assertEqual(second.choices[0].message.content, "Book A by Author A")
            self.assertEqual(client.chat.completions.create.call_count, 3)
            self.assertEqual(cache_events, [
                {"cache": "recommender_response_ledger", "hit": False},
                {"cache": "recommender_response_ledger", "hit": True},
                {"cache": "recommender_response_ledger", "hit": False},
                {"cache": "recommender_response_ledger", "hit": False},
            ])
            self.assertEqual(usage_events[1]["source"], "RECOMMENDER_LEDGER")
            self.assertEqual(usage_events[1]["total_tokens"], 150)
            self.assertEqual(usage_events[1]["cost_usd"], 0.0123)
            self.assertAlmostEqual(
                usage_snapshot(usage_events, [])["llm_cost_usd"],
                0.0492,
            )
            self.assertAlmostEqual(
                paid_usage(usage_events)["llm_cost_usd"],
                0.0369,
            )

    def test_ledger_hit_is_recorded_in_each_response_scope(self):
        response = SimpleNamespace(
            model="provider/r1",
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="Book A by Author A"),
            )],
            usage=SimpleNamespace(
                prompt_tokens=120,
                completion_tokens=30,
                total_tokens=150,
                prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
                cost=0.0123,
            ),
        )
        scope = {
            "episode_id": "E1",
            "query_key": "Q0",
            "environment_version": "environment-a",
            "recommender_id": "R1",
        }
        kwargs = {
            "actor": "R1",
            "task": "initial_recommendation",
            "model": "provider/r1",
            "ledger_scope": scope,
            "messages": [{"role": "user", "content": "Recommend fantasy."}],
        }
        with tempfile.TemporaryDirectory() as directory:
            ledger = RecommenderResponseLedger(Path(directory) / "ledger")
            response_directory = Path(directory) / "responses"
            client = MagicMock()
            client.chat.completions.create.return_value = response
            with use_llm_response_store("record", response_directory):
                with llm_response_scope("condition_a"):
                    ledger.complete(client, **kwargs)
                with llm_response_scope("condition_b"):
                    ledger.complete(client, **kwargs)

            self.assertEqual(client.chat.completions.create.call_count, 1)
            self.assertEqual(
                len(list((response_directory / "condition_a").glob("*.jsonl"))),
                1,
            )
            self.assertEqual(
                len(list((response_directory / "condition_b").glob("*.jsonl"))),
                1,
            )

    @patch("recommenders.create_llm_client")
    def test_initial_prompt_requires_a_final_recommender_response(self, openai):
        openai.return_value.chat.completions.create = MagicMock(
            return_value=SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="Book A by Author A")
                    )
                ]
            )
        )

        result = run_recommenders(
            "I want fantasy recommendations.",
            models=["model/r1"],
        )

        call = openai.return_value.chat.completions.create.call_args.kwargs
        system_prompt = call["messages"][0]["content"]
        self.assertIn("one independent black-box Book Recommender", system_prompt)
        self.assertIn("explicit User constraint as mandatory", system_prompt)
        self.assertIn("ranking guidance, not mandatory constraints", system_prompt)
        self.assertIn(
            "several concrete appeal preferences",
            system_prompt,
        )
        self.assertIn(
            "merely to make the recommendation list longer",
            system_prompt,
        )
        self.assertIn("Do not offer a near match", system_prompt)
        self.assertIn(
            "identify a real work with confidence by both title and",
            system_prompt,
        )
        self.assertIn("author. If you are uncertain whether the work exists", system_prompt)
        self.assertIn(
            "shorter list of identifiable Books",
            system_prompt,
        )
        self.assertIn("edition-specific identifier", system_prompt)
        self.assertIn("concrete Book recommendations", system_prompt)
        self.assertIn("no suitable Book", system_prompt)
        self.assertNotIn("Ask exactly one question", system_prompt)
        self.assertEqual(result[0]["response"], "Book A by Author A")

    def test_visible_question_without_extracted_book_is_declined(self):
        outputs, unavailable = partition_recommender_outputs([
            {
                "recommender_id": "R1",
                "model": "provider/r1",
                "response": "Do you prefer fast or slow pacing?",
            }
        ])

        classified = classify_recommender_outputs(outputs, [])

        self.assertEqual(unavailable, [])
        self.assertEqual(classified[0]["outcome"], "DECLINED")

    def test_empty_visible_response_is_unavailable(self):
        outputs, unavailable = partition_recommender_outputs([
            {
                "recommender_id": "R1",
                "model": "provider/r1",
                "response": "   ",
            }
        ])

        self.assertEqual(outputs, [])
        self.assertEqual(unavailable, [{
            "recommender_id": "R1",
            "model": "provider/r1",
            "reason": "EMPTY_VISIBLE_RESPONSE",
            "outcome": "UNAVAILABLE",
        }])


if __name__ == "__main__":
    unittest.main()
