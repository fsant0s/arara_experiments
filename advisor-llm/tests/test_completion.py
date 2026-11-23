import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from completion import (
    complete_request_snapshot,
    LlmCreditExhaustedError,
    LlmRequestTimeoutError,
    LlmReplayError,
    capture_llm_usage,
    complete,
    llm_response_scope,
    llm_usage_metrics,
    use_llm_response_store,
    usage_cost_totals,
)


class CompletionTests(unittest.TestCase):
    def test_request_snapshot_hashes_final_structured_request(self):
        context = {"public": "context"}
        snapshot = complete_request_snapshot(
            actor="ADVISOR",
            task="selector",
            context=context,
            messages=[{"role": "user", "content": "choose"}],
            schema_name="decision",
            schema={"type": "object", "properties": {}},
            options={"model": "example/model", "max_tokens": 12},
            decision_rule="TEST_RULE",
        )

        self.assertEqual(len(snapshot["context_sha256"]), 64)
        self.assertEqual(len(snapshot["request_sha256"]), 64)
        self.assertEqual(snapshot["repetitions"], 1)
        self.assertEqual(snapshot["decision_rule"], "TEST_RULE")
        self.assertEqual(snapshot["messages"][0]["content"], "choose")
        self.assertIn("response_format", snapshot["options"])
        self.assertEqual(context, {"public": "context"})

    @patch("completion.perf_counter", side_effect=[10.0, 12.5])
    def test_successful_call_records_actor_task_time_and_tokens(self, _clock):
        response = SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=120,
                completion_tokens=30,
                total_tokens=150,
                prompt_tokens_details=SimpleNamespace(
                    cached_tokens=20,
                    cache_creation_input_tokens=40,
                ),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=10),
                cost=0.0123,
            )
        )
        client = MagicMock()
        client.chat.completions.create.return_value = response
        events = []

        with capture_llm_usage(events):
            result = complete(
                client,
                actor="ADVISOR",
                task="selector",
                model="example/model",
                max_tokens=200,
                messages=[],
            )

        self.assertIs(result, response)
        self.assertEqual(events, [{
            "actor": "ADVISOR",
            "task": "selector",
            "model": "example/model",
            "max_tokens": 200,
            "source": "LIVE",
            "status": "OK",
            "duration_seconds": 2.5,
            "input_tokens": 120,
            "output_tokens": 30,
            "total_tokens": 150,
            "cached_tokens": 20,
            "cache_read_tokens": 20,
            "cache_write_tokens": 40,
            "cache_read_cost_usd": None,
            "cache_write_cost_usd": None,
            "reasoning_tokens": 10,
            "input_cost_usd": None,
            "output_cost_usd": None,
            "total_cost_usd": 0.0123,
            "cost_usd": 0.0123,
            "provider": "openrouter",
            "provider_request_id": None,
            "provider_model": None,
        }])
        self.assertEqual(
            client.chat.completions.create.call_args.kwargs["extra_body"],
            {"usage": {"include": True}},
        )
        metrics = llm_usage_metrics(events)
        self.assertEqual(metrics["llm_total_tokens"], 150)
        self.assertEqual(metrics["llm_live_call_count"], 1)
        self.assertEqual(metrics["llm_replay_call_count"], 0)
        self.assertEqual(metrics["llm_cached_tokens"], 20)
        self.assertEqual(metrics["llm_cache_read_tokens"], 20)
        self.assertEqual(metrics["llm_cache_write_tokens"], 40)
        self.assertIsNone(metrics["llm_cache_read_cost_usd"])
        self.assertIsNone(metrics["llm_cache_write_cost_usd"])
        self.assertEqual(metrics["llm_reasoning_tokens"], 10)
        self.assertEqual(metrics["llm_cost_usd"], 0.0123)
        self.assertEqual(metrics["llm_total_cost_usd"], 0.0123)
        self.assertIsNone(metrics["llm_input_cost_usd"])
        self.assertIsNone(metrics["llm_output_cost_usd"])
        self.assertEqual(metrics["llm_by_actor"]["ADVISOR"]["calls"], 1)
        self.assertEqual(metrics["llm_by_task"]["selector"]["total_tokens"], 150)
        self.assertEqual(metrics["llm_by_model"]["example/model"]["cost_usd"], 0.0123)

    @patch("completion.current_llm_provider", return_value="litellm")
    @patch("completion.perf_counter", side_effect=[10.0, 12.5])
    def test_litellm_call_records_cost_headers(
        self,
        _clock,
        _provider,
    ):
        response = SimpleNamespace(
            model="claude-sonnet-4.6-m2",
            usage=SimpleNamespace(
                prompt_tokens=11,
                completion_tokens=1,
                total_tokens=12,
                prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
            ),
        )
        raw_response = MagicMock()
        raw_response.headers = {
            "x-litellm-call-id": "call-123",
            "x-litellm-model-name": "bedrock/us.anthropic.claude-sonnet-4-6",
            "x-litellm-response-cost": "0.0000528",
            "x-litellm-response-cost-input": "0.0000363",
            "x-litellm-response-cost-output": "0.0000165",
            "x-litellm-response-cost-cache-read": "0.0000012",
            "x-litellm-response-cost-cache-creation": "0.0000043",
        }
        raw_response.parse.return_value = response
        client = MagicMock()
        client.with_raw_response.chat.completions.create.return_value = raw_response
        events = []

        with capture_llm_usage(events):
            result = complete(
                client,
                actor="ADVISOR",
                task="selector",
                model="claude-sonnet-4.6-m2",
                max_tokens=1,
                messages=[],
            )

        self.assertIs(result, response)
        client.chat.completions.create.assert_not_called()
        self.assertEqual(events[0]["input_cost_usd"], 0.0000363)
        self.assertEqual(events[0]["output_cost_usd"], 0.0000165)
        self.assertEqual(events[0]["total_cost_usd"], 0.0000528)
        self.assertEqual(events[0]["cache_read_cost_usd"], 0.0000012)
        self.assertEqual(events[0]["cache_write_cost_usd"], 0.0000043)
        self.assertEqual(events[0]["cost_usd"], 0.0000528)
        self.assertEqual(events[0]["provider_request_id"], "call-123")
        self.assertEqual(
            events[0]["provider_model"],
            "bedrock/us.anthropic.claude-sonnet-4-6",
        )
        metrics = llm_usage_metrics(events)
        self.assertEqual(metrics["llm_input_cost_usd"], 0.0000363)
        self.assertEqual(metrics["llm_output_cost_usd"], 0.0000165)
        self.assertEqual(metrics["llm_total_cost_usd"], 0.0000528)
        self.assertEqual(metrics["llm_cache_read_cost_usd"], 0.0000012)
        self.assertEqual(metrics["llm_cache_write_cost_usd"], 0.0000043)

    def test_cost_breakdowns_keep_actor_and_task_keys(self):
        events = [
            {
                "actor": "ADVISOR",
                "task": "selector",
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
            },
            {
                "actor": "R1",
                "task": "initial_recommendation",
                "model": "recommender-model",
                "status": "OK",
                "source": "RECORD",
                "duration_seconds": 0.2,
                "input_tokens": 20,
                "output_tokens": 4,
                "total_tokens": 24,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
                "input_cost_usd": 0.04,
                "output_cost_usd": 0.05,
                "total_cost_usd": 0.09,
                "cost_usd": 0.09,
            },
        ]
        metrics = llm_usage_metrics(events)
        self.assertEqual(set(metrics["llm_by_actor"]), {"ADVISOR", "R1"})
        self.assertEqual(
            set(metrics["llm_by_task"]),
            {"selector", "initial_recommendation"},
        )
        self.assertEqual(
            sum(group["total_cost_usd"] for group in metrics["llm_by_actor"].values()),
            metrics["llm_total_cost_usd"],
        )
        self.assertEqual(
            sum(group["total_cost_usd"] for group in metrics["llm_by_task"].values()),
            metrics["llm_total_cost_usd"],
        )
        for group in metrics["llm_by_task"].values():
            self.assertEqual(
                group["input_cost_usd"] + group["output_cost_usd"],
                group["total_cost_usd"],
            )

    def test_usage_cost_totals_keeps_input_output_and_total_separate(self):
        totals = usage_cost_totals([{
            "llm_input_cost_usd": 0.01,
            "llm_output_cost_usd": 0.02,
            "llm_total_cost_usd": 0.03,
        }, {
            "llm_input_cost_usd": 0.04,
            "llm_output_cost_usd": 0.05,
            "llm_total_cost_usd": 0.09,
        }])

        self.assertEqual(totals, {
            "input_cost_usd": 0.05,
            "output_cost_usd": 0.07,
            "cache_read_cost_usd": None,
            "cache_write_cost_usd": None,
            "total_cost_usd": 0.12,
            "cost_usd": 0.12,
        })

    @patch("completion.perf_counter", side_effect=[10.0, 11.0])
    def test_failed_call_is_recorded_and_reraised(self, _clock):
        client = MagicMock()
        client.chat.completions.create.side_effect = RuntimeError("failed")
        events = []

        with self.assertRaisesRegex(RuntimeError, "failed"):
            with capture_llm_usage(events):
                complete(
                    client,
                    actor="R1",
                    task="initial_recommendation",
                    model="example/model",
                    messages=[],
                )

        self.assertEqual(events[0]["status"], "ERROR")
        self.assertEqual(events[0]["duration_seconds"], 1.0)
        self.assertIn("RuntimeError: failed", events[0]["error"])

    @patch("completion.APITimeoutError", new=type("Timeout", (Exception,), {}))
    @patch("completion.perf_counter", side_effect=[10.0, 11.0])
    def test_timeout_is_recorded_with_actor_and_task(self, _clock):
        from completion import LlmRequestTimeoutError

        timeout = __import__("completion").APITimeoutError("late")
        client = MagicMock()
        client.chat.completions.create.side_effect = timeout
        events = []

        with self.assertRaisesRegex(
            LlmRequestTimeoutError,
            "ADVISOR/selector using example/model",
        ):
            with capture_llm_usage(events):
                complete(
                    client,
                    actor="ADVISOR",
                    task="selector",
                    model="example/model",
                    messages=[],
                )

        self.assertEqual(events[0]["status"], "ERROR")
        self.assertEqual(events[0]["duration_seconds"], 1.0)
        self.assertEqual(events[0]["error"], "TIMEOUT: late")

    @patch("completion.LLM_REQUEST_TIMEOUT_SECONDS", 0.01)
    def test_wall_clock_deadline_interrupts_a_live_socket_wait(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = lambda **_kwargs: time.sleep(1)
        events = []

        with self.assertRaisesRegex(
            LlmRequestTimeoutError,
            "timed out for ADVISOR/selector using example/model",
        ):
            with capture_llm_usage(events):
                complete(
                    client,
                    actor="ADVISOR",
                    task="selector",
                    model="example/model",
                    messages=[],
                )

        self.assertEqual(events[0]["status"], "ERROR")
        self.assertTrue(events[0]["error"].startswith("TIMEOUT:"), events)
        self.assertIn("timed out after 0.01s", events[0]["error"])

    def test_credit_exhaustion_stops_the_call_without_retry(self):
        error = RuntimeError("payment required")
        error.status_code = 402
        client = MagicMock()
        client.chat.completions.create.side_effect = error
        events = []

        with self.assertRaisesRegex(
            LlmCreditExhaustedError,
            "credits are unavailable for ADVISOR/selector",
        ):
            with capture_llm_usage(events):
                complete(
                    client,
                    actor="ADVISOR",
                    task="selector",
                    model="example/model",
                    messages=[],
                )

        client.chat.completions.create.assert_called_once()
        self.assertEqual(events[0]["status"], "ERROR")
        self.assertIn("RuntimeError: payment required", events[0]["error"])

    def test_structured_completion_attaches_the_schema_and_usage_request(self):
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
            usage=None,
        )
        client = MagicMock()
        client.chat.completions.create.return_value = response
        schema = {"type": "object", "additionalProperties": False}

        complete(
            client,
            actor="ADVISOR",
            task="selector",
            model="example/model",
            messages=[],
            schema_name="advisor_action",
            schema=schema,
        )

        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["response_format"]["json_schema"], {
            "name": "advisor_action",
            "strict": True,
            "schema": schema,
        })
        self.assertTrue(request["extra_body"]["usage"]["include"])
        self.assertTrue(
            request["extra_body"]["provider"]["require_parameters"]
        )

    def test_record_and_replay_return_the_same_content_without_api_call(self):
        response = SimpleNamespace(
            model="provider/model",
            choices=[SimpleNamespace(
                message=SimpleNamespace(content='{"action":"STAY_SILENT"}'),
            )],
            usage=SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                prompt_tokens_details=SimpleNamespace(cached_tokens=2),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=1),
                cost=0.25,
            ),
        )
        recording_client = MagicMock()
        recording_client.chat.completions.create.return_value = response

        with tempfile.TemporaryDirectory() as directory:
            with use_llm_response_store("record", directory):
                with llm_response_scope("case_seed_42"):
                    recorded = complete(
                        recording_client,
                        actor="ADVISOR",
                        task="selector",
                        model="example/model",
                        max_tokens=200,
                        messages=[{"role": "user", "content": "choose"}],
                    )

            replay_client = MagicMock()
            replay_events = []
            with use_llm_response_store("replay", directory):
                with llm_response_scope("case_seed_42"):
                    with capture_llm_usage(replay_events):
                        replayed = complete(
                            replay_client,
                            actor="ADVISOR",
                            task="selector",
                            model="example/model",
                            max_tokens=200,
                            messages=[{"role": "user", "content": "choose"}],
                        )

        self.assertIs(recorded, response)
        self.assertEqual(
            replayed.choices[0].message.content,
            response.choices[0].message.content,
        )
        replay_client.chat.completions.create.assert_not_called()
        self.assertEqual(replay_events[0]["source"], "REPLAY")
        self.assertEqual(replay_events[0]["total_tokens"], 15)
        self.assertEqual(replay_events[0]["cost_usd"], 0.0)
        metrics = llm_usage_metrics(replay_events)
        self.assertEqual(metrics["llm_live_call_count"], 0)
        self.assertEqual(metrics["llm_replay_call_count"], 1)
        self.assertEqual(metrics["llm_cost_usd"], 0.0)

    def test_record_mode_allows_appending_only_for_a_resumed_run(self):
        response = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="Book A"),
            )],
            usage=None,
        )
        failed_client = MagicMock()
        failed_client.chat.completions.create.side_effect = RuntimeError("offline")
        client = MagicMock()
        client.chat.completions.create.return_value = response

        with tempfile.TemporaryDirectory() as directory:
            with use_llm_response_store("record", directory):
                with llm_response_scope("run"):
                    with self.assertRaisesRegex(RuntimeError, "offline"):
                        complete(
                            failed_client,
                            actor="R1",
                            task="initial_recommendation",
                            model="example/model",
                            messages=[],
                        )

            with self.assertRaisesRegex(ValueError, "not empty"):
                with use_llm_response_store("record", directory):
                    pass

            with use_llm_response_store(
                "record",
                directory,
                allow_existing=True,
            ):
                with llm_response_scope("run"):
                    complete(
                        client,
                        actor="R1",
                        task="initial_recommendation",
                        model="example/model",
                        messages=[],
                    )

            records = list((Path(directory) / "run").glob("*.jsonl"))
            self.assertEqual(len(records), 1)
            self.assertEqual(
                len(records[0].read_text(encoding="utf-8").splitlines()),
                2,
            )
            with use_llm_response_store("replay", directory):
                with llm_response_scope("run"):
                    replayed = complete(
                        MagicMock(),
                        actor="R1",
                        task="initial_recommendation",
                        model="example/model",
                        messages=[],
                    )
            self.assertEqual(replayed.choices[0].message.content, "Book A")

    def test_replay_fails_explicitly_when_request_was_not_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            with use_llm_response_store("replay", directory):
                with llm_response_scope("case_seed_42"):
                    with self.assertRaisesRegex(
                        LlmReplayError,
                        "Missing recorded LLM response",
                    ):
                        complete(
                            MagicMock(),
                            actor="ADVISOR",
                            task="selector",
                            model="different/model",
                            messages=[],
                        )


if __name__ == "__main__":
    unittest.main()
