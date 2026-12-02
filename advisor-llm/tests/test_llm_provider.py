import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from completion import (
    LlmReplayError,
    complete,
    llm_response_scope,
    use_llm_response_store,
)
from config import (
    ADVISOR_LLM,
    RECOMMENDER_LLMS,
    USER_LLM,
    configure_llm_provider,
    llm_task_provider,
    llm_options,
)
from llm_client import create_llm_client


class LlmProviderTests(unittest.TestCase):
    def tearDown(self):
        configure_llm_provider("openrouter")

    @patch("llm_client.OpenAIClient")
    @patch("llm_client.DefaultHttpx2Client")
    def test_litellm_uses_its_environment_and_corporate_tls_setting(
        self,
        http_client,
        arara_client,
    ):
        transport = object()
        http_client.return_value = transport
        configure_llm_provider("litellm")

        with patch.dict(os.environ, {
            "LITELLM_BASE_URL": "https://litellm.example/v1/",
            "LITELLM_API_KEY": "litellm-key",
        }):
            result = create_llm_client()

        client = arara_client.return_value.client
        self.assertIs(result, client.with_options.return_value)
        http_client.assert_called_once_with(verify=False)
        arara_client.assert_called_once_with(
            base_url="https://litellm.example/v1",
            api_key="litellm-key",
            max_retries=2,
        )
        client.with_options.assert_called_once_with(timeout=90.0, http_client=transport)

    @patch("llm_client.OpenAIClient")
    @patch("llm_client.DefaultHttpx2Client")
    def test_openrouter_does_not_create_an_insecure_http_client(
        self,
        http_client,
        arara_client,
    ):
        configure_llm_provider("openrouter")

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "openrouter-key"}):
            create_llm_client()

        http_client.assert_not_called()
        arara_client.assert_called_once_with(
            base_url="https://openrouter.ai/api/v1",
            api_key="openrouter-key",
            max_retries=2,
        )
        arara_client.return_value.client.with_options.assert_called_once_with(timeout=90.0)

    def test_arara_client_keeps_the_transport_settings(self):
        configure_llm_provider("openrouter")

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "openrouter-key"}):
            client = create_llm_client()

        self.assertEqual(str(client.base_url), "https://openrouter.ai/api/v1/")
        self.assertEqual(client.api_key, "openrouter-key")
        self.assertEqual(client.timeout, 90.0)
        self.assertEqual(client.max_retries, 2)

    def test_litellm_models_are_configured_for_every_actor(self):
        configure_llm_provider("litellm")
        self.assertEqual(
            {
                task: llm_options(ADVISOR_LLM, task=task)["model"]
                for task in ADVISOR_LLM["task_parameters"]
            },
            {
                task: (
                    "claude-opus-4.8-m2" if task == "query_context"
                    else "claude-sonnet-4.6-m2"
                )
                for task in ADVISOR_LLM["task_parameters"]
            },
        )
        self.assertEqual(
            llm_options(USER_LLM)["model"],
            "claude-haiku-4.5-m2",
        )
        self.assertEqual(
            [llm_options(configuration)["model"] for configuration in RECOMMENDER_LLMS],
            [
                "claude-sonnet-4.6-m2",
                "mistral-large-3-m2",
                "gpt-oss-120b-m2",
            ],
        )

    def test_litellm_requests_bypass_the_proxy_cache(self):
        from config import LLM_PROVIDERS
        self.assertEqual(
            LLM_PROVIDERS["litellm"]["request_extra_body"]["cache"],
            {"no-cache": True, "no-store": True},
        )

    def test_advisor_decision_provider_routes_only_decision_tasks(self):
        from config import configure_advisor_decision_provider
        configure_llm_provider("openrouter")
        try:
            configure_advisor_decision_provider("litellm")
            for task in ("selector", "item_detail", "guide_specialist"):
                self.assertEqual(llm_task_provider(ADVISOR_LLM, task), "litellm")
            for task in ("query_context", "query_reformulation", "book_profile"):
                self.assertEqual(llm_task_provider(ADVISOR_LLM, task), "openrouter")
        finally:
            configure_advisor_decision_provider("openrouter")

    def test_only_selector_tasks_override_the_experiment_provider(self):
        configure_llm_provider("litellm")
        self.assertEqual(
            llm_task_provider(ADVISOR_LLM, "selector"),
            "openrouter",
        )
        self.assertEqual(
            llm_task_provider(ADVISOR_LLM, "item_detail"),
            "openrouter",
        )
        self.assertEqual(
            llm_task_provider(ADVISOR_LLM, "guide_specialist"),
            "openrouter",
        )
        self.assertEqual(
            llm_task_provider(ADVISOR_LLM, "query_reformulation"),
            "litellm",
        )

    def test_missing_provider_model_fails_explicitly(self):
        configure_llm_provider("litellm")
        with self.assertRaisesRegex(ValueError, "No litellm model configured"):
            llm_options({
                "actor": "TEST_ACTOR",
                "models": {"openrouter": "example/model"},
            })

    def test_litellm_does_not_receive_openrouter_extra_body(self):
        configure_llm_provider("litellm")
        client = MagicMock()
        raw_response = MagicMock()
        raw_response.headers = {}
        raw_response.parse.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
            usage=None,
        )
        client.with_raw_response.chat.completions.create.return_value = raw_response

        complete(
            client,
            actor="ADVISOR",
            task="selector",
            model="example/model",
            messages=[],
            schema_name="result",
            schema={"type": "object", "additionalProperties": False},
        )

        request = client.with_raw_response.chat.completions.create.call_args.kwargs
        self.assertEqual(
            request["extra_body"],
            {"cache": {"no-cache": True, "no-store": True}},
        )
        self.assertEqual(request["response_format"]["type"], "json_schema")

    def test_recorded_responses_are_isolated_by_provider(self):
        client = MagicMock()
        client.chat.completions.create.return_value = SimpleNamespace(
            model="example/model",
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
            usage=None,
        )

        with tempfile.TemporaryDirectory() as directory:
            configure_llm_provider("openrouter")
            with use_llm_response_store("record", directory):
                with llm_response_scope("provider_case"):
                    complete(
                        client,
                        actor="ADVISOR",
                        task="selector",
                        model="example/model",
                        messages=[],
                    )

            configure_llm_provider("litellm")
            with self.assertRaises(LlmReplayError):
                with use_llm_response_store("replay", directory):
                    with llm_response_scope("provider_case"):
                        complete(
                            MagicMock(),
                            actor="ADVISOR",
                            task="selector",
                            model="example/model",
                            messages=[],
                        )
