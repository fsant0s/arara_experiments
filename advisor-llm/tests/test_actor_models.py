import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.context.query_context import extract_query_context
from config import (
    ADVISOR_LLM,
    RECOMMENDER_LLMS,
    USER_LLM,
    llm_options,
)
from recommenders import run_recommenders
from user import User


def response(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class ActorModelTests(unittest.TestCase):
    def test_llm_options_uses_the_supplied_actor_configuration(self):
        configuration = {
            "model": "actor/default",
            "parameters": {"temperature": 0.2},
            "task_parameters": {
                "extraction": {
                    "model": "actor/task",
                    "max_tokens": 100,
                },
            },
        }

        self.assertEqual(
            llm_options(configuration, task="extraction"),
            {
                "model": "actor/task",
                "temperature": 0.2,
                "max_tokens": 100,
            },
        )
        self.assertEqual(
            llm_options(
                configuration,
                model="actor/override",
                task="extraction",
            ),
            {
                "model": "actor/override",
                "temperature": 0.2,
                "max_tokens": 100,
            },
        )

    def test_each_actor_has_its_own_configuration(self):
        configurations = [
            ADVISOR_LLM,
            USER_LLM,
            *RECOMMENDER_LLMS,
        ]

        self.assertEqual(len(configurations), 5)
        self.assertEqual(
            {configuration["actor"] for configuration in configurations},
            {"ADVISOR", "USER", "R1", "R2", "R3"},
        )
        self.assertTrue(all(
            isinstance(configuration["models"], dict)
            and isinstance(configuration["models"].get("openrouter"), str)
            and isinstance(configuration["models"].get("litellm"), str)
            for configuration in configurations
        ))
        self.assertTrue(all(
            isinstance(configuration["parameters"], dict)
            for configuration in configurations
        ))
        self.assertEqual(User().model, USER_LLM["models"]["openrouter"])

    def test_each_actor_has_an_explicit_output_limit(self):
        configurations = [
            ADVISOR_LLM,
            USER_LLM,
            *RECOMMENDER_LLMS,
        ]

        self.assertTrue(all(
            isinstance(configuration["parameters"].get("max_tokens"), int)
            and configuration["parameters"]["max_tokens"] > 0
            for configuration in configurations
        ))

    def test_advisor_and_user_models_are_routed_by_task(self):
        expected_advisor_models = {
            "query_context": "openai/gpt-5.4",
            "selector": "openai/gpt-5.4-mini",
            "item_detail": "openai/gpt-5.4-mini",
            "guide_specialist": "openai/gpt-5.4-mini",
            "book_constraint_assessment": "openai/gpt-5.4-mini",
            "book_knowledge": "openai/gpt-5.4-mini",
            "book_profile": "openai/gpt-5.4-nano",
            "book_extraction": "openai/gpt-5.4",
            "query_reformulation": "openai/gpt-5.4",
            "query_reformulation_validation": "openai/gpt-5.4",
        }

        self.assertEqual(
            {
                task: llm_options(ADVISOR_LLM, task=task)["model"]
                for task in expected_advisor_models
            },
            expected_advisor_models,
        )
        self.assertEqual(
            llm_options(USER_LLM, task="book_knowledge")["model"],
            "openai/gpt-5.4-mini",
        )
        self.assertEqual(
            llm_options(USER_LLM, task="book_profile")["model"],
            "openai/gpt-5.4-nano",
        )
        self.assertEqual(
            RECOMMENDER_LLMS[0]["models"]["openrouter"],
            "anthropic/claude-sonnet-4.6",
        )
        self.assertEqual(
            RECOMMENDER_LLMS[2]["models"]["openrouter"],
            "openai/gpt-5.4-mini",
        )

    @patch("advisor.context.query_context.create_llm_client")
    def test_advisor_uses_the_advisor_model_by_default(self, openai):
        create = MagicMock(return_value=response(json.dumps({
            "constraints": [],
            "revealed_preferences": [],
        })))
        openai.return_value.chat.completions.create = create

        extract_query_context("Recommend fantasy books.")

        self.assertEqual(
            create.call_args.kwargs["model"],
            ADVISOR_LLM["task_parameters"]["query_context"]["models"][
                "openrouter"
            ],
        )
        self.assertEqual(
            create.call_args.kwargs["max_tokens"],
            ADVISOR_LLM["task_parameters"]["query_context"]["max_tokens"],
        )
        self.assertEqual(
            create.call_args.kwargs["extra_body"]["reasoning"], {"effort": "low"},
        )

    @patch("recommenders.create_llm_client")
    def test_recommenders_use_their_configured_models_by_default(self, openai):
        create = MagicMock(return_value=response("Book A by Author A"))
        openai.return_value.chat.completions.create = create

        run_recommenders("Recommend fantasy books.")

        self.assertEqual(
            [call.kwargs["model"] for call in create.call_args_list],
            [
                configuration["models"]["openrouter"]
                for configuration in RECOMMENDER_LLMS
            ],
        )
        self.assertEqual(
            [call.kwargs["max_tokens"] for call in create.call_args_list],
            [
                configuration["parameters"]["max_tokens"]
                for configuration in RECOMMENDER_LLMS
            ],
        )


if __name__ == "__main__":
    unittest.main()
