"""N5.1: the query-context extractor determines the public Q0, so it belongs to
environment_version; Planner, Guide and Item Detail remain policy."""

from copy import deepcopy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts" / "run_experiment.py")
EXPERIMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPERIMENT)

from advisor.context.query_context import (
    QUERY_CONTEXT_EXTRACTION_PROMPT,
    QUERY_CONTEXT_SCHEMA,
    _query_cache_path,
    extract_query_context,
)
from config import ADVISOR_LLM, LLM_PROVIDERS, current_llm_provider, llm_options
from experiment.recommender_ledger import RecommenderResponseLedger
from experiment.snapshot import advisor_policy_snapshot, configuration_snapshot, environment_version
from feature_space import FEATURE_DEFINITIONS, FEATURE_DOMAINS
import environment_determinants as DETERMINANTS
import advisor.context.query_context as QUERY_CONTEXT_MODULE


# The pre-N5 schema, where every feature accepted the union of all values.
UNION_SCHEMA = deepcopy(QUERY_CONTEXT_SCHEMA)
UNION_SCHEMA["properties"]["revealed_preferences"]["items"] = {
    "type": "object",
    "properties": {
        "feature": {"type": "string", "enum": list(FEATURE_DOMAINS)},
        "values": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": sorted({value for values in FEATURE_DOMAINS.values() for value in values}),
            },
        },
    },
    "required": ["feature", "values"],
    "additionalProperties": False,
}


def environment_sha():
    return environment_version()["sha256"]


class QueryContextEnvironmentTests(unittest.TestCase):
    def test_environment_inventory_imports_without_prior_advisor_import(self):
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.path.insert(0, 'src'); import environment_determinants",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_environment_freezes_every_query_context_determinant(self):
        component = environment_version()["components"]["query_context"]
        provider = LLM_PROVIDERS[current_llm_provider()]

        self.assertEqual(component["prompt"]["text"], QUERY_CONTEXT_EXTRACTION_PROMPT)
        self.assertEqual(component["schema"], QUERY_CONTEXT_SCHEMA)
        self.assertEqual(component["task_options"], llm_options(ADVISOR_LLM, task="query_context"))
        self.assertEqual(component["provider"]["name"], current_llm_provider())
        self.assertEqual(component["provider"]["request_extra_body"], provider["request_extra_body"])
        self.assertEqual(
            component["provider"]["structured_output_extra_body"],
            provider["structured_output_extra_body"],
        )
        self.assertEqual(component["module"]["module"], "advisor.context.query_context")
        self.assertIn(
            "advisor.context.query_context",
            [item["module"] for item in environment_version()["components"]["environment_modules"]],
        )

    def test_any_query_context_determinant_changes_environment_version(self):
        task = ADVISOR_LLM["task_parameters"]["query_context"]
        provider = LLM_PROVIDERS[current_llm_provider()]
        changes = {
            "schema": lambda: patch("environment_determinants.QUERY_CONTEXT_SCHEMA", UNION_SCHEMA),
            "prompt": lambda: patch(
                "environment_determinants.QUERY_CONTEXT_EXTRACTION_PROMPT",
                QUERY_CONTEXT_EXTRACTION_PROMPT + "\nChanged.",
            ),
            "max_tokens": lambda: patch.dict(task, {"max_tokens": task["max_tokens"] + 1}),
            "model": lambda: patch.dict(task["models"], {current_llm_provider(): "provider/other-model"}),
            "provider_routing": lambda: patch.dict(
                provider, {"structured_output_extra_body": {"provider": {"require_parameters": False}}},
            ),
        }
        before = environment_sha()
        for name, change in changes.items():
            with self.subTest(change=name), change():
                self.assertNotEqual(environment_sha(), before)
        self.assertEqual(environment_sha(), before)

    def test_policy_roles_stay_outside_environment_version(self):
        before_environment = environment_sha()
        before_policy = advisor_policy_snapshot()["sha256"]
        for task in ("selector", "guide_specialist", "item_detail"):
            parameters = ADVISOR_LLM["task_parameters"][task]
            with self.subTest(task=task), patch.dict(
                parameters, {"max_tokens": parameters["max_tokens"] + 1},
            ):
                self.assertEqual(environment_sha(), before_environment)
        with patch("experiment.snapshot.PLANNER_SYSTEM_PROMPT", "Changed Planner prompt."):
            self.assertEqual(environment_sha(), before_environment)
            self.assertNotEqual(advisor_policy_snapshot()["sha256"], before_policy)

    def test_environment_changes_for_every_complete_environment_module(self):
        before = environment_sha()
        for module_name in DETERMINANTS.environment_module_names():
            module = sys.modules[module_name]
            with self.subTest(module=module_name), tempfile.TemporaryDirectory() as directory:
                altered_source = Path(module.__file__).read_text(encoding="utf-8")
                altered_path = Path(directory) / Path(module.__file__).name
                altered_path.write_text(
                    altered_source + "\n# environment snapshot regression mutation\n",
                    encoding="utf-8",
                )
                with patch.object(module, "__file__", str(altered_path)):
                    self.assertNotEqual(environment_sha(), before)
        self.assertEqual(environment_sha(), before)

    def test_local_import_closure_covers_content_dependencies(self):
        modules = set(DETERMINANTS.environment_module_names())
        self.assertTrue({
            "feature_space",
            "completion",
            "book_identity",
            "recommender_identity",
        } <= modules)
        self.assertEqual(DETERMINANTS.uncovered_local_environment_imports(), {})
        self.assertIn("config", DETERMINANTS.ENVIRONMENT_IMPORT_EXCLUSIONS)
        self.assertIn("llm_client", DETERMINANTS.ENVIRONMENT_IMPORT_EXCLUSIONS)

    def test_constraint_evidence_fields_are_still_explicit_environment_data(self):
        before = environment_sha()
        with patch.dict(
            "environment_determinants.EVIDENCE_FIELDS",
            {"genre": {"description"}},
        ):
            self.assertNotEqual(environment_sha(), before)

    def test_feature_definitions_are_explicit_environment_data(self):
        before = environment_sha()
        with patch.dict(
            "environment_determinants.FEATURE_DEFINITIONS",
            {"pace": FEATURE_DEFINITIONS["pace"] + " Changed."},
        ):
            self.assertNotEqual(environment_sha(), before)


class OldQ0IsNotReusedTests(unittest.TestCase):
    @patch("advisor.context.query_context.create_llm_client")
    def test_query_context_cache_from_the_old_schema_is_a_miss(self, client):
        create = MagicMock(return_value=SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps({"constraints": [], "revealed_preferences": []})),
        )]))
        client.return_value.chat.completions.create = create
        with tempfile.TemporaryDirectory() as directory:
            with patch("advisor.context.query_context.QUERY_CONTEXT_SCHEMA", UNION_SCHEMA):
                old_path = _query_cache_path("Recommend a book.", "example/model", directory)
                extract_query_context("Recommend a book.", model="example/model", cache_dir=directory)
            extract_query_context("Recommend a book.", model="example/model", cache_dir=directory)

        self.assertNotEqual(old_path, _query_cache_path("Recommend a book.", "example/model", directory))
        self.assertEqual(create.call_count, 2)

    def test_query_context_cache_key_changes_with_its_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            original = _query_cache_path("Recommend a book.", "example/model", directory)
            with patch.object(
                QUERY_CONTEXT_MODULE,
                "QUERY_CONTEXT_CACHE_PROTOCOL_VERSION",
                "strict_query_context_v3",
            ):
                self.assertNotEqual(
                    original,
                    _query_cache_path("Recommend a book.", "example/model", directory),
                )
            altered_path = Path(directory) / "query_context.py"
            altered_path.write_text(
                Path(QUERY_CONTEXT_MODULE.__file__).read_text(encoding="utf-8")
                + "\n# validator protocol regression mutation\n",
                encoding="utf-8",
            )
            with patch.object(QUERY_CONTEXT_MODULE, "__file__", str(altered_path)):
                self.assertNotEqual(
                    original,
                    _query_cache_path("Recommend a book.", "example/model", directory),
                )
    def test_recommender_ledger_units_from_the_old_environment_are_not_found(self):
        with patch("environment_determinants.QUERY_CONTEXT_SCHEMA", UNION_SCHEMA):
            old_environment = environment_sha()
        scope = {"episode_id": "goodreads-24893092-rep-1", "query_key": "Q0"}
        with tempfile.TemporaryDirectory() as directory:
            ledger = RecommenderResponseLedger(directory)
            ledger.store_environment_unit({**scope, "environment_version": old_environment}, {"books": []})

            self.assertIsNone(
                ledger.load_environment_unit({**scope, "environment_version": environment_sha()})
            )

    def test_frozen_q0_from_another_environment_is_rejected(self):
        request = {"source": {"dataset": "GOODREADS", "record_id": "24893092"}}
        episode = {
            "episode_id": EXPERIMENT.episode_id(request, 1),
            "source": dict(request["source"]),
            "replication": {"replication_id": 1, "seed": 42},
            "preparation_usage": {},
            "configuration": {"models": {}, "environment_version": environment_version()},
        }
        EXPERIMENT.validate_frozen_episode(episode, request, 42, 1)

        with patch("environment_determinants.QUERY_CONTEXT_SCHEMA", UNION_SCHEMA):
            episode["configuration"]["environment_version"] = environment_version()
        with self.assertRaisesRegex(ValueError, "prepare a new Q0"):
            EXPERIMENT.validate_frozen_episode(episode, request, 42, 1)

    def test_resumed_q0_from_another_environment_is_rejected(self):
        request = {"source": {"dataset": "GOODREADS", "record_id": "24893092"}}
        with patch("environment_determinants.QUERY_CONTEXT_SCHEMA", UNION_SCHEMA):
            configuration = configuration_snapshot({"USER": "provider/user-model"}, code_revision="old")
        episode = {
            "episode_id": EXPERIMENT.episode_id(request, 1),
            "source": dict(request["source"]),
            "replication": {"replication_id": 1, "seed": 42},
            "preparation_usage": {},
            "configuration": configuration,
        }
        with self.assertRaisesRegex(ValueError, "does not match the current reproducibility"):
            EXPERIMENT.validate_resumed_episode(episode, request, 42, 1)


if __name__ == "__main__":
    unittest.main()
