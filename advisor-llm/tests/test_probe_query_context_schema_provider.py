import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

SPEC = importlib.util.spec_from_file_location(
    "probe_query_context_schema_provider",
    ROOT / "scripts" / "probe_query_context_schema_provider.py",
)
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)

from advisor.context.query_context import QUERY_CONTEXT_SCHEMA, extract_query_context
from frozen_split_fixtures import write_goodreads_source


VALID_OUTPUT = json.dumps({
    "constraints": [{"name": "genre", "value": "romance", "evidence": "I am looking for a romance book"}],
    "revealed_preferences": [{"feature": "story_treatment", "values": ["unconventional", "varied"], "evidence": "I am looking for a romance book", "excluded_values": [{"value": "straightforward", "evidence": "I am looking for a romance book"}, {"value": "complex", "evidence": "I am looking for a romance book"}]}],
})
MIXED_OUTPUT = json.dumps({
    "constraints": [],
    "revealed_preferences": [{"feature": "storyline", "values": ["complex", "unconventional", "varied"], "evidence": "I am looking for a romance book", "excluded_values": []}],
})


class Rejected(Exception):
    status_code = 400


def no_network(*_, **__):
    raise AssertionError("offline test attempted a network connection")


def provider_client(outcome):
    """A client whose single create call returns or raises ``outcome``."""
    create = MagicMock()
    if isinstance(outcome, Exception):
        create.side_effect = outcome
    else:
        create.return_value = SimpleNamespace(
            model="provider/model",
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=outcome), finish_reason="stop",
            )],
            usage=SimpleNamespace(prompt_tokens=900, completion_tokens=60, total_tokens=960, cost=0.0002),
        )
    retry_free = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client = MagicMock()
    client.with_options.return_value = retry_free
    return client, create


def run_probe(directory, outcome, mode="record"):
    client, create = provider_client(outcome)
    output = Path(directory) / f"report_{mode}.json"
    with (
        tempfile.TemporaryDirectory(dir=ROOT) as source_directory,
        patch("socket.socket.connect", no_network),
        patch.object(PROBE, "create_llm_client", return_value=client),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        source = write_goodreads_source(Path(source_directory) / "goodreads")
        status = PROBE.main([
            "--output", str(output),
            "--dataset-root", str(source),
            "--record-id", "linked",
            "--llm-mode", mode,
            "--llm-response-dir", str(Path(directory) / "llm_responses"),
        ])
    return status, json.loads(output.read_text(encoding="utf-8")), client, create


class QueryContextSchemaProbeTests(unittest.TestCase):
    @patch("advisor.context.query_context.create_llm_client")
    def test_probe_sends_exactly_the_extractor_first_attempt(self, extractor_client):
        create = MagicMock(return_value=SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=VALID_OUTPUT),
        )]))
        extractor_client.return_value.chat.completions.create = create
        query = "Book recs\n\nI am looking for a romance book."

        extract_query_context(query, model="example/model")

        sent = create.call_args.kwargs
        self.assertEqual(sent["messages"], PROBE.probe_messages(query))
        self.assertEqual(sent["response_format"]["json_schema"]["schema"], QUERY_CONTEXT_SCHEMA)

    def test_single_recorded_call_reports_acceptance_output_tokens_and_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            status, report, client, create = run_probe(directory, VALID_OUTPUT)

        client.with_options.assert_called_once_with(max_retries=0)
        self.assertEqual(create.call_count, 1)
        self.assertEqual(status, 0)
        self.assertEqual(report["request"]["record_id"], "linked")
        self.assertEqual(report["schema_sha256"], PROBE.schema_sha256())
        observation = report["provider_observation"]
        self.assertTrue(observation["schema_accepted"])
        self.assertEqual(observation["finish_reason"], "stop")
        self.assertEqual(observation["raw_output"], VALID_OUTPUT)
        self.assertEqual(observation["usage"]["llm_call_count"], 1)
        self.assertEqual(observation["usage"]["llm_total_tokens"], 960)
        self.assertEqual(observation["usage"]["llm_cost_usd"], 0.0002)
        self.assertEqual(report["validation"]["validator"], "VALID")
        self.assertTrue(report["validation"]["schema_valid"])

    def test_invalid_output_is_reported_without_a_second_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            status, report, _, create = run_probe(directory, MIXED_OUTPUT)

        self.assertEqual(create.call_count, 1)
        self.assertEqual(status, 1)
        self.assertTrue(report["provider_observation"]["schema_accepted"])
        self.assertFalse(report["validation"]["schema_valid"])
        self.assertIn("Invalid revealed preference: storyline", report["validation"]["validator"])

    def test_provider_rejection_is_reported_as_schema_not_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            status, report, _, create = run_probe(directory, Rejected("schema not supported"))

        self.assertEqual(create.call_count, 1)
        self.assertEqual(status, 1)
        observation = report["provider_observation"]
        self.assertFalse(observation["schema_accepted"])
        self.assertEqual(observation["http_status"], 400)
        self.assertEqual(observation["call_status"], "ERROR")
        self.assertIsNone(report["validation"])

    def test_recorded_probe_replays_offline_with_the_same_observation(self):
        with tempfile.TemporaryDirectory() as directory:
            _, recorded, _, _ = run_probe(directory, VALID_OUTPUT, mode="record")
            _, replayed, _, create = run_probe(directory, VALID_OUTPUT, mode="replay")

        create.assert_not_called()
        for field in ("call_status", "schema_accepted", "finish_reason", "raw_output"):
            self.assertEqual(replayed["provider_observation"][field], recorded["provider_observation"][field])
        self.assertEqual(replayed["validation"], recorded["validation"])


if __name__ == "__main__":
    unittest.main()
