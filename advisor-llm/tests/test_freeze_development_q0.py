import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location(
    "freeze_development_q0", ROOT / "scripts" / "freeze_development_q0.py",
)
FREEZE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FREEZE)


def request(record_id):
    return {
        "source": {"dataset": "EXAMPLE", "record_id": record_id},
        "request": {"title": "Horror Stories", "text": "Any horror books?"},
    }


CONTEXT = {
    "constraints": {"genre": "horror"},
    "constraint_evidence": {"genre": "Horror Stories"},
    "revealed_preferences": {},
    "revealed_preference_evidence": {},
    "revealed_preference_exclusion_evidence": {},
}


class FreezeDevelopmentQ0Tests(unittest.TestCase):
    def test_resume_skips_existing_identity_and_preserves_title_query(self):
        requests = [request("one"), request("two")]
        manifest = {
            "selection": {"record_ids": ["one", "two"]},
            "q0_review_mode": "record_only",
        }
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            output = directory / "frozen_q0"
            responses = directory / "responses"
            calls = []
            with (
                patch.object(FREEZE, "load_manifest", return_value=manifest),
                patch.object(FREEZE, "frozen_split_location", return_value=(Path("dataset"), "development")),
                patch.object(FREEZE, "load_experiment_inputs", return_value={"requests_by_id": {item["source"]["record_id"]: item for item in requests}}),
                patch.object(FREEZE, "file_sha256", return_value="manifest"),
                patch.object(FREEZE, "environment_version", return_value={"sha256": "environment"}),
                patch.object(FREEZE, "source_sha256", return_value="source"),
                patch.object(FREEZE, "extract_query_context", side_effect=lambda query: calls.append(query) or CONTEXT),
            ):
                self.assertEqual(FREEZE.main(["--manifest", str(directory / "m.json"), "--output-dir", str(output), "--llm-response-dir", str(responses)]), 0)
                self.assertEqual(calls, ["Horror Stories\n\nAny horror books?"] * 2)
                calls.clear()
                self.assertEqual(FREEZE.main(["--manifest", str(directory / "m.json"), "--output-dir", str(output), "--llm-response-dir", str(responses), "--resume"]), 0)
            self.assertEqual(calls, [])
            artifact = json.loads((output / "example-one.json").read_text())
            self.assertEqual(artifact["query"], "Horror Stories\n\nAny horror books?")

    def test_record_only_semantic_failure_writes_a_runnable_empty_q0(self):
        request_item = request("one")
        manifest = {
            "selection": {"record_ids": ["one"]},
            "q0_review_mode": "record_only",
        }
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            with (
                patch.object(FREEZE, "load_manifest", return_value=manifest),
                patch.object(FREEZE, "frozen_split_location", return_value=(Path("dataset"), "development")),
                patch.object(FREEZE, "load_experiment_inputs", return_value={"requests_by_id": {"one": request_item}}),
                patch.object(FREEZE, "file_sha256", return_value="manifest"),
                patch.object(FREEZE, "environment_version", return_value={"sha256": "environment"}),
                patch.object(FREEZE, "source_sha256", return_value="source"),
                patch.object(
                    FREEZE,
                    "extract_query_context",
                    side_effect=FREEZE.QueryContextSemanticError("invalid Q0"),
                ),
            ):
                self.assertEqual(FREEZE.main([
                    "--manifest", str(directory / "m.json"),
                    "--output-dir", str(directory / "frozen_q0"),
                    "--llm-response-dir", str(directory / "responses"),
                ]), 0)
            artifact = json.loads(
                (directory / "frozen_q0" / "example-one.json").read_text()
            )
        self.assertEqual(artifact["review"], "EXTRACTION_FAILURE")
        self.assertEqual(artifact["context"], FREEZE.EMPTY_Q0_CONTEXT)
        self.assertEqual(artifact["review_mode"], "record_only")
        self.assertEqual(artifact["extraction_status"], "SEMANTIC_FAILURE")

    def test_strict_semantic_failure_writes_terminal_marker_before_raising(self):
        request_item = request("one")
        manifest = {
            "selection": {"record_ids": ["one"]},
            "q0_review_mode": "strict",
        }
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            with (
                patch.object(FREEZE, "load_manifest", return_value=manifest),
                patch.object(FREEZE, "frozen_split_location", return_value=(Path("dataset"), "development")),
                patch.object(FREEZE, "load_experiment_inputs", return_value={"requests_by_id": {"one": request_item}}),
                patch.object(FREEZE, "file_sha256", return_value="manifest"),
                patch.object(FREEZE, "environment_version", return_value={"sha256": "environment"}),
                patch.object(FREEZE, "source_sha256", return_value="source"),
                patch.object(FREEZE, "extract_query_context", side_effect=FREEZE.QueryContextSemanticError("invalid Q0")),
            ):
                with self.assertRaises(FREEZE.QueryContextSemanticError):
                    FREEZE.main([
                        "--manifest", str(directory / "m.json"),
                        "--output-dir", str(directory / "frozen_q0"),
                        "--llm-response-dir", str(directory / "responses"),
                    ])
            artifact = json.loads(
                (directory / "frozen_q0" / "example-one.json").read_text()
            )
        self.assertEqual(artifact["review"], "SEMANTIC_INVALID")
        self.assertEqual(artifact["extraction_status"], "SEMANTIC_FAILURE")


if __name__ == "__main__":
    unittest.main()
