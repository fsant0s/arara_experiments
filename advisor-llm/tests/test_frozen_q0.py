import json
from copy import deepcopy
import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from experiment.frozen_q0 import artifact_name, load_approved_q0_set, q0_hashes, q0_sha256


SOURCE = {"dataset": "EXAMPLE", "record_id": "one"}
REQUEST = {"source": SOURCE, "request": {"text": "Recommend a fast mystery."}}
CONTEXT = {
    "constraints": {"genre": "mystery"},
    "constraint_evidence": {"genre": "mystery"},
    "revealed_preferences": {"pace": ["fast"]},
    "revealed_preference_evidence": {"pace": "fast"},
    "revealed_preference_exclusion_evidence": {
        "pace": {"slow": "fast", "moderate": "fast"},
    },
}


def artifact(review="APPROVED", review_mode="strict"):
    return {
        "schema_version": 1, "source": SOURCE, "context": CONTEXT,
        "query": REQUEST["request"]["text"],
        "manifest_sha256": "manifest", "environment_version_sha256": "environment",
        "source_sha256": "source", "extraction_status": "VALID",
        "q0_sha256": q0_sha256(SOURCE, REQUEST["request"]["text"], CONTEXT),
        "review": review,
        "review_mode": review_mode,
    }


class FrozenQ0Tests(unittest.TestCase):
    def test_hash_map_is_keyed_by_record_id(self):
        self.assertEqual(q0_hashes([
            {"record_id": "one", "q0_sha256": "a"},
            {"record_id": "two", "q0_sha256": "b"},
        ]), {"one": "a", "two": "b"})

    def test_title_is_part_of_the_sealed_query(self):
        titled = {"source": SOURCE, "request": {"title": "Horror Stories", "text": "Any horror?"}}
        query = "Horror Stories\n\nAny horror?"
        sealed = artifact()
        sealed["query"] = query
        sealed["context"] = {
            "constraints": {"genre": "horror"},
            "constraint_evidence": {"genre": "Horror Stories"},
            "revealed_preferences": {},
            "revealed_preference_evidence": {},
            "revealed_preference_exclusion_evidence": {},
        }
        sealed["q0_sha256"] = q0_sha256(SOURCE, query, sealed["context"])
        sealed["extraction_status"] = "VALID"
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / artifact_name(SOURCE)).write_text(json.dumps(sealed))
            contexts, _, _, _ = load_approved_q0_set(
                directory, requests=[titled], query_for_request=lambda _: query,
                manifest_sha256="manifest", environment_sha256="environment", source_sha256="source",
                review_mode="strict",
            )
        self.assertEqual(contexts["one"]["constraints"], {"genre": "horror"})
    def test_requires_approved_artifact_for_every_request(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            with self.assertRaisesRegex(ValueError, "missing"):
                load_approved_q0_set(directory, requests=[REQUEST], query_for_request=lambda item: item["request"]["text"], manifest_sha256="manifest", environment_sha256="environment", source_sha256="source", review_mode="strict")
            (directory / artifact_name(SOURCE)).write_text(json.dumps(artifact("REJECTED")))
            with self.assertRaisesRegex(ValueError, "not allowed"):
                load_approved_q0_set(directory, requests=[REQUEST], query_for_request=lambda item: item["request"]["text"], manifest_sha256="manifest", environment_sha256="environment", source_sha256="source", review_mode="strict")

    def test_rejects_a_changed_q0_before_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            changed = artifact()
            changed["context"] = {**CONTEXT, "constraints": {}}
            (directory / artifact_name(SOURCE)).write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "invalid context"):
                load_approved_q0_set(directory, requests=[REQUEST], query_for_request=lambda item: item["request"]["text"], manifest_sha256="manifest", environment_sha256="environment", source_sha256="source", review_mode="strict")

    def test_rejects_artifact_with_incomplete_preference_exclusions(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            changed = artifact()
            changed["context"] = deepcopy(CONTEXT)
            changed["context"]["revealed_preference_exclusion_evidence"] = {
                "pace": {"slow": "fast"},
            }
            (directory / artifact_name(SOURCE)).write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "invalid context"):
                load_approved_q0_set(
                    directory, requests=[REQUEST],
                    query_for_request=lambda item: item["request"]["text"],
                    manifest_sha256="manifest", environment_sha256="environment",
                    source_sha256="source", review_mode="strict",
                )

    def test_q0_hash_covers_preference_exclusion_evidence(self):
        changed = deepcopy(CONTEXT)
        changed["revealed_preference_exclusion_evidence"]["pace"]["slow"] = (
            "Recommend a fast mystery"
        )
        self.assertNotEqual(
            q0_sha256(SOURCE, REQUEST["request"]["text"], CONTEXT),
            q0_sha256(SOURCE, REQUEST["request"]["text"], changed),
        )

    def test_rejects_a_snapshot_seal_from_another_campaign(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            mismatched = artifact()
            mismatched["manifest_sha256"] = "other-manifest"
            (directory / artifact_name(SOURCE)).write_text(json.dumps(mismatched))
            with self.assertRaisesRegex(ValueError, "current snapshot"):
                load_approved_q0_set(
                    directory, requests=[REQUEST],
                    query_for_request=lambda item: item["request"]["text"],
                    manifest_sha256="manifest", environment_sha256="environment",
                    source_sha256="source", review_mode="strict",
                )

    def test_record_only_preserves_human_disagreement_as_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / artifact_name(SOURCE)).write_text(
                json.dumps(artifact("REJECTED", "record_only"))
            )
            contexts, _, records, _ = load_approved_q0_set(
                directory, requests=[REQUEST],
                query_for_request=lambda item: item["request"]["text"],
                manifest_sha256="manifest", environment_sha256="environment",
                source_sha256="source", review_mode="record_only",
            )
        self.assertEqual(contexts["one"], CONTEXT)
        self.assertEqual(records[0]["review"], "REJECTED")

    def test_rejects_relabelled_extraction_failure(self):
        failed = artifact("EXTRACTION_FAILURE", "record_only")
        failed["context"] = {
            "constraints": {}, "constraint_evidence": {},
            "revealed_preferences": {}, "revealed_preference_evidence": {},
            "revealed_preference_exclusion_evidence": {},
        }
        failed["extraction_status"] = "SEMANTIC_FAILURE"
        failed["q0_sha256"] = q0_sha256(
            SOURCE, REQUEST["request"]["text"], failed["context"],
            "SEMANTIC_FAILURE",
        )
        failed["review"] = "APPROVED"
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / artifact_name(SOURCE)).write_text(json.dumps(failed))
            with self.assertRaisesRegex(ValueError, "semantic failure"):
                load_approved_q0_set(
                    directory, requests=[REQUEST],
                    query_for_request=lambda item: item["request"]["text"],
                    manifest_sha256="manifest", environment_sha256="environment",
                    source_sha256="source", review_mode="record_only",
                )

    def test_valid_extraction_cannot_be_labelled_as_extraction_failure(self):
        mislabelled = artifact("EXTRACTION_FAILURE", "record_only")
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / artifact_name(SOURCE)).write_text(json.dumps(mislabelled))
            with self.assertRaisesRegex(ValueError, "must be a semantic failure"):
                load_approved_q0_set(
                    directory, requests=[REQUEST],
                    query_for_request=lambda item: item["request"]["text"],
                    manifest_sha256="manifest", environment_sha256="environment",
                    source_sha256="source", review_mode="record_only",
                )

    def test_extraction_status_is_part_of_the_q0_seal(self):
        self.assertNotEqual(
            q0_sha256(SOURCE, REQUEST["request"]["text"], CONTEXT, "VALID"),
            q0_sha256(
                SOURCE, REQUEST["request"]["text"], CONTEXT,
                "SEMANTIC_FAILURE",
            ),
        )


if __name__ == "__main__":
    unittest.main()
