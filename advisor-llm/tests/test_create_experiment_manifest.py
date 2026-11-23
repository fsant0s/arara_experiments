import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))


SPEC = importlib.util.spec_from_file_location(
    "create_experiment_manifest",
    ROOT / "scripts/create_experiment_manifest.py",
)
MANIFEST = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MANIFEST)

from frozen_split_fixtures import GOODREADS_PROFILE, goodreads_rows, write_frozen_source


def request_record_fixture(*, source, request, profile_availability, curation=None):
    """Request record in the schema read by dataset.load_request_records."""
    return {
        "schema_version": 1,
        "source": source,
        "request": request,
        "profile_availability": profile_availability,
        "curation": curation or {"decision": "PENDING", "reason": None, "evidence": None, "provenance": None},
    }


def write_jsonl(path, records):
    Path(path).write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def record(record_id, *, decision="INCLUDED", profile_availability="QUERY_ONLY"):
    return request_record_fixture(
        source={
            "dataset": "EXAMPLE",
            "record_id": str(record_id),
            "source_url": "https://example.test",
            "raw_record_path": "datasets/example/raw.jsonl",
            "author_id": "author-1",
            "request_date": "2020-01-01",
        },
        request={"title": "Request", "text": "Recommend a book.", "language": "en"},
        profile_availability=profile_availability,
        curation={
            "decision": decision,
            "reason": "Test record.",
            "evidence": "Recommend.",
            "provenance": {"actor": "TEST"},
        },
    )


class CreateExperimentManifestTests(unittest.TestCase):
    def test_selection_uses_only_requested_eligible_profile_type(self):
        records = [
            record("1"),
            record("2"),
            record("3", decision="EXCLUDED"),
            record("4", profile_availability="PROFILE_LINKED"),
        ]

        selected = MANIFEST.select_records(records, 2, 42, "QUERY_ONLY")

        self.assertEqual(
            {item["source"]["record_id"] for item in selected},
            {"1", "2"},
        )

    def test_selection_can_use_explicit_record_ids(self):
        records = [record("1"), record("2"), record("3")]

        selected = MANIFEST.select_records(
            records,
            2,
            42,
            "QUERY_ONLY",
            ["3", "1"],
        )

        self.assertEqual(
            [item["source"]["record_id"] for item in selected],
            ["3", "1"],
        )

    def test_explicit_record_ids_must_be_eligible(self):
        records = [record("1"), record("2", decision="EXCLUDED")]

        with self.assertRaisesRegex(ValueError, "record_ids are not eligible"):
            MANIFEST.select_records(records, 1, 42, "QUERY_ONLY", ["2"])

    def test_manifest_records_size_seeds_and_inventory_hash(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            directory = Path(directory)
            requests_path = directory / "requests.jsonl"
            write_jsonl(requests_path, [record("1"), record("2")])

            manifest = MANIFEST.create_manifest(
                MANIFEST.select_records(
                    [record("1"), record("2")],
                    2,
                    42,
                    "QUERY_ONLY",
                ),
                requests_path=requests_path,
                selection_seed=42,
                replication_seeds=[42, 43, 44],
                phase="DEVELOPMENT",
                recipient="SELF",
            )

        self.assertEqual(manifest["dataset"], "EXAMPLE")
        self.assertEqual(manifest["selection"]["records"], 2)
        self.assertEqual(manifest["replications"]["seeds"], [42, 43, 44])
        self.assertEqual(manifest["source_inventory"]["records"], 2)
        self.assertEqual(len(manifest["source_inventory"]["sha256"]), 64)

    def test_manifest_can_include_profile_linked_and_query_only_requests(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            directory = Path(directory)
            requests_path = directory / "requests.jsonl"
            records = [
                record("1"),
                record("2", profile_availability="PROFILE_LINKED"),
            ]
            write_jsonl(requests_path, records)
            manifest = MANIFEST.create_manifest(
                MANIFEST.select_records(records, 2, 42, None, ["1", "2"]),
                requests_path=requests_path,
                selection_seed=42,
                replication_seeds=[42],
                phase="DEVELOPMENT",
                recipient="SELF",
            )

        self.assertEqual(
            manifest["profile_availability"],
            ["PROFILE_LINKED", "QUERY_ONLY"],
        )

    def test_frozen_split_manifest_hashes_split_and_only_used_profiles(self):
        rows = goodreads_rows()
        linked, query_only = rows
        record_ids = ["linked", "query"]
        with (
            tempfile.TemporaryDirectory(dir=ROOT) as source_directory,
            tempfile.TemporaryDirectory() as output_directory,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = write_frozen_source(
                Path(source_directory) / "goodreads",
                rows,
                profiles={"profiles/101.json": GOODREADS_PROFILE},
            )
            output = Path(output_directory) / "manifest.json"
            status = MANIFEST.main([
                "--dataset-root", str(root), "--split", "development",
                "--output", str(output), "--size", "2", "--record-ids", *record_ids,
            ])
            manifest = json.loads(output.read_text(encoding="utf-8"))
            expected_inventory = {
                "dataset_root": root.relative_to(ROOT).as_posix(),
                "split": "development",
                "path": (root / "development.jsonl").relative_to(ROOT).as_posix(),
                "records": len(rows),
                "sha256": MANIFEST.file_sha256(root / "development.jsonl"),
                "profiles": [{
                    "path": linked["profile_path"],
                    "sha256": MANIFEST.file_sha256(root / linked["profile_path"]),
                }],
            }

        self.assertEqual(status, 0)
        self.assertEqual(manifest["phase"], "DEVELOPMENT")
        self.assertEqual(manifest["dataset"], "GOODREADS")
        self.assertIsNone(manifest["profile_history_inventory"])
        self.assertEqual(manifest["selection"]["record_ids"], record_ids)
        self.assertEqual(manifest["source_inventory"], expected_inventory)

    def test_frozen_split_arguments_are_exclusive_and_phase_follows_split(self):
        for arguments in (
            ["--dataset-root", "datasets/goodreads", "--split", "development", "--requests", "x.jsonl"],
            ["--dataset-root", "datasets/goodreads"],
            ["--requests", "x.jsonl", "--split", "development"],
            ["--dataset-root", "datasets/goodreads", "--split", "test", "--phase", "DEVELOPMENT"],
            ["--dataset-root", "datasets/goodreads", "--split", "development", "--profile-histories", "h.jsonl"],
        ):
            with self.subTest(arguments=arguments), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "manifest.json"
                with contextlib.redirect_stderr(io.StringIO()):
                    status = MANIFEST.main([*arguments, "--output", str(output), "--size", "1"])
                self.assertEqual(status, 1)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
