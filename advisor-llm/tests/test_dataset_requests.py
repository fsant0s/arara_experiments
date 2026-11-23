import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset import load_request_records


def request_record(**overrides):
    record = {
        "schema_version": 1,
        "source": {
            "dataset": "REDDIT_SUGGESTMEABOOK",
            "record_id": "post-04",
            "source_url": "https://example.test/post-04",
            "raw_record_path": "datasets/suggestmeabook/posts/0000.parquet",
            "author_id": "183197390",
            "request_date": None,
        },
        "request": {
            "title": "Thriller recommendations",
            "text": "I am looking for thriller books to get into.",
            "language": "en",
        },
        "profile_availability": "PROFILE_LINKED",
        "curation": {"decision": "PENDING", "reason": None, "evidence": None, "provenance": None},
    }
    record.update(overrides)
    return record


def load(record):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "requests.jsonl"
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        return load_request_records(path)


class DatasetRequestTests(unittest.TestCase):
    def test_pending_request_round_trip(self):
        record = request_record()
        self.assertEqual(load(record), [record])

    def test_completed_curation_requires_reason(self):
        record = request_record(curation={
            "decision": "EXCLUDED",
            "reason": None,
            "evidence": None,
            "provenance": None,
        })
        with self.assertRaisesRegex(ValueError, "requires reason and evidence"):
            load(record)

    def test_raw_path_cannot_escape_project(self):
        record = request_record()
        record["source"]["raw_record_path"] = "../private/post.json"
        with self.assertRaisesRegex(ValueError, "project-relative"):
            load(record)
