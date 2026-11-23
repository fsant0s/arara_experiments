import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset import historical_books_for_request, load_profile_history_records


def history(profile_id="reader-1"):
    return {
        "schema_version": 1,
        "dataset": "EXAMPLE",
        "profile_id": profile_id,
        "books": [
            {
                "book_id": "EXAMPLE:reader-1:1",
                "title": "A Book",
                "author": "An Author",
            }
        ],
    }


def request(profile_availability="PROFILE_LINKED"):
    return {
        "profile_availability": profile_availability,
        "source": {"dataset": "EXAMPLE", "author_id": "reader-1"},
    }


class ProfileHistoryTests(unittest.TestCase):
    def test_round_trip_and_profile_lookup(self):
        record = history()
        with tempfile.TemporaryDirectory() as directory:
            history_path = Path(directory) / "histories.jsonl"
            history_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            records = load_profile_history_records(history_path)

        self.assertEqual(records, [record])
        self.assertEqual(
            historical_books_for_request(request(), records),
            record["books"],
        )

    def test_query_only_request_has_no_profile_history(self):
        self.assertEqual(
            historical_books_for_request(request("QUERY_ONLY"), [history()]),
            [],
        )

    def test_linked_request_requires_one_matching_history(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            historical_books_for_request(request(), [])


if __name__ == "__main__":
    unittest.main()
