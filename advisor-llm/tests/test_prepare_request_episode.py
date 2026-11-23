import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


SPEC = importlib.util.spec_from_file_location(
    "create_episode",
    ROOT / "scripts/create_episode.py",
)
PREPARER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREPARER)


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


def request_record(
    *,
    decision="INCLUDED",
    profile_availability="QUERY_ONLY",
    author_id=None,
):
    return request_record_fixture(
        source={
            "dataset": "REDDIT_SUGGESTMEABOOK",
            "record_id": "46714",
            "source_url": "https://example.test/questions/46714",
            "raw_record_path": "datasets/example.jsonl",
            "author_id": author_id,
            "request_date": "2014-01-01",
        },
        request={
            "title": "Fantasy recommendation",
            "text": "Please recommend a fast fantasy novel.",
            "language": "en",
        },
        profile_availability=profile_availability,
        curation={
            "decision": decision,
            "reason": "Eligible request.",
            "evidence": "Please recommend.",
            "provenance": {"actor": "TEST"},
        },
    )


class PrepareRequestEpisodeTests(unittest.TestCase):
    def test_query_preserves_title_and_text(self):
        self.assertEqual(
            PREPARER.request_query(request_record()),
            "Fantasy recommendation\n\nPlease recommend a fast fantasy novel.",
        )

    def test_missing_author_uses_request_identity_as_profile_id(self):
        self.assertEqual(
            PREPARER.request_profile_id(request_record()),
            "REDDIT_SUGGESTMEABOOK:46714",
        )

    def test_rejects_noneligible_requests_and_supports_linked_profiles(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "requests.jsonl"
            write_jsonl(path, [request_record(decision="EXCLUDED")])
            with self.assertRaisesRegex(ValueError, "not eligible"):
                PREPARER.find_request(path, "46714")

            write_jsonl(
                path,
                [
                    request_record(
                        profile_availability="PROFILE_LINKED",
                        author_id="reader-1",
                    )
                ],
            )
            linked = PREPARER.find_request(path, "46714")

        history = [{"dataset": "REDDIT_SUGGESTMEABOOK", "profile_id": "reader-1", "books": [
            {"book_id": "H01", "title": "History", "author": "Author"}
        ], "schema_version": 1}]
        self.assertEqual(
            PREPARER.request_history(linked, history),
            history[0]["books"],
        )
