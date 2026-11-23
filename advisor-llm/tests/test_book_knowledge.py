import json
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.context.books.knowledge import (
    ExternalDependencyError,
    GOOGLE_BOOKS_URL,
    _catalog_candidates,
    _google_books_candidates,
    _persistent_lookup_cache_path,
    _parse_knowledge_response,
    get_book_knowledge,
    use_google_books_response_store,
)
import advisor.context.books.knowledge as knowledge_module


def knowledge_response(selected_id="right", source="GOOGLE_BOOKS"):
    return {
        "identity": {
            "status": "MATCHED",
            "scope": "WORK",
            "source": source,
            "selected_catalog_id": selected_id,
            "resolved_title": "Dune",
            "resolved_author": "Frank Herbert",
        },
        "supplemental_knowledge": {
            "description": "A political and ecological science-fiction novel.",
            "categories": ["Science fiction"],
            "page_count": None,
            "published_date": None,
            "publisher": None,
            "language": None,
        },
    }


class GoogleBooksKnowledgeTests(unittest.TestCase):
    @patch("advisor.context.books.knowledge.requests.get")
    def test_google_books_record_and_replay_are_network_free(self, get):
        get.return_value.status_code = 200
        get.return_value.json.return_value = {"items": [{"id": "dune"}]}
        with tempfile.TemporaryDirectory() as directory:
            with use_google_books_response_store("record", directory):
                recorded = _google_books_candidates(
                    "Dune", "Frank Herbert", lookup_cache_dir=None
                )
            with use_google_books_response_store("replay", directory):
                replayed = _google_books_candidates(
                    "Dune", "Frank Herbert", lookup_cache_dir=None
                )
        self.assertEqual(replayed, recorded)
        self.assertEqual(get.call_count, 1)

    @patch("advisor.context.books.knowledge.requests.get")
    def test_search_uses_title_author_and_multiple_candidates(self, get):
        get.return_value.status_code = 200
        get.return_value.json.return_value = {"items": []}

        self.assertEqual(
            _google_books_candidates("Dune", "Frank Herbert", lookup_cache_dir=None),
            [],
        )
        self.assertEqual(
            get.call_args.kwargs["params"]["q"],
            'intitle:"Dune" inauthor:"Frank Herbert"',
        )
        self.assertEqual(get.call_args.kwargs["params"]["maxResults"], 5)

    @patch("advisor.context.books.knowledge.requests.get")
    def test_malformed_google_books_response_aborts(self, get):
        response = Mock(status_code=200)
        response.json.return_value = {"items": "not a list"}
        get.return_value = response

        with self.assertRaisesRegex(ExternalDependencyError, "malformed content"):
            _google_books_candidates("Dune", "Frank Herbert", lookup_cache_dir=None)

    @patch("advisor.context.books.knowledge.time.sleep")
    @patch("advisor.context.books.knowledge.requests.get")
    def test_rate_limit_respects_retry_after_and_then_records_success(
        self,
        get,
        sleep,
    ):
        limited = Mock(status_code=429, headers={"Retry-After": "0"})
        success = Mock(status_code=200)
        success.json.return_value = {"items": [{"id": "dune"}]}
        get.side_effect = [limited, success]

        self.assertEqual(
            _google_books_candidates("Dune", "Frank Herbert", lookup_cache_dir=None),
            [{"id": "dune"}],
        )
        sleep.assert_called_once_with(0.0)
        self.assertEqual(get.call_count, 2)

    @patch("advisor.context.books.knowledge.time.sleep")
    @patch("advisor.context.books.knowledge.random.uniform", side_effect=[1, 2, 4, 8])
    @patch("advisor.context.books.knowledge.requests.get")
    def test_service_unavailable_keeps_exponential_retry(
        self,
        get,
        uniform,
        sleep,
    ):
        unavailable = Mock(status_code=503, headers={})
        success = Mock(status_code=200)
        success.json.return_value = {"items": []}
        get.side_effect = [unavailable, unavailable, unavailable, unavailable, success]

        self.assertEqual(
            _google_books_candidates("Dune", "Frank Herbert", lookup_cache_dir=None),
            [],
        )
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list],
            [1, 2, 4, 8],
        )
        self.assertEqual(
            [call.args for call in uniform.call_args_list],
            [(0.5, 1.5), (1.0, 3.0), (2.0, 6.0), (4.0, 12.0)],
        )

    @patch("advisor.context.books.knowledge.time.sleep")
    @patch("advisor.context.books.knowledge.requests.get")
    def test_exhausted_rate_limit_raises_a_sanitized_failure(
        self,
        get,
        _sleep,
    ):
        get.return_value = Mock(status_code=429, headers={})

        with self.assertRaises(ExternalDependencyError) as raised:
            _google_books_candidates("Dune", "Frank Herbert", lookup_cache_dir=None)

        message = str(raised.exception)
        self.assertEqual(
            message,
            "Google Books request failed for 'Dune' by 'Frank Herbert' with status 429 after 6 attempts",
        )
        self.assertNotIn("key=", message)
        self.assertNotIn(GOOGLE_BOOKS_URL, message)

    @patch("advisor.context.books.knowledge.time.sleep")
    @patch("advisor.context.books.knowledge.requests.get")
    def test_service_unavailable_aborts_without_a_title_only_fallback(
        self, get, _sleep,
    ):
        get.return_value = Mock(status_code=503, headers={})

        with self.assertRaisesRegex(ExternalDependencyError, "status 503"):
            _google_books_candidates(
                "Die Like an Eagle", "Donna Andrews", lookup_cache_dir=None
            )

        self.assertEqual(get.call_count, 6)
        self.assertTrue(all(
            call.kwargs["params"]["q"]
            == 'intitle:"Die Like an Eagle" inauthor:"Donna Andrews"'
            for call in get.call_args_list
        ))

    @patch("advisor.context.books.knowledge.requests.get")
    def test_successful_lookup_is_reused_from_the_persistent_cache(self, get):
        success = Mock(status_code=200)
        success.json.return_value = {"items": [{"id": "dune"}]}
        get.return_value = success

        with tempfile.TemporaryDirectory() as directory:
            first = _google_books_candidates(
                "Dune", "Frank Herbert", lookup_cache_dir=directory
            )
            second = _google_books_candidates(
                "Dune", "Frank Herbert", lookup_cache_dir=directory
            )

        self.assertEqual(first, [{"id": "dune"}])
        self.assertEqual(second, first)
        self.assertEqual(get.call_count, 1)

    @patch("advisor.context.books.knowledge._open_library_candidates")
    @patch("advisor.context.books.knowledge._google_books_candidates", return_value=[])
    def test_google_books_empty_result_uses_open_library(
        self, google_books, open_library,
    ):
        open_library.return_value = [{"id": "openlibrary:/works/OL1W"}]

        candidates, failures = _catalog_candidates(
            "Die Like an Eagle", "Donna Andrews", lookup_cache_dir=None
        )

        self.assertEqual(candidates, [{"id": "openlibrary:/works/OL1W"}])
        self.assertEqual(failures, [])
        google_books.assert_called_once()
        open_library.assert_called_once_with("Die Like an Eagle", "Donna Andrews")

    @patch("advisor.context.books.knowledge._open_library_candidates")
    @patch(
        "advisor.context.books.knowledge._google_books_candidates",
        side_effect=ExternalDependencyError("Google Books unavailable"),
    )
    def test_google_books_failure_aborts_without_open_library(
        self, _google_books, open_library,
    ):
        with self.assertRaisesRegex(ExternalDependencyError, "Google Books unavailable"):
            _catalog_candidates("Dune", "Frank Herbert", lookup_cache_dir=None)
        open_library.assert_not_called()

    @patch("advisor.context.books.knowledge._open_library_candidates")
    @patch("advisor.context.books.knowledge._google_books_candidates", return_value=[])
    def test_open_library_failure_aborts(self, _google_books, open_library):
        open_library.side_effect = ExternalDependencyError("Open Library unavailable")
        with self.assertRaisesRegex(ExternalDependencyError, "Open Library unavailable"):
            _catalog_candidates("Dune", "Frank Herbert", lookup_cache_dir=None)

    def test_google_cache_key_is_source_scoped(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _persistent_lookup_cache_path("Dune", "Frank Herbert", directory)
            old_identity = json.dumps(
                {"title": "Dune", "author": "Frank Herbert"},
                ensure_ascii=False, sort_keys=True,
            )
            old_path = Path(directory) / f"{sha256(old_identity.encode()).hexdigest()}.json"
        self.assertNotEqual(path, old_path)

    def test_google_cache_key_is_versioned_by_the_lookup_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            original = _persistent_lookup_cache_path(
                "Dune", "Frank Herbert", directory,
            )
            changes = (
                patch.object(
                    knowledge_module, "GOOGLE_BOOKS_URL",
                    "https://catalog.example.test/volumes",
                ),
                patch.object(knowledge_module, "GOOGLE_BOOKS_MAX_RESULTS", 10),
                patch.object(
                    knowledge_module,
                    "GOOGLE_BOOKS_LOOKUP_PROTOCOL_VERSION",
                    "title_author_google_books_v2",
                ),
                patch.object(knowledge_module, "GOOGLE_BOOKS_RETRY_DELAYS", (1, 2)),
            )
            for change in changes:
                with change:
                    self.assertNotEqual(
                        original,
                        _persistent_lookup_cache_path(
                            "Dune", "Frank Herbert", directory,
                        ),
                    )
            self.assertNotEqual(
                original,
                _persistent_lookup_cache_path(
                    "Dune", "Frank Herbert", directory, max_retries=2,
                ),
            )

    @patch("advisor.context.books.knowledge._llm_knowledge")
    @patch("advisor.context.books.knowledge._catalog_candidates")
    def test_external_catalog_failure_aborts_before_librarian_knowledge(
        self,
        catalog_candidates,
        llm,
    ):
        catalog_candidates.side_effect = ExternalDependencyError("status 503")

        with self.assertRaisesRegex(ExternalDependencyError, "status 503"):
            get_book_knowledge("Dune", "Frank Herbert", model="example/model")
        llm.assert_not_called()

    @patch("advisor.context.books.knowledge._llm_knowledge")
    @patch("advisor.context.books.knowledge._catalog_candidates")
    def test_uses_explicitly_validated_candidate_not_first_result(self, candidates, llm):
        candidates.return_value = ([
            {"id": "wrong", "volumeInfo": {
                "title": "Dune Messiah", "authors": ["Frank Herbert"],
                "publisher": "First publisher",
            }},
            {"id": "right", "volumeInfo": {
                "title": "Dune", "authors": ["Frank Herbert"],
                "publisher": "Selected publisher", "language": "en",
            }},
        ], [])
        llm.return_value = knowledge_response()

        result = get_book_knowledge("Dune", "Frank Herbert", model="example/model")

        self.assertEqual(result["external_metadata"]["catalog_id"], "right")
        self.assertEqual(result["effective_metadata"]["publisher"], "Selected publisher")
        self.assertEqual(
            [item["catalog_id"] for item in result["catalog_candidates"]],
            ["wrong", "right"],
        )
        self.assertEqual(result["requested_identity"]["edition_hint"], None)

    @patch("advisor.context.books.knowledge._llm_knowledge")
    @patch("advisor.context.books.knowledge._catalog_candidates", return_value=([], []))
    def test_unresolved_identity_stops_preparation(self, _candidates, llm):
        unresolved = knowledge_response(None)
        unresolved["identity"].update({
            "status": "UNRESOLVED",
            "source": "LIBRARIAN_KNOWLEDGE",
            "resolved_title": None,
            "resolved_author": None,
        })
        llm.return_value = unresolved

        with self.assertRaisesRegex(ValueError, "could not be resolved"):
            get_book_knowledge("Dune", "Frank Herbert", model="example/model")


class ParseKnowledgeResponseTests(unittest.TestCase):
    def test_accepts_selected_candidate(self):
        payload = knowledge_response()
        self.assertEqual(
            _parse_knowledge_response(json.dumps(payload), {"right": "GOOGLE_BOOKS"}), payload
        )

    def test_rejects_google_source_without_selected_candidate(self):
        payload = knowledge_response(None)
        with self.assertRaisesRegex(ValueError, "requires a selected candidate"):
            _parse_knowledge_response(json.dumps(payload), {"right": "GOOGLE_BOOKS"})

    def test_rejects_unsupplied_candidate(self):
        with self.assertRaisesRegex(ValueError, "was not supplied"):
            _parse_knowledge_response(
                json.dumps(knowledge_response()), {"other": "GOOGLE_BOOKS"}
            )

    def test_accepts_open_library_candidate_with_matching_provenance(self):
        payload = knowledge_response("openlibrary:/works/OL1W", "OPEN_LIBRARY")
        self.assertEqual(
            _parse_knowledge_response(
                json.dumps(payload), {"openlibrary:/works/OL1W": "OPEN_LIBRARY"}
            ),
            payload,
        )


if __name__ == "__main__":
    unittest.main()
