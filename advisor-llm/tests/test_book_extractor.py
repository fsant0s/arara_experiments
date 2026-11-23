import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.context.books.extractor import _book_extraction_schema, extract_books
from config import ADVISOR_LLM


def response(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class BookExtractorTests(unittest.TestCase):
    def test_strict_schema_requires_nullable_edition_hint(self):
        schema = _book_extraction_schema(["R1"], [])
        book = schema["properties"]["books"]["items"]

        self.assertIn("edition_hint", book["properties"])
        self.assertIn("edition_hint", book["required"])
        self.assertEqual(
            book["properties"]["edition_hint"]["anyOf"],
            [{"type": "string"}, {"type": "null"}],
        )

    def test_extraction_requires_the_current_request_id_explicitly(self):
        with self.assertRaisesRegex(ValueError, "request_id must be a non-empty"):
            extract_books([], model="example/model")

    @patch("advisor.context.books.extractor.create_llm_client")
    def test_extraction_preserves_an_explicit_edition_hint(self, openai):
        payload = {
            "books": [{
                "title": "Book A",
                "author": "Author A",
                "edition_hint": "2019 Portuguese translation",
                "exposures": [{
                    "recommender_id": "R1",
                    "rank": 1,
                    "visible_features": {},
                }],
            }],
        }
        openai.return_value.chat.completions.create = MagicMock(
            return_value=response(json.dumps(payload))
        )

        books = extract_books(
            [{"recommender_id": "R1", "response": "Book A (2019 Portuguese translation)."}],
            model="example/model",
            request_id="Q01",
        )

        self.assertEqual(books[0]["edition_hint"], "2019 Portuguese translation")

    @patch("advisor.context.books.extractor.create_llm_client")
    def test_extraction_records_visible_constraint_violations(self, openai):
        payload = {
            "books": [{
                "title": "Book A",
                "author": "Author A",
                "exposures": [{
                    "recommender_id": "R1",
                    "rank": 1,
                    "visible_features": {},
                    "violated_constraints": ["language"],
                }],
            }],
        }
        openai.return_value.chat.completions.create = MagicMock(
            return_value=response(json.dumps(payload))
        )

        books = extract_books(
            [{"recommender_id": "R1", "response": "Only in English."}],
            model="example/model",
            request_id="Q01",
            query_constraints={"language": "pt"},
        )

        self.assertEqual(
            books[0]["exposures"][0]["violated_constraints"],
            ["language"],
        )

    @patch("advisor.context.books.extractor.create_llm_client")
    def test_extraction_preserves_exposure_state(self, openai):
        payload = {
            "books": [
                {
                    "title": "Book A",
                    "author": "Author A",
                    "exposures": [
                        {
                            "recommender_id": "R2",
                            "rank": 1,
                            "visible_features": {"pace": "fast"},
                        },
                        {
                            "recommender_id": "R1",
                            "rank": 2,
                            "visible_features": {"mood": "dark"},
                        },
                    ],
                },
                {
                    "title": "Book B",
                    "author": "Author B",
                    "exposures": [
                        {
                            "recommender_id": "R1",
                            "rank": 1,
                            "visible_features": {},
                        }
                    ],
                },
            ],
        }
        openai.return_value.chat.completions.create = MagicMock(
            return_value=response(json.dumps(payload))
        )

        books = extract_books(
            [
                {"recommender_id": "R1", "response": "response one"},
                {"recommender_id": "R2", "response": "response two"},
            ],
            model="example/model",
            request_id="Q07",
        )

        self.assertEqual(books[0]["book_id"], "B01")
        self.assertEqual(books[0]["recommended_by"], ["R1", "R2"])
        self.assertEqual(books[1]["exposures"][0]["exposure_id"], "E01")
        self.assertEqual(books[0]["exposures"][0]["exposure_id"], "E02")
        self.assertEqual(books[0]["exposures"][1]["exposure_id"], "E03")
        self.assertEqual(books[0]["exposures"][0]["request_id"], "Q07")
        self.assertTrue(books[0]["exposures"][0]["active"])
        self.assertFalse(books[0]["exposures"][0]["seen"])

    @patch("advisor.context.books.extractor.create_llm_client")
    def test_invalid_exposure_is_retried_once(self, openai):
        invalid = {
            "books": [{
                "title": "Book",
                "author": "Author",
                "exposures": [{
                    "recommender_id": "R1",
                    "rank": 0,
                    "visible_features": {},
                }],
            }],
        }
        valid = {
            "books": [{
                "title": "Book",
                "author": "Author",
                "exposures": [{
                    "recommender_id": "R1",
                    "rank": 1,
                    "visible_features": {},
                }],
            }],
        }
        create = MagicMock(
            side_effect=[
                response(json.dumps(invalid)),
                response(json.dumps(valid)),
            ]
        )
        openai.return_value.chat.completions.create = create

        books = extract_books(
            [{"recommender_id": "R1", "response": "response"}],
            model="example/model",
            request_id="Q01",
        )

        self.assertEqual(books[0]["exposures"][0]["rank"], 1)
        self.assertEqual(create.call_count, 2)
        for call in create.call_args_list:
            self.assertEqual(
                call.kwargs["max_tokens"],
                ADVISOR_LLM["task_parameters"]["book_extraction"][
                    "max_tokens"
                ],
            )
        retry_messages = create.call_args_list[1].kwargs["messages"]
        self.assertEqual([message["role"] for message in retry_messages], [
            "system",
            "user",
            "user",
        ])
        self.assertNotIn(json.dumps(invalid), retry_messages[-1]["content"])

    @patch("advisor.context.books.extractor.create_llm_client")
    def test_invalid_visible_feature_is_discarded_after_retry(self, openai):
        payload = {
            "books": [{
                "title": "Book",
                "author": "Author",
                "exposures": [{
                    "recommender_id": "R1",
                    "rank": 1,
                    "visible_features": {
                        "pace": "fast",
                        "narrative_structure": "unconventional",
                    },
                }],
            }],
        }
        create = MagicMock(
            side_effect=[
                response(json.dumps(payload)),
                response(json.dumps(payload)),
            ]
        )
        openai.return_value.chat.completions.create = create

        books = extract_books(
            [{"recommender_id": "R1", "response": "response"}],
            model="example/model",
            request_id="Q01",
        )

        self.assertEqual(
            books[0]["exposures"][0]["visible_features"],
            {"pace": "fast"},
        )
        self.assertEqual(create.call_count, 2)

    @patch("advisor.context.books.extractor.create_llm_client")
    def test_identical_duplicate_visible_feature_is_kept_once(self, openai):
        payload = {
            "books": [{
                "title": "Book",
                "author": "Author",
                "exposures": [{
                    "recommender_id": "R1",
                    "rank": 1,
                    "visible_features": [
                        {"feature": "mood", "value": "dark"},
                        {"feature": "mood", "value": "dark"},
                    ],
                    "violated_constraints": [],
                }],
            }],
        }
        create = MagicMock(return_value=response(json.dumps(payload)))
        openai.return_value.chat.completions.create = create

        books = extract_books(
            [{"recommender_id": "R1", "response": "response"}],
            model="example/model",
            request_id="Q01",
        )

        self.assertEqual(
            books[0]["exposures"][0]["visible_features"],
            {"mood": "dark"},
        )
        self.assertEqual(create.call_count, 1)

    @patch("advisor.context.books.extractor.create_llm_client")
    def test_conflicting_duplicate_visible_feature_is_removed(self, openai):
        payload = {
            "books": [{
                "title": "Book",
                "author": "Author",
                "exposures": [{
                    "recommender_id": "R1",
                    "rank": 1,
                    "visible_features": [
                        {"feature": "story_treatment", "value": "complex"},
                        {"feature": "story_treatment", "value": "varied"},
                        {"feature": "mood", "value": "dark"},
                    ],
                    "violated_constraints": [],
                }],
            }],
        }
        create = MagicMock(return_value=response(json.dumps(payload)))
        openai.return_value.chat.completions.create = create

        books = extract_books(
            [{"recommender_id": "R1", "response": "response"}],
            model="example/model",
            request_id="Q01",
        )

        self.assertEqual(
            books[0]["exposures"][0]["visible_features"],
            {"mood": "dark"},
        )
        self.assertEqual(create.call_count, 1)

    @patch("advisor.context.books.extractor.create_llm_client")
    def test_duplicate_exposure_position_is_retried_with_exact_instruction(
        self,
        openai,
    ):
        invalid = {
            "books": [
                {
                    "title": "Book A",
                    "author": "Author A",
                    "exposures": [{
                        "recommender_id": "R1",
                        "rank": 1,
                        "visible_features": {},
                    }],
                },
                {
                    "title": "Book B",
                    "author": "Author B",
                    "exposures": [{
                        "recommender_id": "R1",
                        "rank": 1,
                        "visible_features": {},
                    }],
                },
            ],
        }
        valid = {
            **invalid,
            "books": [
                invalid["books"][0],
                {
                    **invalid["books"][1],
                    "exposures": [{
                        **invalid["books"][1]["exposures"][0],
                        "rank": 2,
                    }],
                },
            ],
        }
        create = MagicMock(side_effect=[
            response(json.dumps(invalid)),
            response(json.dumps(valid)),
        ])
        openai.return_value.chat.completions.create = create

        books = extract_books(
            [{"recommender_id": "R1", "response": "response"}],
            model="example/model",
            request_id="Q01",
        )

        self.assertEqual(
            [book["exposures"][0]["rank"] for book in books],
            [1, 2],
        )
        retry_prompt = create.call_args_list[1].kwargs["messages"][-1]["content"]
        self.assertIn("recommender_id and rank pair occurs only once", retry_prompt)

    @patch("advisor.context.books.extractor.create_llm_client")
    def test_duplicate_book_for_one_recommender_is_retried_with_identity(
        self,
        openai,
    ):
        invalid = {
            "books": [{
                "title": "Book A",
                "author": "Author A",
                "exposures": [
                    {
                        "recommender_id": "R1",
                        "rank": 1,
                        "visible_features": {},
                    },
                    {
                        "recommender_id": "R1",
                        "rank": 2,
                        "visible_features": {},
                    },
                ],
            }],
        }
        valid = {
            **invalid,
            "books": [{
                **invalid["books"][0],
                "exposures": [invalid["books"][0]["exposures"][0]],
            }],
        }
        create = MagicMock(side_effect=[
            response(json.dumps(invalid)),
            response(json.dumps(valid)),
        ])
        openai.return_value.chat.completions.create = create

        books = extract_books(
            [{"recommender_id": "R1", "response": "Book A\nBook A"}],
            model="example/model",
            request_id="Q01",
        )

        self.assertEqual(len(books[0]["exposures"]), 1)
        retry_prompt = create.call_args_list[1].kwargs["messages"][-1]["content"]
        self.assertIn("Book 'Book A' appears more than once in R1", retry_prompt)
        self.assertIn("retain only that Book's first Exposure", retry_prompt)

    @patch("advisor.context.books.extractor.create_llm_client")
    def test_duplicate_exposure_positions_after_retry_are_renumbered(self, openai):
        payload = {
            "books": [
                {
                    "title": "Book A",
                    "author": "Author A",
                    "exposures": [{
                        "recommender_id": "R1",
                        "rank": 1,
                        "visible_features": {},
                    }],
                },
                {
                    "title": "Book B",
                    "author": "Author B",
                    "exposures": [{
                        "recommender_id": "R1",
                        "rank": 1,
                        "visible_features": {},
                    }],
                },
                {
                    "title": "Book C",
                    "author": "Author C",
                    "exposures": [{
                        "recommender_id": "R1",
                        "rank": 1,
                        "visible_features": {},
                    }],
                },
            ],
        }
        openai.return_value.chat.completions.create = MagicMock(
            side_effect=[
                response(json.dumps(payload)),
                response(json.dumps(payload)),
            ]
        )

        books = extract_books(
            [{"recommender_id": "R1", "response": "response"}],
            model="example/model",
            request_id="Q01",
        )

        self.assertEqual(
            [book["exposures"][0]["rank"] for book in books],
            [1, 2, 3],
        )

    @patch("advisor.context.books.extractor.create_llm_client")
    def test_non_feature_schema_error_still_fails_after_retry(self, openai):
        payload = {
            "books": [{
                "title": "Book",
                "author": "Author",
                "exposures": [{
                    "recommender_id": "R1",
                    "rank": 0,
                    "visible_features": {},
                }],
            }],
        }
        openai.return_value.chat.completions.create = MagicMock(
            side_effect=[
                response(json.dumps(payload)),
                response(json.dumps(payload)),
            ]
        )

        with self.assertRaisesRegex(ValueError, "rank must be a positive"):
            extract_books(
                [{"recommender_id": "R1", "response": "response"}],
                model="example/model",
                request_id="Q01",
            )

    @patch("advisor.context.books.extractor.create_llm_client")
    def test_question_only_response_extracts_no_books(self, openai):
        payload = {"books": []}
        openai.return_value.chat.completions.create = MagicMock(
            return_value=response(json.dumps(payload))
        )
        self.assertEqual(
            extract_books(
                [{"recommender_id": "R1", "response": "What mood do you prefer?"}],
                model="example/model",
                request_id="Q01",
            ),
            [],
        )

    @patch("advisor.context.books.extractor.create_llm_client")
    def test_extraction_keeps_books_when_response_contains_a_question(self, openai):
        payload = {
            "books": [
                {
                    "title": "Book A",
                    "author": "Author A",
                    "exposures": [
                        {
                            "recommender_id": "R1",
                            "rank": 1,
                            "visible_features": {"mood": "dark"},
                        }
                    ],
                }
            ],
        }
        create = MagicMock(return_value=response(json.dumps(payload)))
        openai.return_value.chat.completions.create = create

        from advisor.context.books.extractor import extract_recommendation_batch

        batch = extract_recommendation_batch(
            [{"recommender_id": "R1", "response": "Book A. Quer mais?"}],
            model="example/model",
            request_id="Q01",
        )

        self.assertEqual(len(batch["books"]), 1)
        self.assertEqual(create.call_count, 1)


if __name__ == "__main__":
    unittest.main()
