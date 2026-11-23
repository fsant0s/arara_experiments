import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.context.books.constraints import (
    BOOK_CONSTRAINT_ASSESSMENT_PROMPT,
    assess_book_constraint_violations,
)


def response(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def book(book_id, language, supplemental_language=None):
    return {
        "book_id": book_id,
        "title": f"Book {book_id}",
        "author": "Author",
        "metadata": {
            "external_metadata": {
                "language": language,
                "description": "Book knowledge",
            },
            "supplemental_knowledge": {
                "language": supplemental_language,
                "description": "Supplemental book knowledge",
            },
        },
    }


def assessment(book_id, outcome, evidence):
    return {
        "book_id": book_id,
        "assessments": [{
            "constraint": "language",
            "outcome": outcome,
            "book_evidence": evidence,
        }],
    }


def external_evidence(book_id, option_id):
    return {
        "source": "EXTERNAL_METADATA",
        "evidence_option_id": f"{book_id}_E{option_id}",
    }


class BookConstraintAssessmentTests(unittest.TestCase):
    def test_prompt_requires_evidenced_mismatch_and_unknown(self):
        self.assertIn("MISMATCH requires book_evidence", BOOK_CONSTRAINT_ASSESSMENT_PROMPT)
        self.assertIn("UNKNOWN", BOOK_CONSTRAINT_ASSESSMENT_PROMPT)

    @patch("advisor.context.books.constraints.create_llm_client")
    def test_records_match_mismatch_and_unknown(self, openai):
        openai.return_value.chat.completions.create = MagicMock(
            return_value=response(json.dumps({
                "books": [
                    assessment("B01", "MATCH", {
                        **external_evidence("B01", 2),
                    }),
                    assessment("B02", "MISMATCH", {
                        **external_evidence("B02", 2),
                    }),
                    assessment("B03", "UNKNOWN", None),
                ],
            }))
        )

        result = assess_book_constraint_violations(
            [book("B01", "pt"), book("B02", "en"), book("B03", None)],
            {"language": "Portuguese"},
            model="example/advisor",
            query_constraint_evidence={"language": "in Portuguese"},
        )

        self.assertEqual(
            [item["advisor_constraint_violations"] for item in result],
            [[], ["language"], []],
        )
        self.assertEqual(
            result[2]["constraint_assessments"][0]["outcome"],
            "UNKNOWN",
        )
        self.assertEqual(
            result[1]["constraint_assessments"][0]["book_evidence"],
            {
                "source": "EXTERNAL_METADATA",
                "field": "language",
                "kind": "VERBATIM_QUOTE",
                "support": "en",
            },
        )
        create = openai.return_value.chat.completions.create
        self.assertEqual(create.call_count, 1)
        payload = json.loads(create.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(payload["query_constraint_evidence"], {
            "language": "in Portuguese",
        })

    @patch("advisor.context.books.constraints.create_llm_client")
    def test_retries_a_mismatch_without_verifiable_evidence(self, openai):
        openai.return_value.chat.completions.create = MagicMock(
            side_effect=[
                response(json.dumps({
                    "books": [assessment("B01", "MISMATCH", None)],
                })),
                response(json.dumps({
                    "books": [assessment("B01", "UNKNOWN", None)],
                })),
            ]
        )

        result = assess_book_constraint_violations(
            [book("B01", "pt")],
            {"language": "Portuguese"},
            model="example/advisor",
        )

        self.assertEqual(result[0]["advisor_constraint_violations"], [])
        self.assertEqual(
            openai.return_value.chat.completions.create.call_count,
            2,
        )

    @patch("advisor.context.books.constraints.create_llm_client")
    def test_retries_evidence_that_is_not_copied_from_knowledge(self, openai):
        openai.return_value.chat.completions.create = MagicMock(
            side_effect=[
                response(json.dumps({
                    "books": [assessment(
                        "B01",
                        "MISMATCH",
                        {
                            "source": "EXTERNAL_METADATA",
                            "evidence_option_id": "unknown",
                        },
                    )],
                })),
                response(json.dumps({
                    "books": [assessment("B01", "UNKNOWN", None)],
                })),
            ]
        )

        result = assess_book_constraint_violations(
            [book("B01", "en")],
            {"language": "Portuguese"},
            model="example/advisor",
        )

        self.assertEqual(result[0]["advisor_constraint_violations"], [])

    @patch("advisor.context.books.constraints.create_llm_client")
    def test_title_cannot_justify_a_constraint_violation(self, openai):
        article = book("B01", "en")
        article["title"] = "Articles of the Federation"
        article["metadata"]["external_metadata"]["title"] = article["title"]
        openai.return_value.chat.completions.create = MagicMock(
            side_effect=[
                response(json.dumps({
                    "books": [assessment(
                        "B01",
                        "MISMATCH",
                        {
                            "source": "EXTERNAL_METADATA",
                            "evidence_option_id": "unknown",
                        },
                    )],
                })),
                response(json.dumps({
                    "books": [assessment("B01", "UNKNOWN", None)],
                })),
            ]
        )

        result = assess_book_constraint_violations(
            [article],
            {"language": "Portuguese"},
            model="example/advisor",
        )

        self.assertEqual(result[0]["advisor_constraint_violations"], [])
        self.assertEqual(
            openai.return_value.chat.completions.create.call_count,
            2,
        )

    @patch("advisor.context.books.constraints.create_llm_client")
    def test_accepts_librarian_judgment_grounded_in_supplemental_knowledge(self, openai):
        openai.return_value.chat.completions.create = MagicMock(
            return_value=response(json.dumps({
                "books": [assessment("B01", "MISMATCH", {
                    "source": "SUPPLEMENTAL_KNOWLEDGE",
                    "field": "language",
                    "kind": "LIBRARIAN_JUDGMENT",
                    "support": "The supplied librarian record identifies the work as English-language.",
                })],
            }))
        )

        result = assess_book_constraint_violations(
            [book("B01", None, supplemental_language="English")],
            {"language": "Portuguese"},
            model="example/advisor",
        )

        self.assertEqual(result[0]["advisor_constraint_violations"], ["language"])

    @patch("advisor.context.books.constraints.create_llm_client")
    def test_accepts_page_count_as_single_field_format_evidence(self, openai):
        short_book = book("B01", None)
        short_book["metadata"]["supplemental_knowledge"]["page_count"] = 32
        openai.return_value.chat.completions.create = MagicMock(
            return_value=response(json.dumps({
                "books": [{
                    "book_id": "B01",
                    "assessments": [{
                        "constraint": "format",
                        "outcome": "MATCH",
                        "book_evidence": {
                            "source": "SUPPLEMENTAL_KNOWLEDGE",
                            "field": "page_count",
                            "kind": "LIBRARIAN_JUDGMENT",
                            "support": (
                                "The declared page_count is 32 pages, so this is "
                                "a short work."
                            ),
                        },
                    }],
                }],
            }))
        )

        result = assess_book_constraint_violations(
            [short_book],
            {"format": "short read"},
            model="example/advisor",
        )

        assessment = result[0]["constraint_assessments"][0]
        self.assertEqual(assessment["outcome"], "MATCH")
        self.assertEqual(assessment["book_evidence"]["field"], "page_count")

    @patch("advisor.context.books.constraints.create_llm_client")
    def test_without_constraints_skips_the_llm(self, openai):
        result = assess_book_constraint_violations(
            [book("B01", "pt")], {}, model="example/advisor"
        )

        openai.assert_not_called()
        self.assertEqual(result[0]["advisor_constraint_violations"], [])
        self.assertEqual(result[0]["constraint_assessments"], [])


if __name__ == "__main__":
    unittest.main()
