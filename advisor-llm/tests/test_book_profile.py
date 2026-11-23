import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.context.books.profile import BOOK_PROFILE_SCHEMA, profile_book
from advisor.context.books.errors import EnvironmentContentError
from feature_space import FEATURE_DOMAINS


def knowledge_record():
    return {
        "identity": {"status": "MATCHED"},
        "external_metadata": {
            "description": "External fact.",
            "categories": ["Mystery", "Fiction"],
        },
        "supplemental_knowledge": {"description": "Knowledge evidence."},
    }


def supplemental_features():
    return [
        {
            "feature": feature,
            "value": values[0],
            "evidence": {
                "source": "SUPPLEMENTAL_KNOWLEDGE",
                "field": "description",
                "kind": "LIBRARIAN_JUDGMENT",
                "support": "The description supports this classification.",
            },
        }
        for feature, values in FEATURE_DOMAINS.items()
    ]


class BookProfileTests(unittest.TestCase):
    def test_schema_binds_evidence_shape_to_its_source(self):
        evidence = BOOK_PROFILE_SCHEMA["properties"]["features"]["items"][
            "properties"
        ]["evidence"]["anyOf"]
        self.assertEqual(
            evidence[0]["properties"]["source"]["enum"],
            ["EXTERNAL_METADATA"],
        )
        self.assertIn("evidence_option_id", evidence[0]["properties"])
        self.assertNotIn("support", evidence[0]["properties"])
        self.assertEqual(
            evidence[1]["properties"]["source"]["enum"],
            ["SUPPLEMENTAL_KNOWLEDGE"],
        )
        self.assertEqual(
            evidence[1]["properties"]["kind"]["enum"],
            ["LIBRARIAN_JUDGMENT"],
        )

    @patch("advisor.context.books.profile.create_llm_client")
    def test_profile_records_evidence_for_every_canonical_feature(self, openai):
        features = supplemental_features()
        response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps({"features": features}))
        )])
        create = MagicMock(return_value=response)
        openai.return_value.chat.completions.create = create

        result = profile_book(
            {"book_id": "B01", "title": "Book", "author": "Author"},
            knowledge_record(), model="example/model",
        )

        self.assertEqual(
            result["features"],
            {feature: values[0] for feature, values in FEATURE_DOMAINS.items()},
        )
        self.assertEqual(set(result["feature_evidence"]), set(FEATURE_DOMAINS))
        self.assertEqual(create.call_count, 1)
        schema = create.call_args.kwargs["response_format"]["json_schema"]["schema"]
        supplemental = schema["properties"]["features"]["items"]["properties"]["evidence"]["anyOf"][1]
        self.assertEqual(
            supplemental["properties"]["field"],
            {"type": "string", "enum": ["description"]},
        )

    @patch("advisor.context.books.profile.create_llm_client")
    def test_profile_accepts_supplemental_librarian_judgment(self, openai):
        features = supplemental_features()
        features[0]["evidence"]["support"] = (
            "A non-verbatim interpretation of the description."
        )
        response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps({"features": features}))
        )])
        openai.return_value.chat.completions.create = MagicMock(return_value=response)

        result = profile_book(
            {"book_id": "B01", "title": "Book", "author": "Author"},
            knowledge_record(), model="example/model",
        )

        self.assertEqual(result["features"], {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        })
        self.assertEqual(openai.return_value.chat.completions.create.call_count, 1)

    @patch("advisor.context.books.profile.create_llm_client")
    def test_profile_resolves_external_evidence_option_to_verbatim_evidence(self, openai):
        features = supplemental_features()
        features[0]["evidence"] = {
            "source": "EXTERNAL_METADATA",
            "evidence_option_id": "E1",
        }
        response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps({"features": features}))
        )])
        openai.return_value.chat.completions.create = MagicMock(return_value=response)

        result = profile_book(
            {"book_id": "B01", "title": "Book", "author": "Author"},
            knowledge_record(), model="example/model",
        )

        self.assertEqual(result["feature_evidence"]["pace"], {
            "source": "EXTERNAL_METADATA",
            "field": "categories",
            "kind": "VERBATIM_QUOTE",
            "support": "Mystery",
        })

    @patch("advisor.context.books.profile.create_llm_client")
    def test_profile_rejects_unknown_external_evidence_option(self, openai):
        features = [
            {
                "feature": feature,
                "value": values[0],
                "evidence": {
                    "source": "EXTERNAL_METADATA",
                    "evidence_option_id": "unknown",
                },
            }
            for feature, values in FEATURE_DOMAINS.items()
        ]
        response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps({"features": features}))
        )])
        openai.return_value.chat.completions.create = MagicMock(return_value=response)

        with self.assertRaisesRegex(EnvironmentContentError, "failed after three attempts"):
            profile_book(
                {"book_id": "B01", "title": "Book", "author": "Author"},
                knowledge_record(), model="example/model",
            )

        self.assertEqual(openai.return_value.chat.completions.create.call_count, 3)


if __name__ == "__main__":
    unittest.main()
