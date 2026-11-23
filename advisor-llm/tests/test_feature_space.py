import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.context.books.extractor import BOOK_EXTRACTION_SYSTEM_PROMPT
from advisor.context.books.profile import BOOK_PROFILING_SYSTEM_PROMPT
from advisor.context.query_context import (
    QUERY_CONTEXT_EXAMPLES,
    QUERY_CONTEXT_EXTRACTION_PROMPT,
)
from feature_space import (
    FEATURE_DEFINITIONS,
    FEATURE_DOMAINS,
    FEATURE_INFERENCE_RULES,
    feature_definitions_text,
)


def normalize(value):
    return " ".join(value.casefold().split())


class FeatureDefinitionTests(unittest.TestCase):
    def test_every_feature_definition_covers_its_canonical_values(self):
        self.assertEqual(set(FEATURE_DEFINITIONS), set(FEATURE_DOMAINS))
        for feature, domain in FEATURE_DOMAINS.items():
            with self.subTest(feature=feature):
                definition = FEATURE_DEFINITIONS[feature]
                self.assertTrue(all(value in definition for value in domain))

    def test_shared_definition_block_is_in_all_text_to_feature_prompts(self):
        block = feature_definitions_text()
        self.assertIn(block, QUERY_CONTEXT_EXTRACTION_PROMPT)
        self.assertIn(block, BOOK_PROFILING_SYSTEM_PROMPT)
        self.assertIn(block, BOOK_EXTRACTION_SYSTEM_PROMPT)
        self.assertIn("Humor alone does not reveal mood.", FEATURE_INFERENCE_RULES)

    def test_synthetic_examples_do_not_reuse_development_requests(self):
        development_queries = []
        for source in ("goodreads", "librarything", "suggestmeabook"):
            path = ROOT / "datasets" / source / "development.jsonl"
            for line in path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                development_queries.append(normalize(
                    f"{record.get('title', '')}\n\n{record['text']}"
                ))
        for example, _ in QUERY_CONTEXT_EXAMPLES:
            with self.subTest(example=example):
                self.assertFalse(any(
                    normalize(example) in query for query in development_queries
                ))
