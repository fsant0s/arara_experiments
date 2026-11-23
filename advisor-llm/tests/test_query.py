import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.context.query_context import (
    QUERY_CONTEXT_EXTRACTION_PROMPT,
    QUERY_CONTEXT_SCHEMA,
    QueryContextSemanticError,
    QueryContextTechnicalError,
    _query_cache_path,
    _validate_structured_output_schema,
    _validate_context,
    extract_query_context,
)
from completion import capture_cache_usage
from feature_space import FEATURE_DOMAINS, feature_definitions_text


# Goodreads development request 24893092 (seed 42) and both extractor outputs
# recorded on 2026-11-13: the union-of-values schema let storyline take values
# from story_treatment/narrative_structure, and the validator rejected both.
RECORDED_QUERY = (
    "Book recs that arnt predictable\n\nI am looking for a romance book preferably that is a "
    "very unique and not predictable. For example I loved the 7 year switch as it was nothing "
    "like I had ever read before it was exciting and fun. If you have any recommendations I "
    "would love to give them a go."
)
RECORDED_OUTPUTS = (
    '{"constraints":[{"name":"genre","value":"romance","evidence":"preferably that is a very '
    'unique and not predictable. For example I loved the 7 year switch"},{"name":"audience",'
    '"value":"general","evidence":"Book recs that arnt predictable"}],"revealed_preferences":'
    '[{"feature":"storyline","values":["complex","unconventional","varied"]},{"feature":'
    '"story_treatment","values":["unconventional","varied"]}]}',
    '{"constraints":[{"name":"genre","value":"romance","evidence":"preferably that is a very '
    'unique and not predictable. For example I loved the 7 year switch"}],"revealed_preferences":'
    '[{"feature":"story_treatment","values":["unconventional","varied"]},{"feature":"storyline",'
    '"values":["complex","unconventional","varied"]}]}',
)
ALL_VALUES = sorted({value for values in FEATURE_DOMAINS.values() for value in values})


def context(constraints, preferences):
    preferences = [
        {
            **preference,
            "excluded_values": preference.get(
                "excluded_values",
                [
                    {"value": value, "evidence": preference.get("evidence", "")}
                    for value in FEATURE_DOMAINS[preference["feature"]]
                    if value not in preference["values"]
                ],
            ),
        }
        for preference in preferences
    ]
    return json.dumps({
        "constraints": constraints,
        "revealed_preferences": preferences,
    })


class QueryTests(unittest.TestCase):
    @patch("advisor.context.query_context.create_llm_client")
    def test_query_cache_reuses_validated_context(self, openai):
        create = MagicMock(return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=context(
                [{
                    "name": "genre",
                    "value": "thriller",
                    "evidence": "Recommend thrillers",
                }],
                [],
            )))]
        ))
        openai.return_value.chat.completions.create = create
        cache_events = []
        with tempfile.TemporaryDirectory() as directory:
            with capture_cache_usage(cache_events):
                first = extract_query_context(
                    "Recommend thrillers.", model="example/model", cache_dir=directory
                )
                second = extract_query_context(
                    "Recommend thrillers.", model="example/model", cache_dir=directory
                )

        self.assertEqual(first, second)
        self.assertEqual(create.call_count, 1)
        self.assertEqual(cache_events, [
            {"cache": "query_context", "hit": False},
            {"cache": "query_context", "hit": True},
        ])

    @patch("advisor.context.query_context.create_llm_client")
    def test_invalid_query_cache_is_an_error_not_a_silent_reextraction(self, openai):
        with tempfile.TemporaryDirectory() as directory:
            cache_path = _query_cache_path(
                "Recommend thrillers.", "example/model", directory,
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text("not json", encoding="utf-8")

            with self.assertRaisesRegex(QueryContextTechnicalError, "Cached query context"):
                extract_query_context(
                    "Recommend thrillers.", model="example/model", cache_dir=directory,
                )

        openai.return_value.chat.completions.create.assert_not_called()

    @patch("advisor.context.query_context.create_llm_client")
    def test_extracts_evidenced_constraint_and_preference(self, openai):
        raw = context(
            [{"name": "language", "value": "pt", "evidence": "em português"}],
            [
                {"feature": "pace", "values": ["fast"], "evidence": "rápido"},
                {"feature": "mood", "values": ["light", "neutral"], "evidence": "não sombrio"},
            ],
        )
        openai.return_value.chat.completions.create = MagicMock(
            return_value=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=raw))]
            )
        )

        query = "Quero um livro rápido, mas não sombrio, em português para aprender GRPO."
        extracted = extract_query_context(query, model="example/model")

        self.assertEqual(extracted, {
            "constraints": {"language": "pt"},
            "constraint_evidence": {"language": "em português"},
            "revealed_preferences": {
                "pace": ["fast"],
                "mood": ["light", "neutral"],
            },
            "revealed_preference_evidence": {
                "pace": "rápido",
                "mood": "não sombrio",
            },
            "revealed_preference_exclusion_evidence": {
                "pace": {"slow": "rápido", "moderate": "rápido"},
                "mood": {"dark": "não sombrio"},
            },
        })
        prompt = openai.return_value.chat.completions.create.call_args.kwargs[
            "messages"
        ][0]["content"]
        self.assertIn("merely desired condition", prompt)
        self.assertIn("contiguous quote", prompt)
        self.assertIn("evidence must include every genre component", prompt)
        self.assertIn("title of a cited work", prompt)
        self.assertIn("for any constraint name", prompt)
        self.assertIn("target readership", prompt)
        self.assertIn("`genre` or `excluded_genre`", prompt)
        self.assertIn("reading habits or circumstances", prompt)
        self.assertIn("experience of the recommended Book", prompt)
        self.assertIn("Apply this decision procedure", prompt)
        self.assertIn("Synthetic examples:", prompt)
        self.assertIn(feature_definitions_text(), prompt)

    def test_post_title_can_support_an_explicit_genre(self):
        query = "Horror Stories\n\nAny horror books?"
        extracted = _validate_context(json.loads(context(
            [{"name": "genre", "value": "horror", "evidence": "Horror Stories"}],
            [],
        )), query)
        self.assertEqual(extracted["constraints"], {"genre": "horror"})

    def test_evidence_with_case_only_normalization_is_recovered_from_the_query(self):
        query = "Funny fiction for morose adult?\n\nPlease recommend fiction."
        extracted = _validate_context(json.loads(context(
            [{
                "name": "genre", "value": "fiction",
                "evidence": "funny fiction for morose adult?",
            }],
            [],
        )), query)
        self.assertEqual(
            extracted["constraint_evidence"],
            {"genre": "Funny fiction for morose adult?"},
        )

    def test_evidence_with_changed_words_is_not_recovered(self):
        with self.assertRaisesRegex(ValueError, "contiguous quote"):
            _validate_context(json.loads(context(
                [{
                    "name": "genre", "value": "fiction",
                    "evidence": "Terror fiction for morose adult?",
                }],
                [],
            )), "Funny fiction for morose adult?\n\nPlease recommend fiction.")

    def test_partial_preference_requires_evidence_for_every_omitted_value(self):
        query = "I do not want a slow book."
        data = json.loads(context([], [{
            "feature": "pace", "values": ["moderate", "fast"],
            "evidence": "do not want a slow book", "excluded_values": [],
        }]))
        with self.assertRaisesRegex(ValueError, "cover exactly the omitted values"):
            _validate_context(data, query)

    @patch("advisor.context.query_context.create_llm_client")
    def test_desired_condition_cannot_support_a_constraint(self, openai):
        raw = context(
            [{
                "name": "audience", "value": "adult",
                "evidence": "would prefer adult books",
            }],
            [],
        )
        openai.return_value.chat.completions.create = MagicMock(side_effect=[
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))]),
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))]),
        ])
        with self.assertRaisesRegex(
            QueryContextSemanticError, "desired condition",
        ):
            extract_query_context("I would prefer adult books.", model="example/model")

    @patch("advisor.context.query_context.create_llm_client")
    def test_missing_preference_exclusions_is_technical(self, openai):
        raw = json.dumps({
            "constraints": [],
            "revealed_preferences": [{
                "feature": "pace", "values": ["fast"], "evidence": "only fast",
            }],
        })
        openai.return_value.chat.completions.create = MagicMock(side_effect=[
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))]),
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))]),
        ])
        with self.assertRaises(QueryContextTechnicalError):
            extract_query_context("I want only fast books.", model="example/model")

    @patch("advisor.context.query_context.create_llm_client")
    def test_invalid_preference_exclusions_are_semantic(self, openai):
        query = "I do not want a slow book."
        cases = {
            "extra": [
                {"value": "slow", "evidence": "do not want a slow book"},
                {"value": "fast", "evidence": "do not want a slow book"},
            ],
            "empty": [{"value": "slow", "evidence": ""}],
            "not_contiguous": [{"value": "slow", "evidence": "not a slow book"}],
            "duplicate": [
                {"value": "slow", "evidence": ""},
                {"value": "slow", "evidence": "do not want a slow book"},
            ],
        }
        for name, excluded_values in cases.items():
            with self.subTest(name=name):
                data = json.loads(context([], [{
                    "feature": "pace", "values": ["moderate", "fast"],
                    "evidence": "do not want a slow book",
                    "excluded_values": excluded_values,
                }]))
                raw = json.dumps(data)
                with self.assertRaisesRegex(
                    ValueError,
                    "excluded values must be unique|cover exactly|exclusion evidence",
                ):
                    _validate_context(data, query)
                openai.return_value.chat.completions.create = MagicMock(side_effect=[
                    SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))]),
                    SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))]),
                ])
                with self.assertRaises(QueryContextSemanticError):
                    extract_query_context(query, model="example/model")

    def test_keeps_genre_and_excluded_genre_as_distinct_constraints(self):
        query = "I want drama, but no thriller or horror."
        extracted = _validate_context(json.loads(context(
            [
                {"name": "genre", "value": "drama", "evidence": "I want drama"},
                {
                    "name": "excluded_genre",
                    "value": "thriller or horror",
                    "evidence": "no thriller or horror",
                },
            ],
            [],
        )), query)

        self.assertEqual(extracted["constraints"], {
            "genre": "drama",
            "excluded_genre": "thriller or horror",
        })
        self.assertIn("excluded_genre", QUERY_CONTEXT_EXTRACTION_PROMPT)

    def test_genre_constraint_accepts_lexical_support_at_a_word_boundary(self):
        query = "Can you suggest some good thrillers?"
        extracted = _validate_context(json.loads(context(
            [{
                "name": "genre", "value": "thriller",
                "evidence": "good thrillers",
            }],
            [],
        )), query)
        self.assertEqual(extracted["constraints"], {"genre": "thriller"})

    def test_genre_constraint_requires_its_value_in_the_evidence(self):
        with self.assertRaisesRegex(ValueError, "lexical support"):
            _validate_context(json.loads(context(
                [{
                    "name": "genre", "value": "romance",
                    "evidence": "very unique and not predictable",
                }],
                [],
            )), "I want a romance that is very unique and not predictable.")

    def test_compound_excluded_genre_requires_every_component_in_the_evidence(self):
        with self.assertRaisesRegex(ValueError, "components must have lexical support"):
            _validate_context(json.loads(context(
                [{
                    "name": "excluded_genre",
                    "value": "thriller or horror",
                    "evidence": "no thriller books",
                }],
                [],
            )), "I want drama but no thriller books.")

    def test_compound_excluded_genre_accepts_components_in_a_contiguous_quote(self):
        query = "I want drama, but no thriller or horror."
        extracted = _validate_context(json.loads(context(
            [{
                "name": "excluded_genre",
                "value": "thriller or horror",
                "evidence": "no thriller or horror",
            }],
            [],
        )), query)
        self.assertEqual(extracted["constraints"], {
            "excluded_genre": "thriller or horror",
        })

    def test_genre_constraint_rejects_a_reading_experience_dimension(self):
        with self.assertRaisesRegex(ValueError, "reading-experience value"):
            _validate_context(json.loads(context(
                [{
                    "name": "excluded_genre", "value": "slow/dense",
                    "evidence": "no slow/dense books",
                }],
                [],
            )), "Please recommend no slow/dense books.")

    def test_genre_constraint_preserves_compound_genres(self):
        query = "I would like dark fantasy."
        extracted = _validate_context(json.loads(context(
            [{
                "name": "genre", "value": "dark fantasy", "evidence": "dark fantasy"}],
            [],
        )), query)
        self.assertEqual(extracted["constraints"], {"genre": "dark fantasy"})

    @patch("advisor.context.query_context.create_llm_client")
    def test_retries_constraint_with_non_query_evidence(self, openai):
        openai.return_value.chat.completions.create = MagicMock(side_effect=[
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=context(
                    [{"name": "genre", "value": "thriller", "evidence": "not present"}],
                    [],
                )
            ))]),
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=context([], []),
            ))]),
        ])

        extracted = extract_query_context(
            "I would prefer a thriller.", model="example/model"
        )

        self.assertEqual(extracted["constraints"], {})
        self.assertEqual(
            openai.return_value.chat.completions.create.call_count,
            2,
        )

    @patch("advisor.context.query_context.create_llm_client")
    def test_rejects_unsupported_or_duplicate_constraint_names(self, openai):
        openai.return_value.chat.completions.create = MagicMock(side_effect=[
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=context(
                    [{"name": "topic", "value": "space", "evidence": "space"}],
                    [],
                )
            ))]),
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=context([], []),
            ))]),
        ])

        extracted = extract_query_context("Recommend books about space.", model="example/model")

        self.assertEqual(extracted["constraints"], {})

    @patch("advisor.context.query_context.create_llm_client")
    def test_preserves_an_informative_preference_subset(self, openai):
        openai.return_value.chat.completions.create = MagicMock(
            return_value=SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=context([], [{
                    "feature": "pace",
                    "values": ["moderate", "fast"],
                    "evidence": "do not want a slow book",
                }]))
            )])
        )

        extracted = extract_query_context(
            "I do not want a slow book.", model="example/model"
        )

        self.assertEqual(extracted, {
            "constraints": {},
            "constraint_evidence": {},
            "revealed_preferences": {"pace": ["moderate", "fast"]},
            "revealed_preference_evidence": {"pace": "do not want a slow book"},
            "revealed_preference_exclusion_evidence": {
                "pace": {"slow": "do not want a slow book"},
            },
        })


def schema_accepts(preferences, constraints=()):
    preferences = [
        {
            **preference,
            "evidence": preference.get("evidence", "evidence"),
            "excluded_values": preference.get(
                "excluded_values",
                [
                    {"value": value, "evidence": "evidence"}
                    for value in FEATURE_DOMAINS.get(preference.get("feature"), ())
                    if value not in preference.get("values", ())
                ],
            ),
        }
        for preference in preferences
    ]
    try:
        _validate_structured_output_schema({
            "constraints": list(constraints),
            "revealed_preferences": list(preferences),
        })
    except ValueError:
        return False
    return True


class QueryContextSchemaTests(unittest.TestCase):
    def test_schema_branches_are_exactly_feature_domains(self):
        branches = QUERY_CONTEXT_SCHEMA["properties"]["revealed_preferences"]["items"]["anyOf"]
        self.assertEqual(
            {
                branch["properties"]["feature"]["enum"][0]: branch["properties"]["values"]["items"]["enum"]
                for branch in branches
            },
            {feature: list(domain) for feature, domain in FEATURE_DOMAINS.items()},
        )
        self.assertTrue(all(len(branch["properties"]["feature"]["enum"]) == 1 for branch in branches))
        self.assertTrue(all(branch["additionalProperties"] is False for branch in branches))

    def test_each_feature_accepts_exactly_its_own_values(self):
        for feature, domain in FEATURE_DOMAINS.items():
            for value in ALL_VALUES:
                with self.subTest(feature=feature, value=value):
                    self.assertEqual(
                        schema_accepts([{"feature": feature, "values": [value]}]),
                        value in domain,
                    )

    def test_values_mixed_across_features_are_rejected(self):
        for preference in (
            {"feature": "storyline", "values": ["complex", "unconventional"], "evidence": "query"},
            {"feature": "pace", "values": ["fast", "dark"], "evidence": "query"},
            {"feature": "narrative_structure", "values": ["linear", "straightforward"], "evidence": "query"},
        ):
            with self.subTest(preference=preference):
                self.assertFalse(schema_accepts([preference]))
                with self.assertRaisesRegex(ValueError, "Invalid revealed preference"):
                    _validate_context(
                        {"constraints": [], "revealed_preferences": [preference]}, "query"
                    )

    def test_recorded_invalid_outputs_are_rejected_by_schema_and_validator(self):
        for raw in RECORDED_OUTPUTS:
            with self.subTest(raw=raw[-80:]):
                self.assertFalse(schema_accepts(
                    json.loads(raw)["revealed_preferences"], json.loads(raw)["constraints"]
                ))
                with self.assertRaises(ValueError):
                    _validate_context(json.loads(raw), RECORDED_QUERY)

    @patch("advisor.context.query_context.create_llm_client")
    def test_recorded_failure_reproduces_after_retry_with_the_feature_schema(self, openai):
        create = MagicMock(side_effect=[
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))])
            for raw in RECORDED_OUTPUTS
        ])
        openai.return_value.chat.completions.create = create

        with self.assertRaisesRegex(QueryContextTechnicalError, "failed after retry"):
            extract_query_context(RECORDED_QUERY, model="example/model")

        self.assertEqual(create.call_count, 2)
        sent = create.call_args_list[0].kwargs["response_format"]["json_schema"]
        self.assertTrue(sent["strict"])
        self.assertEqual(sent["schema"], QUERY_CONTEXT_SCHEMA)

    @patch("advisor.context.query_context.create_llm_client")
    def test_missing_provider_content_after_retry_is_technical(self, openai):
        openai.return_value.chat.completions.create = MagicMock(side_effect=[
            SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=None), finish_reason="stop",
            )]),
            SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=None), finish_reason="stop",
            )]),
        ])

        with self.assertRaisesRegex(QueryContextTechnicalError, "complete structured output"):
            extract_query_context("Recommend a mystery.", model="example/model")

    @patch("advisor.context.query_context.create_llm_client")
    def test_truncated_provider_content_after_retry_is_technical(self, openai):
        openai.return_value.chat.completions.create = MagicMock(side_effect=[
            SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content='{"constraints": []'), finish_reason="length",
            )]),
            SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content='{"constraints": []'), finish_reason="length",
            )]),
        ])

        with self.assertRaisesRegex(QueryContextTechnicalError, "truncated"):
            extract_query_context("Recommend a mystery.", model="example/model")

    @patch("advisor.context.query_context.create_llm_client")
    def test_schema_violation_after_retry_is_technical(self, openai):
        raw = json.dumps({"constraints": [], "revealed_preferences": [], "extra": True})
        openai.return_value.chat.completions.create = MagicMock(side_effect=[
            SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=raw), finish_reason="stop",
            )]),
            SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=raw), finish_reason="stop",
            )]),
        ])

        with self.assertRaises(QueryContextTechnicalError):
            extract_query_context("Recommend a mystery.", model="example/model")

    @patch("advisor.context.query_context.create_llm_client")
    def test_schema_valid_semantic_error_after_retry_is_terminal(self, openai):
        raw = context(
            [{"name": "genre", "value": "slow", "evidence": "slow"}], [],
        )
        openai.return_value.chat.completions.create = MagicMock(side_effect=[
            SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=raw), finish_reason="stop",
            )]),
            SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=raw), finish_reason="stop",
            )]),
        ])

        with self.assertRaises(QueryContextSemanticError):
            extract_query_context("Recommend slow books.", model="example/model")

    @patch("advisor.context.query_context.create_llm_client")
    def test_any_semantic_attempt_keeps_the_q0_terminal(self, openai):
        semantic = context(
            [{"name": "genre", "value": "slow", "evidence": "slow"}], [],
        )
        openai.return_value.chat.completions.create = MagicMock(side_effect=[
            SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=semantic), finish_reason="stop",
            )]),
            SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=None), finish_reason="stop",
            )]),
        ])

        with self.assertRaises(QueryContextSemanticError):
            extract_query_context("Recommend slow books.", model="example/model")

    @patch("advisor.context.query_context.create_llm_client")
    def test_multiple_valid_preferences_and_constraints_are_preserved(self, openai):
        raw = context(
            [{"name": "genre", "value": "romance", "evidence": "I am looking for a romance book"}],
            [
                {"feature": "story_treatment", "values": ["varied", "unconventional"], "evidence": "not predictable"},
                {"feature": "pace", "values": ["moderate", "fast"], "evidence": "exciting and fun"},
                {"feature": "mood", "values": ["dark"], "evidence": "not predictable"},
            ],
        )
        self.assertTrue(schema_accepts(json.loads(raw)["revealed_preferences"], json.loads(raw)["constraints"]))
        openai.return_value.chat.completions.create = MagicMock(
            return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))])
        )

        extracted = extract_query_context(RECORDED_QUERY, model="example/model")

        self.assertEqual(extracted, {
            "constraints": {"genre": "romance"},
            "constraint_evidence": {"genre": "I am looking for a romance book"},
            "revealed_preferences": {
                "story_treatment": ["unconventional", "varied"],
                "pace": ["moderate", "fast"],
                "mood": ["dark"],
            },
            "revealed_preference_evidence": {
                "story_treatment": "not predictable",
                "pace": "exciting and fun",
                "mood": "not predictable",
            },
            "revealed_preference_exclusion_evidence": {
                "story_treatment": {
                    "straightforward": "not predictable",
                    "complex": "not predictable",
                },
                "pace": {"slow": "exciting and fun"},
                "mood": {"light": "not predictable", "neutral": "not predictable"},
            },
        })


if __name__ == "__main__":
    unittest.main()
