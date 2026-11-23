import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.context.books.enrichment import _cache_path, enrich_book
from config import ADVISOR_LLM, llm_options
from advisor.context.books.knowledge import (
    ExternalDependencyError,
    UnresolvedBookIdentityError,
)
from advisor.context.books.errors import EnvironmentContentError
from advisor.context.books.preparation import (
    CanonicalBookIntegrityError,
    profile_recommended_books,
    seed_canonical_registries,
)
import environment_determinants as DETERMINANTS
from experiment.recommender_ledger import RecommenderResponseLedger
from completion import capture_cache_usage
from feature_space import FEATURE_DEFINITIONS, FEATURE_DOMAINS


class BookEnrichmentTests(unittest.TestCase):
    def test_enrichment_cache_key_changes_with_feature_definitions(self):
        book = {"title": "Example", "author": "Writer"}
        models = {
            task: llm_options(ADVISOR_LLM, task=task)["model"]
            for task in ("book_knowledge", "book_profile")
        }
        with tempfile.TemporaryDirectory() as directory:
            original = _cache_path(book, models, ADVISOR_LLM, directory)
            with patch.dict(
                "environment_determinants.FEATURE_DEFINITIONS",
                {"pace": FEATURE_DEFINITIONS["pace"] + " Changed."},
            ):
                self.assertNotEqual(
                    original,
                    _cache_path(book, models, ADVISOR_LLM, directory),
                )

    def test_conflicting_frozen_profiles_for_one_identity_raise_integrity_error(self):
        features = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        conflicting = {**features, "pace": FEATURE_DOMAINS["pace"][-1]}
        books = [
            {
                "book_id": "B01",
                "title": "Example",
                "author": "Writer",
                "metadata": {"identity": {"status": "MATCHED"}},
                "features": features,
                "feature_evidence": {},
                "advisor_constraint_violations": [],
                "constraint_assessments": [],
            },
            {
                "book_id": "B02",
                "title": "Example",
                "author": "Writer",
                "metadata": {"identity": {"status": "MATCHED"}},
                "features": conflicting,
                "feature_evidence": {},
                "advisor_constraint_violations": [],
                "constraint_assessments": [],
            },
        ]

        with self.assertRaisesRegex(CanonicalBookIntegrityError, "diverged"):
            seed_canonical_registries(books, {}, "environment-a")

    def test_same_identity_reuses_its_first_canonical_profile(self):
        profiles = {}
        features = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        changed_features = {**features, "pace": FEATURE_DOMAINS["pace"][-1]}

        enrichment_calls = []

        def enrich(book, **_):
            enrichment_calls.append(book["book_id"])
            current_features = (
                features if book["book_id"] == "B01" else changed_features
            )
            return ({
                **book,
                "metadata": {"identity": {"status": "MATCHED"}},
                "features": current_features,
                "feature_evidence": {feature: {} for feature in current_features},
            }, False)

        assessment = lambda records, *_args, **_kwargs: [{
            **record,
            "advisor_constraint_violations": [],
            "constraint_assessments": [],
        } for record in records]
        first = [{"book_id": "B01", "title": "Example", "author": "Writer"}]
        second = [{"book_id": "B02", "title": "Example", "author": "Writer"}]

        profile_recommended_books(
            first,
            {},
            enrich_book_fn=enrich,
            assess_constraints_fn=assessment,
            environment_version="environment-a",
            canonical_profile_registry=profiles,
            constraint_assessment_registry={},
        )
        reused = profile_recommended_books(
            second,
            {},
            enrich_book_fn=enrich,
            assess_constraints_fn=assessment,
            environment_version="environment-a",
            canonical_profile_registry=profiles,
            constraint_assessment_registry={},
        )
        self.assertEqual(enrichment_calls, ["B01"])
        self.assertEqual(reused[0]["features"], features)

    def test_same_identity_reuses_its_first_constraint_assessment(self):
        profiles = {}
        assessments = {}
        features = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        calls = 0

        def assess(records, *_args, **_kwargs):
            nonlocal calls
            calls += 1
            return [{
                **records[0],
                "advisor_constraint_violations": ([] if calls == 1 else ["genre"]),
                "constraint_assessments": ([{
                    "name": "genre",
                    "outcome": "MATCH" if calls == 1 else "MISMATCH",
                    "book_evidence": None,
                }]),
            }]

        def enrich(book, **_):
            return ({
                **book,
                "metadata": {"identity": {"status": "MATCHED"}},
                "features": features,
                "feature_evidence": {feature: {} for feature in features},
            }, False)

        arguments = {
            "query_constraints": {"genre": "fantasy"},
            "enrich_book_fn": enrich,
            "assess_constraints_fn": assess,
            "environment_version": "environment-a",
            "canonical_profile_registry": profiles,
            "constraint_assessment_registry": assessments,
        }
        profile_recommended_books(
            [{"book_id": "B01", "title": "Example", "author": "Writer"}],
            **arguments,
        )
        reused = profile_recommended_books(
            [{"book_id": "B02", "title": "Example", "author": "Writer"}],
            **arguments,
        )
        self.assertEqual(calls, 1)
        self.assertEqual(reused[0]["advisor_constraint_violations"], [])

    def test_canonical_truth_is_reused_across_paired_arm_registries(self):
        """A lazy key reached in a different arm cannot create a new truth."""
        features = {
            feature: values[0] for feature, values in FEATURE_DOMAINS.items()
        }
        changed = {**features, "pace": FEATURE_DOMAINS["pace"][-1]}
        first_profiles = {}
        first_assessments = {}

        def enrich(book, **_):
            current = features if book["book_id"] == "B01" else changed
            return ({
                **book,
                "metadata": {"identity": {"status": "MATCHED"}},
                "features": current,
                "feature_evidence": {feature: {} for feature in current},
            }, False)

        def assess(records, *_args, **_kwargs):
            return [{
                **record,
                "advisor_constraint_violations": [],
                "constraint_assessments": [],
            } for record in records]

        first = [{"book_id": "B01", "title": "Example", "author": "Writer"}]
        second = [{"book_id": "B02", "title": "Example", "author": "Writer"}]
        profile_recommended_books(
            first, {}, enrich_book_fn=enrich, assess_constraints_fn=assess,
            environment_version="environment-a",
            canonical_profile_registry=first_profiles,
            constraint_assessment_registry=first_assessments,
        )
        with tempfile.TemporaryDirectory() as directory:
            ledger = RecommenderResponseLedger(directory)
            scope = {"episode_id": "E1", "environment_version": "environment-a"}
            ledger.store_canonical_registries(scope, {
                "canonical_profile_registry": first_profiles,
                "constraint_assessment_registry": first_assessments,
            })
            registries = ledger.load_canonical_registries(scope)
            reused = profile_recommended_books(
                second, {}, enrich_book_fn=enrich, assess_constraints_fn=assess,
                environment_version="environment-a",
                canonical_profile_registry=registries["canonical_profile_registry"],
                constraint_assessment_registry=registries[
                    "constraint_assessment_registry"
                ],
            )

        self.assertEqual(reused[0]["features"], features)

    def test_t_l5_three_arms_share_canonical_truth_across_lazy_key_orders(self):
        """QX/QY order cannot alter a Book profile or constraint assessment."""
        features = {
            feature: values[0] for feature, values in FEATURE_DOMAINS.items()
        }
        divergent = {**features, "pace": FEATURE_DOMAINS["pace"][-1]}
        profiles = {}
        assessments = {}

        def enrich(book, **_):
            return ({
                **book,
                "metadata": {"identity": {"status": "MATCHED"}},
                "features": divergent if book["book_id"] != "QX-A" else features,
                "feature_evidence": {feature: {} for feature in FEATURE_DOMAINS},
            }, False)

        def assess(records, *_args, **_kwargs):
            return [{
                **record,
                "advisor_constraint_violations": [],
                "constraint_assessments": [],
            } for record in records]

        def profile_arm(registries, book_id):
            return profile_recommended_books(
                [{"book_id": book_id, "title": "Shared", "author": "Writer"}],
                {},
                enrich_book_fn=enrich,
                assess_constraints_fn=assess,
                environment_version="environment-a",
                canonical_profile_registry=registries["canonical_profile_registry"],
                constraint_assessment_registry=registries[
                    "constraint_assessment_registry"
                ],
            )[0]

        scope = {"episode_id": "E1", "environment_version": "environment-a"}
        with tempfile.TemporaryDirectory() as directory:
            ledger = RecommenderResponseLedger(directory)
            # Arm A materializes QX. B starts from the persisted registry and
            # materializes QY. C reloads it and reaches QY then QX.
            arm_a_registries = {
                "canonical_profile_registry": profiles,
                "constraint_assessment_registry": assessments,
            }
            arm_a = [profile_arm(arm_a_registries, "QX-A")]
            ledger.store_canonical_registries(scope, arm_a_registries)

            arm_b_registries = ledger.load_canonical_registries(scope)
            arm_b = [profile_arm(arm_b_registries, "QY-B")]
            ledger.store_canonical_registries(scope, arm_b_registries)

            arm_c_registries = ledger.load_canonical_registries(scope)
            arm_c = [
                profile_arm(arm_c_registries, "QY-C"),
                profile_arm(arm_c_registries, "QX-C"),
            ]

        self.assertEqual([book["features"] for book in arm_a], [features])
        self.assertEqual([book["features"] for book in arm_b], [features])
        self.assertEqual([book["features"] for book in arm_c], [features, features])

    def test_unresolved_book_is_excluded_without_discarding_valid_books(self):
        excluded = []
        books = [
            {"book_id": "B01", "title": "Valid", "author": "Writer"},
            {"book_id": "B02", "title": "Unknown", "author": "Writer"},
        ]
        features = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}

        def enrich(book, **_):
            if book["book_id"] == "B02":
                raise UnresolvedBookIdentityError("identity unavailable")
            return ({**book, "features": features, "feature_evidence": {}}, False)

        profiled = profile_recommended_books(
            books,
            {},
            enrich_book_fn=enrich,
            assess_constraints_fn=lambda records, *_args, **_kwargs: [
                {
                    **record,
                    "advisor_constraint_violations": [],
                    "constraint_assessments": [],
                }
                for record in records
            ],
            unresolved_books=excluded,
        )

        self.assertEqual([book["book_id"] for book in profiled], ["B01"])
        self.assertEqual(excluded, [{
            "book_id": "B02", "title": "Unknown", "author": "Writer",
            "reason": "identity unavailable",
        }])

    def test_content_failure_is_isolated_to_its_book(self):
        excluded = []
        registry = {}
        books = [
            {"book_id": "B01", "title": "Valid", "author": "Writer"},
            {"book_id": "B02", "title": "Invalid", "author": "Writer"},
        ]
        features = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}

        def enrich(book, **_):
            if book["book_id"] == "B02":
                raise EnvironmentContentError("invalid profile", stage="profile")
            return ({
                **book,
                "metadata": {"identity": {"status": "MATCHED"}},
                "features": features,
                "feature_evidence": {feature: {} for feature in features},
            }, False)

        profiled = profile_recommended_books(
            books,
            {},
            enrich_book_fn=enrich,
            assess_constraints_fn=lambda records, *_args, **_kwargs: [{
                **record,
                "advisor_constraint_violations": [],
                "constraint_assessments": [],
            } for record in records],
            unresolved_books=excluded,
            environment_version="environment-a",
            canonical_profile_registry=registry,
            constraint_assessment_registry={},
        )

        self.assertEqual([book["book_id"] for book in profiled], ["B01"])
        self.assertEqual(excluded, [{
            "book_id": "B02", "title": "Invalid", "author": "Writer",
            "stage": "profile", "reason": "invalid profile",
        }])
        self.assertEqual(len(registry), 1)

    def test_external_dependency_failure_is_not_downgraded_to_content(self):
        def enrich(*_args, **_kwargs):
            raise ExternalDependencyError("network unavailable")

        with self.assertRaisesRegex(ExternalDependencyError, "network unavailable"):
            profile_recommended_books(
                [{"book_id": "B01", "title": "Example", "author": "Writer"}],
                {},
                enrich_book_fn=enrich,
            )
    def test_profiling_preserves_recommender_visible_claims(self):
        features = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        profiled = profile_recommended_books(
            [{
                "book_id": "B01",
                "title": "Example",
                "author": "Writer",
                "exposures": [{
                    "visible_features": {"pace": "fast"},
                    "violated_constraints": [],
                }],
            }],
            {"language": "Portuguese"},
            enrich_book_fn=lambda book, **_: ({
                **book,
                "features": features,
                "feature_evidence": {
                    feature: {"source": "SUPPLEMENTAL_KNOWLEDGE"}
                    for feature in features
                },
            }, False),
            assess_constraints_fn=lambda books, *_args, **_kwargs: [{
                **books[0],
                "advisor_constraint_violations": ["language"],
            }],
        )

        exposure = profiled[0]["exposures"][0]
        self.assertEqual(exposure["visible_features"], {"pace": "fast"})
        self.assertNotIn("feature_evidence", exposure)
        self.assertEqual(exposure["violated_constraints"], ["language"])

    @patch("advisor.context.books.enrichment.profile_book")
    @patch("advisor.context.books.enrichment.get_book_knowledge")
    def test_cache_reuses_knowledge_and_features_without_reusing_session_identity(
        self,
        get_knowledge,
        profile_book,
    ):
        first_book = {
            "book_id": "B01",
            "title": " Example  Book ",
            "author": "Writer",
            "exposures": [{"exposure_id": "E01"}],
        }
        second_book = {
            "book_id": "B99",
            "title": "example book",
            "author": "WRITER",
            "exposures": [{"exposure_id": "E99"}],
        }
        features = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        metadata = {
            "identity": {"status": "MATCHED"},
            "external_metadata": None,
            "supplemental_knowledge": {"description": "Knowledge"},
            "effective_metadata": {"description": "Knowledge"},
            "field_sources": {"description": "LIBRARIAN_KNOWLEDGE"},
        }
        feature_evidence = {
            feature: {
                "source": "SUPPLEMENTAL_KNOWLEDGE",
                "field": "description",
                "quote": "Knowledge",
            }
            for feature in features
        }
        get_knowledge.return_value = metadata
        profile_book.return_value = {
            **first_book,
            "metadata": metadata,
            "features": features,
            "feature_evidence": feature_evidence,
        }
        cache_events = []

        with tempfile.TemporaryDirectory() as directory:
            with capture_cache_usage(cache_events):
                first, first_hit = enrich_book(
                    first_book,
                    model="example/model",
                    cache_dir=directory,
                )
                second, second_hit = enrich_book(
                    second_book,
                    model="example/model",
                    cache_dir=directory,
                )

        self.assertFalse(first_hit)
        self.assertTrue(second_hit)
        self.assertEqual(second["book_id"], "B99")
        self.assertEqual(second["exposures"], [{"exposure_id": "E99"}])
        self.assertEqual(second["metadata"], metadata)
        self.assertEqual(second["features"], features)
        self.assertEqual(second["feature_evidence"], feature_evidence)
        get_knowledge.assert_called_once()
        profile_book.assert_called_once()
        self.assertEqual(cache_events, [
            {"cache": "book_enrichment", "hit": False},
            {"cache": "book_enrichment", "hit": True},
        ])

    @patch("advisor.context.books.enrichment.profile_book")
    @patch("advisor.context.books.enrichment.get_book_knowledge")
    def test_cache_reuses_canonical_profile_across_environment_versions(
        self,
        get_knowledge,
        profile_book,
    ):
        book = {"book_id": "B01", "title": "Example", "author": "Writer"}
        features = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}
        metadata = {"identity": {"status": "MATCHED"}}
        profile_book.return_value = {
            **book,
            "metadata": metadata,
            "features": features,
            "feature_evidence": {feature: {} for feature in features},
        }
        get_knowledge.return_value = metadata

        with tempfile.TemporaryDirectory() as directory:
            enrich_book(book, cache_dir=directory, environment_version="environment-a")
            enrich_book(book, cache_dir=directory, environment_version="environment-b")

        self.assertEqual(get_knowledge.call_count, 1)
        self.assertEqual(profile_book.call_count, 1)

    @patch("advisor.context.books.enrichment.profile_book")
    @patch("advisor.context.books.enrichment.get_book_knowledge")
    def test_cache_does_not_reuse_when_canonical_profile_model_changes(
        self,
        get_knowledge,
        profile_book,
    ):
        book = {"book_id": "B01", "title": "Example", "author": "Writer"}
        features = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}
        metadata = {"identity": {"status": "MATCHED"}}
        profile_book.return_value = {
            **book,
            "metadata": metadata,
            "features": features,
            "feature_evidence": {feature: {} for feature in features},
        }
        get_knowledge.return_value = metadata

        with tempfile.TemporaryDirectory() as directory:
            enrich_book(book, model="provider/model-a", cache_dir=directory)
            enrich_book(book, model="provider/model-b", cache_dir=directory)

        self.assertEqual(get_knowledge.call_count, 2)
        self.assertEqual(profile_book.call_count, 2)

    def test_cache_key_changes_when_profile_module_changes(self):
        models = {
            task: llm_options(ADVISOR_LLM, task=task)["model"]
            for task in ("book_knowledge", "book_profile")
        }
        book = {"book_id": "B01", "title": "Example", "author": "Writer"}

        with tempfile.TemporaryDirectory() as directory:
            original = _cache_path(book, models, ADVISOR_LLM, directory)
            profile_module = DETERMINANTS.profile_module
            altered_path = Path(directory) / "profile.py"
            altered_path.write_text(
                Path(profile_module.__file__).read_text(encoding="utf-8")
                + "\n# canonical profile cache regression mutation\n",
                encoding="utf-8",
            )
            with patch.object(profile_module, "__file__", str(altered_path)):
                changed = _cache_path(book, models, ADVISOR_LLM, directory)

        self.assertNotEqual(original, changed)


if __name__ == "__main__":
    unittest.main()
