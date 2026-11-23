from config import BOOK_ENRICHMENT_CACHE_DIR
from book_identity import book_identity_key
from copy import deepcopy
import json

from .constraints import assess_book_constraint_violations
from .enrichment import enrich_book
from .errors import EnvironmentContentError
from .knowledge import UnresolvedBookIdentityError


class CanonicalBookIntegrityError(ValueError):
    pass


def _registry_key(*parts):
    return json.dumps(parts, ensure_ascii=False, sort_keys=True)


def _canonical_profile(book):
    return {
        "metadata": deepcopy(book.get("metadata")),
        "features": deepcopy(book.get("features")),
        "feature_evidence": deepcopy(book.get("feature_evidence")),
    }


def _constraint_assessment(book):
    return {
        "advisor_constraint_violations": deepcopy(
            book.get("advisor_constraint_violations", [])
        ),
        "constraint_assessments": deepcopy(book.get("constraint_assessments", [])),
    }


def _remember_unique(registry, key, value, label):
    existing = registry.get(key)
    if existing is None:
        registry[key] = deepcopy(value)
        return
    if existing != value:
        raise CanonicalBookIntegrityError(
            f"Canonical {label} diverged for a known Book in this environment"
        )


def seed_canonical_registries(books, query_constraints, environment_version):
    profiles = {}
    assessments = {}
    for book in books:
        identity = book_identity_key(book)
        if identity is None:
            raise CanonicalBookIntegrityError(
                "Canonical registry requires a stable Book identity"
            )
        profile_key = _registry_key(identity, environment_version)
        assessment_key = _registry_key(
            identity,
            dict(query_constraints or {}),
            environment_version,
        )
        _remember_unique(profiles, profile_key, _canonical_profile(book), "profile")
        _remember_unique(
            assessments,
            assessment_key,
            _constraint_assessment(book),
            "constraint assessment",
        )
    return profiles, assessments


def _ground_exposures_in_book_profile(books):
    """Keep Recommender-visible claims distinct from private Book knowledge."""
    for book in books:
        violations = list(book["advisor_constraint_violations"])
        assessments = list(book.get("constraint_assessments", []))
        for exposure in book.get("exposures", []):
            exposure["recommender_constraint_claims"] = list(
                exposure.get("violated_constraints", [])
            )
            exposure["visible_features"] = dict(
                exposure.get("visible_features", {})
            )
            exposure["violated_constraints"] = list(violations)
            exposure["constraint_assessments"] = assessments
    return books


def profile_recommended_books(
    books,
    query_constraints,
    query_constraint_evidence=None,
    model=None,
    book_cache_dir=BOOK_ENRICHMENT_CACHE_DIR,
    enrich_book_fn=enrich_book,
    assess_constraints_fn=assess_book_constraint_violations,
    unresolved_books=None,
    environment_version=None,
    canonical_profile_registry=None,
    constraint_assessment_registry=None,
):
    profiled_books = []
    books_requiring_assessment = []
    for book in books:
        identity = book_identity_key(book)
        profile_key = (
            _registry_key(identity, environment_version)
            if identity is not None else None
        )
        cached_profile = (
            canonical_profile_registry.get(profile_key)
            if canonical_profile_registry is not None and profile_key is not None
            else None
        )
        if cached_profile is not None:
            profiled_books.append({**deepcopy(book), **deepcopy(cached_profile)})
            continue
        try:
            profiled_book, _ = enrich_book_fn(
                book,
                model=model,
                cache_dir=book_cache_dir,
                environment_version=environment_version,
            )
        except UnresolvedBookIdentityError as error:
            if unresolved_books is not None:
                unresolved_books.append({
                    "book_id": book.get("book_id"),
                    "title": book.get("title"),
                    "author": book.get("author"),
                    "reason": str(error),
                })
            continue
        except EnvironmentContentError as error:
            if unresolved_books is not None:
                unresolved_books.append({
                    "book_id": book.get("book_id"),
                    "title": book.get("title"),
                    "author": book.get("author"),
                    "stage": error.stage or "enrichment",
                    "reason": str(error),
                })
            continue
        profiled_books.append(profiled_book)
        identity = book_identity_key(profiled_book)
        if identity is None:
            raise CanonicalBookIntegrityError(
                "Canonical registry requires a stable Book identity"
            )
        if canonical_profile_registry is not None:
            _remember_unique(
                canonical_profile_registry,
                _registry_key(identity, environment_version),
                _canonical_profile(profiled_book),
                "profile",
            )
    if not profiled_books:
        return []
    assessment_arguments = {"model": model}
    if query_constraint_evidence:
        assessment_arguments["query_constraint_evidence"] = (
            query_constraint_evidence
        )
    assessed_by_book_id = {}
    for book in profiled_books:
        identity = book_identity_key(book)
        if identity is None:
            raise CanonicalBookIntegrityError(
                "Canonical registry requires a stable Book identity"
            )
        assessment_key = _registry_key(
            identity, dict(query_constraints or {}), environment_version,
        )
        cached_assessment = (
            constraint_assessment_registry.get(assessment_key)
            if constraint_assessment_registry is not None else None
        )
        if cached_assessment is None:
            books_requiring_assessment.append(book)
        else:
            assessed_by_book_id[book["book_id"]] = {
                **deepcopy(book), **deepcopy(cached_assessment),
            }
    if books_requiring_assessment:
        newly_assessed = assess_constraints_fn(
            books_requiring_assessment,
            query_constraints,
            **assessment_arguments,
        )
        for book in newly_assessed:
            identity = book_identity_key(book)
            if identity is None:
                raise CanonicalBookIntegrityError(
                    "Canonical registry requires a stable Book identity"
                )
            if constraint_assessment_registry is not None:
                _remember_unique(
                    constraint_assessment_registry,
                    _registry_key(
                        identity,
                        dict(query_constraints or {}),
                        environment_version,
                    ),
                    _constraint_assessment(book),
                    "constraint assessment",
                )
            assessed_by_book_id[book["book_id"]] = book
    assessed_books = [
        assessed_by_book_id[book["book_id"]] for book in profiled_books
    ]
    return _ground_exposures_in_book_profile(assessed_books)
