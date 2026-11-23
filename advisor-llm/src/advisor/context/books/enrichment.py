import hashlib
import json
from pathlib import Path

from completion import record_cache_usage
from book_identity import normalized_book_identity
from config import ADVISOR_LLM, llm_options
from feature_space import FEATURE_DOMAINS
from .knowledge import get_book_knowledge
from .profile import profile_book


def _normalized_identity(book):
    identity = normalized_book_identity(book)
    if identity is None:
        raise ValueError("Book enrichment requires a non-empty title")
    return identity


def _cache_path(
    book,
    models,
    llm_configuration,
    cache_dir,
):
    """Return the persistent key for canonical Book truth only.

    ``environment_version`` scopes an episode's frozen environment and its
    ledgers.  It intentionally does not belong here: a policy or Recommender
    change must not force another knowledge/profile call when all canonical
    truth determinants are identical.
    """
    # This import stays local so the environment inventory can inspect this
    # module without creating advisor -> enrichment -> inventory recursion.
    from environment_determinants import canonical_book_determinants

    payload = {
        "bibliographic_identity": _normalized_identity(book),
        "canonical_book": canonical_book_determinants(
            models, llm_configuration,
        ),
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return Path(cache_dir) / f"{digest}.json"


def _valid_cached_enrichment(cached, book):
    if not isinstance(cached, dict):
        return False
    if cached.get("book") != _normalized_identity(book):
        return False
    features = cached.get("features")
    evidence = cached.get("feature_evidence")
    metadata = cached.get("metadata")
    return isinstance(metadata, dict) and isinstance(evidence, dict) and isinstance(features, dict) and all(
        features.get(feature) in domain
        for feature, domain in FEATURE_DOMAINS.items()
    ) and set(evidence) == set(FEATURE_DOMAINS)


def enrich_book(
    book,
    model=None,
    llm_configuration=None,
    cache_dir=None,
    environment_version=None,
):
    llm_configuration = llm_configuration or ADVISOR_LLM
    models = {
        task: llm_options(
            llm_configuration,
            model=model,
            task=task,
        )["model"]
        for task in ("book_knowledge", "book_profile")
    }
    cache_path = (
        _cache_path(
            book,
            models,
            llm_configuration,
            cache_dir,
        )
        if cache_dir is not None
        else None
    )

    if cache_path is not None and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = None
        if _valid_cached_enrichment(cached, book):
            record_cache_usage("book_enrichment", True)
            return {
                **book,
                "metadata": cached.get("metadata"),
                "features": cached["features"],
                "feature_evidence": cached["feature_evidence"],
            }, True

    record_cache_usage("book_enrichment", False)
    knowledge = get_book_knowledge(
        book["title"],
        book.get("author"),
        book.get("edition_hint"),
        model=models["book_knowledge"],
        llm_configuration=llm_configuration,
    )
    profiled_book = profile_book(
        book,
        knowledge,
        model=models["book_profile"],
        llm_configuration=llm_configuration,
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = cache_path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(
                {
                    "book": _normalized_identity(book),
                    "metadata": profiled_book.get("metadata"),
                    "features": profiled_book["features"],
                    "feature_evidence": profiled_book["feature_evidence"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        temporary_path.replace(cache_path)

    return profiled_book, False
