import json
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path
import random
import time

import requests

from config import (
    ADVISOR_LLM,
    BOOK_LOOKUP_CACHE_DIR,
    GOOGLE_BOOKS_API_KEY,
    llm_options,
)
from completion import complete, parse_json_object
from .errors import EnvironmentContentError
from llm_client import create_llm_client


GOOGLE_BOOKS_URL = "https://www.googleapis.com/books/v1/volumes"
OPEN_LIBRARY_SEARCH_URL = "https://openlibrary.org/search.json"
GOOGLE_BOOKS_RETRY_DELAYS = (1, 2, 4, 8, 16)
GOOGLE_BOOKS_MAX_RESULTS = 5
GOOGLE_BOOKS_TIMEOUT_SECONDS = 30
GOOGLE_BOOKS_LOOKUP_PROTOCOL_VERSION = "title_author_google_books_v1"
_GOOGLE_BOOKS_STORE = ContextVar("google_books_store", default=None)


class ExternalDependencyError(RuntimeError):
    pass


class UnresolvedBookIdentityError(ValueError):
    pass
_BIBLIOGRAPHIC_FIELDS = (
    "categories",
    "page_count",
    "published_date",
    "publisher",
    "language",
)

BOOK_KNOWLEDGE_PROMPT = """You are the private book-knowledge component of a highly knowledgeable librarian Advisor.

The supplied title, author, and optional edition hint identify a recommended Book. External catalog
candidates are lookup aids, not automatic answers. Select a candidate only when it identifies the
same work and, when an edition hint exists, the same edition. Never select the first candidate
merely because it was returned first. If none is adequate but you can identify the work from the
supplied identity, use source LIBRARIAN_KNOWLEDGE. If the work cannot be identified, return
UNRESOLVED; the episode will not be prepared.

Catalog lookup failures are diagnostic only. If catalog_candidates is empty, identify the Book
from the supplied identity and use LIBRARIAN_KNOWLEDGE when possible; do not return UNRESOLVED
solely because an external catalog was unavailable.

The librarian service is assumed to know the identified Book completely. Return factual narrative
knowledge sufficient to classify all reading-experience dimensions. Keep supplemental knowledge
separate from external catalog data; never overwrite or paraphrase the supplied external metadata.

Return JSON only:
{
  "identity": {
    "status": "MATCHED or UNRESOLVED",
    "scope": "WORK or EDITION",
    "source": "GOOGLE_BOOKS, OPEN_LIBRARY, or LIBRARIAN_KNOWLEDGE",
    "selected_catalog_id": "id or null",
    "resolved_title": "title or null",
    "resolved_author": "author or null"
  },
  "supplemental_knowledge": {
    "description": "detailed factual narrative description",
    "categories": [],
    "page_count": null,
    "published_date": null,
    "publisher": null,
    "language": null
  }
}

The description must be non-empty when status is MATCHED. Bibliographic fields may be null when
they are not needed to characterize the work. Do not add commentary outside the JSON.
"""


BOOK_KNOWLEDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "identity": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["MATCHED", "UNRESOLVED"]},
                "scope": {"type": "string", "enum": ["WORK", "EDITION"]},
                "source": {
                    "type": "string",
                    "enum": ["GOOGLE_BOOKS", "OPEN_LIBRARY", "LIBRARIAN_KNOWLEDGE"],
                },
                "selected_catalog_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                },
                "resolved_title": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                },
                "resolved_author": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                },
            },
            "required": [
                "status", "scope", "source", "selected_catalog_id",
                "resolved_title", "resolved_author",
            ],
            "additionalProperties": False,
        },
        "supplemental_knowledge": {
            "type": "object",
            "properties": {
                "description": {"type": "string"},
                "categories": {"type": "array", "items": {"type": "string"}},
                "page_count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                "published_date": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "publisher": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "language": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            },
            "required": ["description", *_BIBLIOGRAPHIC_FIELDS],
            "additionalProperties": False,
        },
    },
    "required": ["identity", "supplemental_knowledge"],
    "additionalProperties": False,
}


@contextmanager
def use_google_books_response_store(mode, directory, allow_existing=False):
    if mode not in {"live", "record", "replay"}:
        raise ValueError(f"Unknown Google Books response mode: {mode}")
    path = None if directory is None else Path(directory)
    if mode == "live" and path is not None:
        raise ValueError("Live Google Books mode does not use a response directory")
    if mode != "live":
        if path is None:
            raise ValueError(f"Google Books {mode} mode requires a response directory")
        if mode == "record":
            path.mkdir(parents=True, exist_ok=True)
            if any(path.iterdir()) and not allow_existing:
                raise ValueError(f"Google Books record directory is not empty: {path}")
        elif not path.is_dir():
            raise ValueError(f"Google Books replay directory does not exist: {path}")
    token = _GOOGLE_BOOKS_STORE.set((mode, path))
    try:
        yield
    finally:
        _GOOGLE_BOOKS_STORE.reset(token)


def _google_books_lookup_protocol(max_retries=None):
    retry_delays = GOOGLE_BOOKS_RETRY_DELAYS
    attempts = len(retry_delays) + 1 if max_retries is None else max_retries
    if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 1:
        raise ValueError("max_retries must be a positive integer or None")
    return {
        "version": GOOGLE_BOOKS_LOOKUP_PROTOCOL_VERSION,
        "url": GOOGLE_BOOKS_URL,
        "query": {
            "title": 'intitle:"{title}"',
            "author": 'inauthor:"{author}"',
        },
        "parameters": {"maxResults": GOOGLE_BOOKS_MAX_RESULTS},
        "timeout_seconds": GOOGLE_BOOKS_TIMEOUT_SECONDS,
        "retry_delays": list(retry_delays[: max(0, attempts - 1)]),
        "max_retries": attempts,
        "response_shape": "google_books_items_list_v1",
    }


def _lookup_cache_path(source, title, author, directory, protocol):
    identity = json.dumps(
        {
            "source": source,
            "title": title,
            "author": author or "unknown",
            "protocol": protocol,
        },
        ensure_ascii=False, sort_keys=True,
    )
    return Path(directory) / f"{sha256(identity.encode('utf-8')).hexdigest()}.json"


def _google_books_cache_path(title, author, max_retries=None):
    store = _GOOGLE_BOOKS_STORE.get()
    if store is None or store[0] == "live":
        return None
    _, directory = store
    return _lookup_cache_path(
        "GOOGLE_BOOKS", title, author, directory,
        _google_books_lookup_protocol(max_retries),
    )


def _persistent_lookup_cache_path(
    title,
    author,
    cache_dir=BOOK_LOOKUP_CACHE_DIR,
    max_retries=None,
):
    return _lookup_cache_path(
        "GOOGLE_BOOKS", title, author, cache_dir,
        _google_books_lookup_protocol(max_retries),
    )


def _write_candidates(path, candidates):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(candidates, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _record_candidates(candidates, title, author, lookup_cache_dir, max_retries=None):
    store = _GOOGLE_BOOKS_STORE.get()
    if store is not None and store[0] == "record":
        _write_candidates(
            _google_books_cache_path(title, author, max_retries), candidates,
        )
    if lookup_cache_dir is not None:
        _write_candidates(
            _persistent_lookup_cache_path(
                title, author, lookup_cache_dir, max_retries,
            ), candidates
        )


def _retry_delay(response, base_delay):
    retry_after = response.headers.get("Retry-After")
    try:
        return max(0.0, float(retry_after))
    except (TypeError, ValueError):
        return random.uniform(base_delay * 0.5, base_delay * 1.5)


def _open_library_candidates(title, author):
    params = {
        "title": title,
        "limit": 5,
        "fields": (
            "key,title,author_name,first_publish_year,publisher,language,subject,"
            "isbn,first_sentence"
        ),
    }
    if author and author != "unknown":
        params["author"] = author
    try:
        response = requests.get(OPEN_LIBRARY_SEARCH_URL, params=params, timeout=30)
    except requests.RequestException as error:
        raise ExternalDependencyError(
            f"Open Library request failed for {title!r} by {author!r} with "
            + type(error).__name__
        ) from error
    if response.status_code != 200:
        raise ExternalDependencyError(
            f"Open Library request failed for {title!r} by {author!r} with "
            f"status {response.status_code}"
        )
    try:
        payload = response.json()
    except (TypeError, ValueError) as error:
        raise ExternalDependencyError(
            f"Open Library returned malformed content for {title!r} by {author!r}"
        ) from error
    if not isinstance(payload, dict) or not isinstance(payload.get("docs", []), list):
        raise ExternalDependencyError(
            f"Open Library returned malformed content for {title!r} by {author!r}"
        )
    candidates = []
    for document in payload.get("docs", []):
        if not isinstance(document, dict):
            raise ExternalDependencyError(
                f"Open Library returned malformed content for {title!r} by {author!r}"
            )
        first_sentence = document.get("first_sentence")
        if isinstance(first_sentence, list):
            first_sentence = first_sentence[0] if first_sentence else None
        candidates.append({
            "id": f"openlibrary:{document.get('key')}",
            "catalog_source": "OPEN_LIBRARY",
            "volumeInfo": {
                "title": document.get("title"),
                "authors": document.get("author_name", []),
                "description": first_sentence,
                "categories": document.get("subject", []),
                "publishedDate": str(document["first_publish_year"])
                if document.get("first_publish_year") else None,
                "publisher": (document.get("publisher") or [None])[0],
                "language": (document.get("language") or [None])[0],
                "industryIdentifiers": [
                    {"type": "ISBN", "identifier": isbn}
                    for isbn in document.get("isbn", [])[:5]
                ],
            },
        })
    return candidates


def _google_books_candidates(
    title,
    author=None,
    max_retries=None,
    lookup_cache_dir=BOOK_LOOKUP_CACHE_DIR,
):
    store = _GOOGLE_BOOKS_STORE.get()
    path = _google_books_cache_path(title, author, max_retries)
    if store is not None and store[0] == "replay":
        if path is None or not path.is_file():
            raise ExternalDependencyError(
                f"Missing recorded Google Books response for {title!r}"
            )
        return json.loads(path.read_text(encoding="utf-8"))
    if store is not None and store[0] == "record" and path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    persistent_path = (
        _persistent_lookup_cache_path(
            title, author, lookup_cache_dir, max_retries,
        )
        if lookup_cache_dir is not None else None
    )
    if persistent_path is not None and persistent_path.is_file():
        candidates = json.loads(persistent_path.read_text(encoding="utf-8"))
        if store is not None and store[0] == "record":
            _write_candidates(path, candidates)
        return candidates
    query = f'intitle:"{title}"'
    if author and author != "unknown":
        query += f' inauthor:"{author}"'
    lookup_protocol = _google_books_lookup_protocol(max_retries)
    max_retries = lookup_protocol["max_retries"]
    retry_delays = lookup_protocol["retry_delays"]
    for attempt in range(max_retries):
        try:
            response = requests.get(
                GOOGLE_BOOKS_URL,
                params={
                    "q": query,
                    "key": GOOGLE_BOOKS_API_KEY,
                    "maxResults": GOOGLE_BOOKS_MAX_RESULTS,
                },
                timeout=GOOGLE_BOOKS_TIMEOUT_SECONDS,
            )
        except requests.RequestException as error:
            raise ExternalDependencyError(
                f"Google Books request failed for {title!r} by {author!r} with "
                + type(error).__name__
            ) from error
        if response.status_code == 200:
            try:
                payload = response.json()
            except (TypeError, ValueError) as error:
                raise ExternalDependencyError(
                    f"Google Books returned malformed content for {title!r} by {author!r}"
                ) from error
            if not isinstance(payload, dict) or not isinstance(payload.get("items", []), list):
                raise ExternalDependencyError(
                    f"Google Books returned malformed content for {title!r} by {author!r}"
                )
            items = payload.get("items", [])
            _record_candidates(
                items, title, author, lookup_cache_dir, max_retries,
            )
            return items
        if response.status_code in {429, 503}:
            if attempt + 1 < max_retries:
                time.sleep(_retry_delay(response, retry_delays[attempt]))
                continue
            raise ExternalDependencyError(
                f"Google Books request failed for {title!r} by {author!r} with "
                f"status {response.status_code} after {max_retries} attempts"
            )
        raise ExternalDependencyError(
            f"Google Books request failed for {title!r} by {author!r} with "
            f"status {response.status_code}"
        )
    raise ExternalDependencyError(
        f"Google Books request for {title!r} by {author!r} could not be attempted"
    )


def _catalog_candidates(title, author, lookup_cache_dir=BOOK_LOOKUP_CACHE_DIR):
    candidates = _google_books_candidates(
        title, author, lookup_cache_dir=lookup_cache_dir
    )
    if candidates:
        return candidates, []
    return _open_library_candidates(title, author), []


def _candidate_metadata(volume):
    info = volume.get("volumeInfo", {})
    return {
        "catalog_id": volume.get("id"),
        "catalog_source": volume.get("catalog_source", "GOOGLE_BOOKS"),
        "title": info.get("title"),
        "authors": info.get("authors", []),
        "description": info.get("description"),
        "categories": info.get("categories", []),
        "page_count": info.get("pageCount"),
        "published_date": info.get("publishedDate"),
        "publisher": info.get("publisher"),
        "language": info.get("language"),
        "industry_identifiers": info.get("industryIdentifiers", []),
    }


def _parse_knowledge_response(raw, candidate_sources):
    data = parse_json_object(raw)
    if not isinstance(data, dict) or set(data) != {"identity", "supplemental_knowledge"}:
        raise ValueError("knowledge output must contain identity and supplemental_knowledge")
    identity = data["identity"]
    supplemental = data["supplemental_knowledge"]
    if not isinstance(identity, dict) or set(identity) != {
        "status", "scope", "source", "selected_catalog_id",
        "resolved_title", "resolved_author",
    }:
        raise ValueError("identity has an invalid shape")
    if identity["status"] not in {"MATCHED", "UNRESOLVED"}:
        raise ValueError("identity status is invalid")
    if identity["scope"] not in {"WORK", "EDITION"}:
        raise ValueError("identity scope is invalid")
    if identity["source"] not in {
        "GOOGLE_BOOKS", "OPEN_LIBRARY", "LIBRARIAN_KNOWLEDGE",
    }:
        raise ValueError("identity source is invalid")
    selected = identity["selected_catalog_id"]
    if selected is not None and selected not in candidate_sources:
        raise ValueError("selected catalog id was not supplied")
    if identity["source"] in {"GOOGLE_BOOKS", "OPEN_LIBRARY"} and selected is None:
        raise ValueError("an external catalog match requires a selected candidate")
    if selected is not None and candidate_sources[selected] != identity["source"]:
        raise ValueError("selected catalog id does not match the declared source")
    if identity["source"] == "LIBRARIAN_KNOWLEDGE" and selected is not None:
        raise ValueError("librarian knowledge must not select an external candidate")
    if identity["status"] == "MATCHED" and (
        not isinstance(identity["resolved_title"], str)
        or not identity["resolved_title"].strip()
        or not isinstance(identity["resolved_author"], str)
        or not identity["resolved_author"].strip()
    ):
        raise ValueError("MATCHED identity requires resolved title and author")
    if not isinstance(supplemental, dict) or set(supplemental) != {
        "description", *_BIBLIOGRAPHIC_FIELDS
    }:
        raise ValueError("supplemental knowledge has an invalid shape")
    if identity["status"] == "MATCHED" and (
        not isinstance(supplemental["description"], str)
        or not supplemental["description"].strip()
    ):
        raise ValueError("MATCHED identity requires a non-empty description")
    return data


def _llm_knowledge(
    title,
    author,
    edition_hint,
    candidates,
    model,
    catalog_failures=None,
    max_attempts=2,
    llm_configuration=None,
):
    llm_configuration = llm_configuration or ADVISOR_LLM
    client = create_llm_client()
    candidate_sources = {
        candidate["catalog_id"]: candidate["catalog_source"]
        for candidate in candidates
        if candidate.get("catalog_id")
    }
    messages = [
        {"role": "system", "content": BOOK_KNOWLEDGE_PROMPT},
        {"role": "user", "content": json.dumps({
            "recommended_book": {
                "title": title, "author": author, "edition_hint": edition_hint,
            },
            "catalog_candidates": candidates,
            "catalog_failures": list(catalog_failures or []),
        }, ensure_ascii=False)},
    ]
    last_error = None
    last_raw = None
    for attempt in range(max_attempts):
        response = complete(
            client, actor=llm_configuration["actor"], task="book_knowledge",
            messages=messages,
            **llm_options(llm_configuration, model=model, task="book_knowledge"),
            schema_name="book_knowledge", schema=BOOK_KNOWLEDGE_SCHEMA,
        )
        last_raw = response.choices[0].message.content
        try:
            return _parse_knowledge_response(last_raw, candidate_sources)
        except ValueError as exc:
            last_error = exc
        if attempt == 0:
            messages += [
                {"role": "assistant", "content": last_raw or ""},
                {"role": "user", "content": (
                    f"Your previous response could not be accepted: {last_error}. "
                    "Return the complete result again as valid JSON only."
                )},
            ]
    raise EnvironmentContentError(
        f"Book knowledge failed after {max_attempts} attempts: {last_error}. "
        f"Raw response: {last_raw!r}",
        stage="knowledge",
    )


def get_book_knowledge(title, author=None, edition_hint=None, model=None, llm_configuration=None):
    llm_configuration = llm_configuration or ADVISOR_LLM
    model = llm_options(llm_configuration, model=model, task="book_knowledge")["model"]
    catalog_items, catalog_failures = _catalog_candidates(title, author)
    candidates = [_candidate_metadata(item) for item in catalog_items]
    resolved = _llm_knowledge(
        title, author, edition_hint, candidates, model,
        catalog_failures=catalog_failures,
        llm_configuration=llm_configuration,
    )
    identity = resolved["identity"]
    if identity["status"] != "MATCHED":
        raise UnresolvedBookIdentityError(
            f"Book identity could not be resolved for {title!r} by {author!r}"
        )
    selected = next((
        item for item in candidates
        if item.get("catalog_id") == identity["selected_catalog_id"]
    ), None)
    supplemental = resolved["supplemental_knowledge"]
    effective = {
        field: (selected or {}).get(field)
        if (selected or {}).get(field) not in (None, [], "", 0)
        else supplemental.get(field)
        for field in _BIBLIOGRAPHIC_FIELDS
    }
    effective["description"] = supplemental["description"]
    return {
        "requested_identity": {
            "title": title,
            "author": author,
            "edition_hint": edition_hint,
        },
        "identity": identity,
        "catalog_candidates": candidates,
        "catalog_failures": catalog_failures,
        "external_metadata": selected,
        "supplemental_knowledge": supplemental,
        "effective_metadata": effective,
        "field_sources": {
            field: (
                selected["catalog_source"]
                if selected and selected.get(field) not in (None, [], "", 0)
                else "LIBRARIAN_KNOWLEDGE"
            )
            for field in _BIBLIOGRAPHIC_FIELDS
        } | {"description": "LIBRARIAN_KNOWLEDGE"},
    }
