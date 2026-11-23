import json

from config import ADVISOR_LLM, llm_options
from completion import complete, parse_json_object
from .errors import EnvironmentContentError
from llm_client import create_llm_client


BOOK_CONSTRAINT_ASSESSMENT_PROMPT = """You are the private hard-constraint assessment component of a highly knowledgeable Readers' Advisory system.

You receive hard constraints and accepted factual knowledge for every recommended Book.
For every Book and every supplied constraint, return one outcome:
- MATCH: the accepted Book knowledge explicitly supports the constraint;
- MISMATCH: the accepted Book knowledge explicitly contradicts the constraint;
- UNKNOWN: the knowledge is missing, incomplete, ambiguous, tangential, or merely non-confirmatory.

Rules:
- Assess meaning, not literal string equality. For example, language codes and language names may express the same language.
- Use only supplied constraint names.
- For `excluded_genre`, MATCH means the Book is not in the excluded genre or genres;
  MISMATCH means it is in an excluded genre. For every other constraint, MATCH means the
  Book satisfies the stated requirement.
- A `genre` value joined with `or` is an alternative: MATCH when the Book satisfies at
  least one alternative, and MISMATCH only when the accepted knowledge contradicts every
  alternative. An `excluded_genre` value joined with `or` excludes every listed genre.
- A MISMATCH requires book_evidence with source, field, kind, and non-empty support.
- For EXTERNAL_METADATA, select one supplied external_evidence_option_id. Never write an
  external source, field, kind, or quote yourself.
- For SUPPLEMENTAL_KNOWLEDGE, use kind LIBRARIAN_JUDGMENT and provide a concise factual rationale grounded in that source field; it need not be a literal quote.
- Select exactly one source field for each book_evidence. The support must rely only on that
  declared field; do not combine a description with page count, categories, or any other field.
  If one field alone cannot support the outcome, return UNKNOWN with null book_evidence.
- Never return MISMATCH without explicit semantic contradiction and valid evidence.
- MATCH and UNKNOWN may use null book_evidence when no direct quote is available.
- Return every supplied book_id and every supplied constraint exactly once.
- Do not add commentary outside the JSON.
"""


OUTCOMES = ("MATCH", "MISMATCH", "UNKNOWN")

EVIDENCE_FIELDS = {
    "language": {"language", "description"},
    "format": {"categories", "description", "page_count"},
    "audience": {"categories", "description"},
    "author": {"authors", "description"},
    "genre": {"categories", "description"},
    "excluded_genre": {"categories", "description"},
    "publication_period": {"published_date", "description"},
}


def _assessment_schema(book_ids, constraint_names):
    return {
        "type": "object",
        "properties": {
            "books": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "book_id": {"type": "string", "enum": list(book_ids)},
                        "assessments": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "constraint": {
                                        "type": "string",
                                        "enum": list(constraint_names),
                                    },
                                    "outcome": {
                                        "type": "string",
                                        "enum": list(OUTCOMES),
                                    },
                                    "book_evidence": {
                                        "anyOf": [
                                            {
                                                "type": "object",
                                                "properties": {
                                                    "source": {
                                                        "type": "string",
                                                        "enum": ["EXTERNAL_METADATA"],
                                                    },
                                                    "evidence_option_id": {"type": "string"},
                                                },
                                                "required": [
                                                    "source", "evidence_option_id",
                                                ],
                                                "additionalProperties": False,
                                            },
                                            {
                                                "type": "object",
                                                "properties": {
                                                    "source": {
                                                        "type": "string",
                                                        "enum": ["SUPPLEMENTAL_KNOWLEDGE"],
                                                    },
                                                    "field": {"type": "string"},
                                                    "kind": {
                                                        "type": "string",
                                                        "enum": ["LIBRARIAN_JUDGMENT"],
                                                    },
                                                    "support": {"type": "string"},
                                                },
                                                "required": [
                                                    "source", "field", "kind", "support",
                                                ],
                                                "additionalProperties": False,
                                            },
                                            {"type": "null"},
                                        ],
                                    },
                                },
                                "required": [
                                    "constraint",
                                    "outcome",
                                    "book_evidence",
                                ],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": ["book_id", "assessments"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["books"],
        "additionalProperties": False,
    }


def _external_evidence_options(book_id, metadata, constraint_names):
    fields = set().union(*(EVIDENCE_FIELDS.get(name, set()) for name in constraint_names))
    metadata = metadata.get("external_metadata") or {}
    options = []
    for field in sorted(fields & set(metadata)):
        values = metadata[field] if isinstance(metadata[field], list) else [metadata[field]]
        for value in values:
            if not isinstance(value, (str, int, float, bool)):
                continue
            quote = str(value).strip()
            if quote:
                options.append({
                    "id": f"{book_id}_E{len(options) + 1}",
                    "field": field,
                    "quote": quote,
                })
    return options


def _resolve_evidence(evidence, metadata, constraint, external_options):
    if not isinstance(evidence, dict):
        return None
    source = evidence.get("source")
    if source == "EXTERNAL_METADATA":
        if set(evidence) != {"source", "evidence_option_id"}:
            return None
        option = external_options.get(evidence["evidence_option_id"])
        if option is None or option["field"] not in EVIDENCE_FIELDS.get(constraint, set()):
            return None
        return {
            "source": source,
            "field": option["field"],
            "kind": "VERBATIM_QUOTE",
            "support": option["quote"],
        }
    if set(evidence) != {"source", "field", "kind", "support"}:
        return None
    field = evidence["field"]
    kind = evidence["kind"]
    support = evidence["support"]
    records = {
        "SUPPLEMENTAL_KNOWLEDGE": metadata.get("supplemental_knowledge") or {},
    }
    if (
        source not in records
        or not isinstance(field, str)
        or field not in records[source]
        or field not in EVIDENCE_FIELDS.get(constraint, set())
        or not isinstance(support, str)
        or not support
    ):
        return False
    return evidence if kind == "LIBRARIAN_JUDGMENT" else None


def _validate_assessment(data, books, constraint_names, external_options_by_book):
    if not isinstance(data, dict) or set(data) != {"books"}:
        raise ValueError("top-level JSON must contain only books")
    if not isinstance(data["books"], list):
        raise ValueError("books must be a list")

    books_by_id = {book["book_id"]: book for book in books}
    expected_ids = set(books_by_id)
    allowed_constraints = set(constraint_names)
    assessed = {}
    for item in data["books"]:
        if not isinstance(item, dict) or set(item) != {"book_id", "assessments"}:
            raise ValueError("each assessment must contain book_id and assessments")
        book_id = item["book_id"]
        assessments = item["assessments"]
        if not isinstance(book_id, str) or book_id not in expected_ids:
            raise ValueError(f"unknown book_id: {book_id}")
        if book_id in assessed:
            raise ValueError(f"duplicate book_id: {book_id}")
        if not isinstance(assessments, list):
            raise ValueError("assessments must be a list")

        metadata = books_by_id[book_id].get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("book metadata must be an object")
        by_constraint = {}
        for assessment in assessments:
            if not isinstance(assessment, dict) or set(assessment) != {
                "constraint",
                "outcome",
                "book_evidence",
            }:
                raise ValueError(
                    "each constraint assessment must contain constraint, outcome, and book_evidence"
                )
            name = assessment["constraint"]
            outcome = assessment["outcome"]
            evidence = assessment["book_evidence"]
            if name not in allowed_constraints or name in by_constraint:
                raise ValueError("assessments must name each supplied constraint once")
            if outcome not in OUTCOMES:
                raise ValueError(f"unknown constraint outcome: {outcome}")
            evidence = _resolve_evidence(
                evidence,
                metadata,
                name,
                external_options_by_book[book_id],
            ) if evidence is not None else None
            if assessment["book_evidence"] is not None and evidence is None:
                raise ValueError("book evidence must be grounded in its supplied source field")
            if outcome == "MISMATCH" and evidence is None:
                raise ValueError("MISMATCH requires explicit Book evidence")
            by_constraint[name] = {
                "outcome": outcome,
                "book_evidence": evidence,
            }
        if set(by_constraint) != allowed_constraints:
            raise ValueError("every supplied constraint must be assessed once")
        assessed[book_id] = by_constraint

    if set(assessed) != expected_ids:
        missing = sorted(expected_ids - set(assessed))
        raise ValueError(f"missing Book assessments: {missing}")
    return assessed


def assess_book_constraint_violations(
    books,
    query_constraints,
    model=None,
    query_constraint_evidence=None,
):
    books = list(books)
    query_constraints = dict(query_constraints or {})
    query_constraint_evidence = dict(query_constraint_evidence or {})
    constraint_names = list(query_constraints)
    if not books or not constraint_names:
        return [
            {
                **book,
                "advisor_constraint_violations": [],
                "constraint_assessments": [],
            }
            for book in books
        ]

    book_ids = [book["book_id"] for book in books]
    if len(book_ids) != len(set(book_ids)):
        raise ValueError("book_id must be unique before constraint assessment")

    model = llm_options(
        ADVISOR_LLM,
        model=model,
        task="book_constraint_assessment",
    )["model"]
    client = create_llm_client()
    external_options_by_book = {
        book["book_id"]: {
            option["id"]: option
            for option in _external_evidence_options(
                book["book_id"],
                book.get("metadata", {}),
                constraint_names,
            )
        }
        for book in books
    }
    messages = [
        {"role": "system", "content": BOOK_CONSTRAINT_ASSESSMENT_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "query_constraints": query_constraints,
                    "query_constraint_evidence": query_constraint_evidence,
                    "books": [
                        {
                            "book_id": book["book_id"],
                            "title": book["title"],
                            "author": book.get("author", "unknown"),
                            "book_knowledge": book.get("metadata", {}),
                            "external_evidence_options": list(
                                external_options_by_book[book["book_id"]].values()
                            ),
                        }
                        for book in books
                    ],
                },
                ensure_ascii=False,
            ),
        },
    ]
    schema = _assessment_schema(book_ids, constraint_names)
    last_error = None
    last_raw = None
    for attempt in range(2):
        response = complete(
            client,
            actor=ADVISOR_LLM["actor"],
            task="book_constraint_assessment",
            messages=messages,
            **llm_options(
                ADVISOR_LLM,
                model=model,
                task="book_constraint_assessment",
            ),
            schema_name="book_constraint_assessment",
            schema=schema,
        )
        last_raw = response.choices[0].message.content
        try:
            assessed = _validate_assessment(
                parse_json_object(last_raw),
                books,
                constraint_names,
                external_options_by_book,
            )
            result = []
            for book in books:
                assessments = [
                    {
                        "name": name,
                        "value": query_constraints[name],
                        "query_evidence": query_constraint_evidence.get(name),
                        **assessed[book["book_id"]][name],
                    }
                    for name in constraint_names
                ]
                result.append({
                    **book,
                    "advisor_constraint_violations": [
                        item["name"]
                        for item in assessments
                        if item["outcome"] == "MISMATCH"
                    ],
                    "constraint_assessments": assessments,
                })
            return result
        except ValueError as exc:
            last_error = exc

        if attempt == 0:
            messages += [
                {"role": "assistant", "content": last_raw or ""},
                {
                    "role": "user",
                    "content": (
                        f"Your previous result could not be accepted: {last_error}. "
                        "Return the complete assessment again as valid JSON only."
                    ),
                },
            ]

    raise EnvironmentContentError(
        "Book constraint assessment returned invalid output after retry: "
        f"{last_error}. Raw response: {last_raw}",
        stage="constraint_assessment",
    )
