import json

from config import ADVISOR_LLM, llm_options
from completion import complete, parse_json_object
from feature_space import FEATURE_DOMAINS, feature_definitions_text
from llm_client import create_llm_client
from .errors import EnvironmentContentError


BOOK_PROFILING_SYSTEM_PROMPT = """You are the private book-profiling component of a knowledgeable librarian Advisor.

The supplied knowledge record identifies one Book and contains external metadata plus supplemental
librarian knowledge. The complete profile is private to the librarian service, not visible to the
User. Classify every canonical dimension with exactly one allowed value. For every classification,
record its provenance. For EXTERNAL_METADATA, select one supplied external_evidence_option_id.
Never write an external quote, field, or source name yourself. For SUPPLEMENTAL_KNOWLEDGE,
provide a concise librarian rationale; it does not need to be a literal quote. Use only the
supplied source fields; do not invent sources. The `field` must literally be one of the keys
present in supplemental_knowledge (for example, `description` or `categories`), never a
canonical feature label such as `pace` or `mood`.

Return JSON only as {"features": [{"feature": "pace", "value": "...", "evidence": {"source": "...", "evidence_option_id": "E1"}}]}.
For SUPPLEMENTAL_KNOWLEDGE use {"source": "SUPPLEMENTAL_KNOWLEDGE", "field": "...",
"kind": "LIBRARIAN_JUDGMENT", "support": "..."} instead.
Return exactly one list entry for every canonical feature below. Do not duplicate a feature.
Never use an external evidence option for supplemental knowledge or vice versa.
Use these canonical meanings:
""" + feature_definitions_text()


def _supplemental_evidence_schema(supplemental_fields=None):
    field_schema = {"type": "string"}
    if supplemental_fields is not None:
        field_schema = {"type": "string", "enum": sorted(supplemental_fields)}
    return {
        "type": "object",
        "properties": {
            "source": {"type": "string", "enum": ["SUPPLEMENTAL_KNOWLEDGE"]},
            "field": field_schema,
            "kind": {"type": "string", "enum": ["LIBRARIAN_JUDGMENT"]},
            "support": {"type": "string"},
        },
        "required": ["source", "field", "kind", "support"],
        "additionalProperties": False,
    }


def _external_evidence_schema():
    return {
        "type": "object",
        "properties": {
            "source": {"type": "string", "enum": ["EXTERNAL_METADATA"]},
            "evidence_option_id": {"type": "string"},
        },
        "required": ["source", "evidence_option_id"],
        "additionalProperties": False,
    }


def _feature_schema(supplemental_fields=None):
    return {
        "type": "object",
        "properties": {
            "feature": {
                "type": "string",
                "enum": list(FEATURE_DOMAINS),
            },
            "value": {"type": "string"},
            "evidence": {
                "anyOf": [
                    _external_evidence_schema(),
                    _supplemental_evidence_schema(supplemental_fields),
                ],
            },
        },
        "required": ["feature", "value", "evidence"],
        "additionalProperties": False,
    }


BOOK_PROFILE_SCHEMA = {
    "type": "object",
    "properties": {
        "features": {
            "type": "array",
            "items": _feature_schema(),
        },
    },
    "required": ["features"],
    "additionalProperties": False,
}


def _profile_schema(metadata):
    supplemental_knowledge = metadata.get("supplemental_knowledge") or {}
    return {
        **BOOK_PROFILE_SCHEMA,
        "properties": {
            "features": {
                **BOOK_PROFILE_SCHEMA["properties"]["features"],
                "items": _feature_schema(supplemental_knowledge),
            },
        },
    }


def _external_evidence_options(metadata):
    record = metadata.get("external_metadata") or {}
    options = []
    seen = set()
    for field in sorted(record):
        value = record[field]
        values = value if isinstance(value, list) else [value]
        for quote in values:
            if not isinstance(quote, (str, int, float, bool)):
                continue
            quote = str(quote).strip()
            if not quote or (field, quote) in seen:
                continue
            seen.add((field, quote))
            options.append({
                "id": f"E{len(options) + 1}",
                "field": field,
                "quote": quote,
            })
    return options


def _validate_profile(profile, metadata, external_options):
    if not isinstance(profile, dict) or set(profile) != {"features"}:
        raise ValueError("profile must contain only features")
    features = profile["features"]
    if not isinstance(features, list):
        raise ValueError("profile must classify every canonical feature")
    values = {}
    evidence = {}
    for record in features:
        if not isinstance(record, dict) or set(record) != {
            "feature", "value", "evidence",
        }:
            raise ValueError("each profile feature requires value and evidence")
        feature = record["feature"]
        if feature not in FEATURE_DOMAINS or feature in values:
            raise ValueError("profile features must be unique canonical dimensions")
        domain = FEATURE_DOMAINS[feature]
        value = record["value"]
        item = record["evidence"]
        if value not in domain:
            raise ValueError(f"invalid profile value: {feature}={value}")
        if not isinstance(item, dict) or item.get("source") not in {
            "EXTERNAL_METADATA", "SUPPLEMENTAL_KNOWLEDGE",
        }:
            raise ValueError("profile evidence source is invalid")
        if item["source"] == "EXTERNAL_METADATA":
            if set(item) != {"source", "evidence_option_id"}:
                raise ValueError("external profile evidence must select one option")
            option = external_options.get(item["evidence_option_id"])
            if option is None:
                raise ValueError("external profile evidence option is invalid")
            item = {
                "source": "EXTERNAL_METADATA",
                "field": option["field"],
                "kind": "VERBATIM_QUOTE",
                "support": option["quote"],
            }
        elif set(item) != {"source", "field", "kind", "support"}:
            raise ValueError("profile evidence has an invalid shape")
        elif not isinstance(item["field"], str) or not item["field"]:
            raise ValueError("profile evidence field is invalid")
        elif not isinstance(item["support"], str) or not item["support"]:
            raise ValueError("profile evidence support is invalid")
        elif item["field"] not in (metadata.get("supplemental_knowledge") or {}):
            raise ValueError("profile evidence must name a supplied source field")
        elif item["kind"] != "LIBRARIAN_JUDGMENT":
            raise ValueError(
                "supplemental profile evidence must be a librarian judgment"
            )
        values[feature] = value
        evidence[feature] = item
    if set(values) != set(FEATURE_DOMAINS):
        raise ValueError("profile must classify every canonical feature")
    return values, evidence


def profile_book(book, metadata, model=None, llm_configuration=None):
    llm_configuration = llm_configuration or ADVISOR_LLM
    model = llm_options(llm_configuration, model=model, task="book_profile")["model"]
    if not isinstance(metadata, dict) or not metadata.get("identity"):
        raise ValueError(f"Book knowledge is required before profiling {book['title']} by {book['author']}")
    external_options = {
        option["id"]: option
        for option in _external_evidence_options(metadata)
    }
    schema = _profile_schema(metadata)
    client = create_llm_client()
    messages = [
        {"role": "system", "content": BOOK_PROFILING_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps({
            "book": {"title": book["title"], "author": book["author"], "edition_hint": book.get("edition_hint")},
            "book_knowledge": metadata,
            "external_evidence_options": list(external_options.values()),
        }, ensure_ascii=False)},
    ]
    last_error = None
    last_raw = None
    for attempt in range(3):
        response = complete(
            client, actor=llm_configuration["actor"], task="book_profile",
            messages=messages,
            **llm_options(llm_configuration, model=model, task="book_profile"),
            schema_name="book_profile", schema=schema,
        )
        last_raw = response.choices[0].message.content
        try:
            features, feature_evidence = _validate_profile(
                parse_json_object(last_raw), metadata, external_options
            )
            return {
                **book,
                "metadata": metadata,
                "features": features,
                "feature_evidence": feature_evidence,
            }
        except ValueError as exc:
            last_error = exc
        if attempt < 2:
            messages += [
                {"role": "assistant", "content": last_raw or ""},
                {"role": "user", "content": (
                    f"Your previous response could not be accepted: {last_error}. "
                    "Return the complete profile again as valid JSON only."
                )},
            ]
    raise EnvironmentContentError(
        f"Book profiler failed after three attempts for {book['title']!r}: {last_error}. "
        f"Raw response: {last_raw!r}",
        stage="profile",
    )
