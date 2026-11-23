import hashlib
import json
import re
from pathlib import Path

from config import (
    ADVISOR_LLM,
    current_llm_provider,
    llm_options,
)
from completion import complete, parse_json_object, record_cache_usage
from feature_space import (
    FEATURE_DOMAINS,
    feature_definitions_text,
    normalize_revealed_preferences,
)
from llm_client import create_llm_client


QUERY_CONTEXT_EXAMPLES = (
    ("Space Opera?\n\nWhere should a newcomer begin?", "genre: space opera, with title evidence"),
    ("Ideally something published this decade", "no publication_period: a desired condition"),
    ("I am a retired nurse", "no audience: a description of the reader"),
    ("Nothing about shipwrecks", "no excluded_genre: a topic, not a genre"),
    ("I love a found-family setup", "no genre: a trope"),
    ("I mostly read on my commute", "no pace: a circumstance of the reader"),
    (
        "Westerns, maybe, though I would read outside that category too",
        "no genre: other genres are accepted",
    ),
    ("Only fast", "pace: fast; exclude slow and moderate"),
    ("Not slow", "pace: moderate or fast; exclude slow"),
    ("Seek mystery books", "genre: mystery"),
    ("Mysteries, but no westerns or romance", "genre: mystery; excluded_genre: westerns or romance"),
    ("Mystery or western", "genre alternatives: mystery or western"),
)


def _query_context_examples_text():
    return "\n".join(
        f"- Input: {query!r} -> {outcome}."
        for query, outcome in QUERY_CONTEXT_EXAMPLES
    )


QUERY_CONTEXT_EXTRACTION_PROMPT = """
You extract the explicit request context from a book-recommendation query.

Hard constraints are explicit requirements that a recommended Book must satisfy. Use only
these names: language, format, audience, author, genre, excluded_genre, publication_period.

Extract a hard constraint only when the User states a requirement or exclusion about the
recommended Book. A merely desired condition ("I would prefer", "ideally", "open to",
"a plus") is never a hard constraint, for any constraint name. Autodescriptions, past
reading, and the User's purpose are never constraints. `audience` means the target readership
of the recommended Book explicitly required by the User, never the User's own age or identity.
An explicitly requested genre ("recommend thrillers") is a requirement. Canonical reading-
experience dimensions such as pace and mood are always revealed preferences, never hard constraints.
Do not infer constraints from the language in which the query is written. Do not extract
reading purpose, topic, motivation, or anything unstated. A genre is a book-category
literal stated by the User. The first line of a forum request, before a blank line, may be the
User's post title: a genre stated there is explicit. Never infer a `genre` or `excluded_genre`
from an author, the title of a cited work, series,
analogy, example, theme, trope, trigger, quality, or a request to avoid a particular work.
Those details remain in the full query for the Recommenders; omit them from hard constraints.

Apply this decision procedure before writing JSON:
1. Identify an explicit requirement about the recommended Book. If it is only a preference,
   a description of the reader, a past read, a theme, trope, example, or circumstance, omit it.
2. Identify a literal book category in the post title or request body. It may become `genre` only
   when it is a category, not a trope, theme, mood, quality, or named work.
3. Identify a directly described reading experience. Map it to one canonical dimension only when
   the text describes that dimension itself; otherwise omit it.
4. When a phrase could describe more than one dimension, or when its mapping is uncertain, omit it.

If the User explicitly accepts other genres or categories, no genre mentioned elsewhere in the
query, including the post title, becomes `genre`. An explicit exclusion can still become
`excluded_genre`.

Synthetic examples:
__QUERY_CONTEXT_EXAMPLES__

Revealed preferences contain only canonical dimensions explicitly expressed by the User. Use these
canonical meanings. Omit a dimension unless the query directly describes its meaning:
__FEATURE_DEFINITIONS__

Represent each revealed preference as the ordered list of canonical values that remain possible
after applying the query. An exact preference is a one-value list. For example, "only fast"
becomes {"feature": "pace", "values": ["fast"], "evidence": "only fast",
"excluded_values": [{"value": "slow", "evidence": "only fast"}, {"value": "moderate",
"evidence": "only fast"}]}; "not slow" becomes {"feature": "pace", "values": ["moderate",
"fast"], "evidence": "not slow", "excluded_values": [{"value": "slow", "evidence":
"not slow"}]}. Never reveal which remaining value will
be sampled privately. Do not infer a preference merely from a genre unless the query explicitly
describes the corresponding reading experience. If every canonical value of a dimension remains
possible, omit that dimension because the query revealed no informative preference. Return empty
revealed preferences when no canonical dimension is expressed.

Every revealed preference must quote one non-empty contiguous span of the User query in
`evidence`. The quote must directly describe that reading experience. For every value omitted
from the feature domain, include one `excluded_values` item with that value and a contiguous
quote that explicitly contradicts it. Never infer it from a
cited Book, author, the title of a cited work, series, genre label, page count, coincidence of words, or a partial
list of canonical values, or the User's reading habits or circumstances (when, where, or how
they read). The evidence must describe the experience of the recommended Book, not the
situation of the reader. Do not omit canonical values unless the User text contradicts them.

Return JSON only. Represent constraints and preferences as lists. A preference item has
`feature`, `values`, `evidence`, and `excluded_values`; each exclusion item has `value` and `evidence`.

Use lowercase snake_case keys. Every constraint value must be one non-empty JSON string,
number, or boolean. Never use an array, object, or null as a constraint value.
The evidence must be a non-empty contiguous quote copied exactly from the User query and
must justify the requirement. Use each constraint name only once. Use `genre` for a genre
the User wants and `excluded_genre` for genres the User explicitly does not want. A value joined
by the literal word `or` means alternatives. Do not rewrite `/`, `,`, or `and` as `or`.
Do not encode an excluded genre as a second `genre`
constraint. Put all explicitly excluded genres in one `excluded_genre` value joined with
"or", and quote one contiguous span that contains every excluded genre. If no such span
supports a component, omit that component. For `genre` and `excluded_genre`, the quoted
evidence must include every genre component; never use a reading-experience value such as
`slow`, `fast`, or `dark` as a genre. Keep constraints or revealed_preferences empty when
the query does not explicitly express them.
"""
QUERY_CONTEXT_EXTRACTION_PROMPT = QUERY_CONTEXT_EXTRACTION_PROMPT.replace(
    "__QUERY_CONTEXT_EXAMPLES__", _query_context_examples_text(),
).replace("__FEATURE_DEFINITIONS__", feature_definitions_text())

QUERY_CONTEXT_CACHE_PROTOCOL_VERSION = "strict_query_context_v9"


class QueryContextSemanticError(ValueError):
    """The extractor exhausted its two attempts without producing a valid Q0."""


class QueryContextTechnicalError(RuntimeError):
    """The provider did not return a complete, schema-valid structured output."""


SUPPORTED_CONSTRAINT_NAMES = (
    "language",
    "format",
    "audience",
    "author",
    "genre",
    "excluded_genre",
    "publication_period",
)

_GENRE_CONSTRAINT_NAMES = frozenset({"genre", "excluded_genre"})
_GENRE_ALTERNATIVE_SEPARATOR = re.compile(r"\s+or\s+", re.IGNORECASE)
_GENRE_LABEL_SEPARATOR = re.compile(r"\s*(?:/|,|\band\b)\s*", re.IGNORECASE)
_SOFT_CONSTRAINT_EVIDENCE = re.compile(
    r"\b(?:prefer|ideally|open\s+to|a\s+plus)\b", re.IGNORECASE,
)


def _canonical_query_quote(quote, user_query):
    """Return the query's exact spelling for an exact or case-only quote."""
    if not isinstance(quote, str) or not quote:
        return None
    if quote in user_query:
        return quote
    matches = {
        user_query[index:index + len(quote)]
        for index in range(len(user_query) - len(quote) + 1)
        if user_query[index:index + len(quote)].casefold() == quote.casefold()
    }
    return matches.pop() if len(matches) == 1 else None


def _validate_constraint_evidence(quote):
    if _SOFT_CONSTRAINT_EVIDENCE.search(quote):
        raise ValueError(
            "a desired condition cannot support a hard constraint"
        )


def _normalize_constraint_lexeme(value):
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _genre_alternatives(value):
    return [
        alternative.strip()
        for component in _GENRE_ALTERNATIVE_SEPARATOR.split(value)
        if (alternative := component.strip())
    ]


def _genre_label_components(value):
    return [
        normalized
        for component in _GENRE_LABEL_SEPARATOR.split(value)
        if (normalized := _normalize_constraint_lexeme(component))
    ]


_FEATURE_VALUE_LEXEMES = frozenset(
    _normalize_constraint_lexeme(value)
    for domain in FEATURE_DOMAINS.values()
    for value in domain
)


def _validate_genre_constraint(name, value, evidence):
    if name not in _GENRE_CONSTRAINT_NAMES or not isinstance(value, str):
        return
    normalized_evidence = _normalize_constraint_lexeme(evidence)
    alternatives = _genre_alternatives(value)
    if not alternatives or any(
        re.search(
            rf"(?<!\w){re.escape(_normalize_constraint_lexeme(alternative))}",
            normalized_evidence,
        ) is None
        for alternative in alternatives
    ):
        raise ValueError(
            f"{name} constraint components must have lexical support in its evidence"
        )
    label_components = [
        component
        for alternative in alternatives
        for component in _genre_label_components(alternative)
    ]
    if any(component in _FEATURE_VALUE_LEXEMES for component in label_components):
        raise ValueError(
            f"{name} constraint cannot use a canonical reading-experience value"
        )


QUERY_CONTEXT_SCHEMA = {
    "type": "object",
    "properties": {
        "constraints": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "enum": list(SUPPORTED_CONSTRAINT_NAMES),
                    },
                    "value": {
                        "anyOf": [
                            {"type": "string"},
                            {"type": "number"},
                            {"type": "boolean"},
                        ],
                    },
                    "evidence": {"type": "string"},
                },
                "required": ["name", "value", "evidence"],
                "additionalProperties": False,
            },
        },
        # One branch per feature, so strict decoding can pair a feature only
        # with values from its own canonical domain.
        "revealed_preferences": {
            "type": "array",
            "items": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "feature": {"type": "string", "enum": [feature]},
                            "values": {
                                "type": "array",
                                "items": {"type": "string", "enum": list(domain)},
                            },
                            "evidence": {"type": "string"},
                            "excluded_values": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {"value": {"type": "string", "enum": list(domain)}, "evidence": {"type": "string"}},
                                    "required": ["value", "evidence"],
                                    "additionalProperties": False,
                                },
                            },
                        },
                        "required": ["feature", "values", "evidence", "excluded_values"],
                        "additionalProperties": False,
                    }
                    for feature, domain in FEATURE_DOMAINS.items()
                ],
            },
        },
    },
    "required": ["constraints", "revealed_preferences"],
    "additionalProperties": False,
}


def _validate_structured_output_schema(data):
    """Validate the provider's strict-output shape without a runtime dependency."""
    if not isinstance(data, dict) or set(data) != {
        "constraints",
        "revealed_preferences",
    }:
        raise ValueError("output must contain only constraints and revealed_preferences")
    constraints = data["constraints"]
    if not isinstance(constraints, list):
        raise ValueError("constraints must be an array")
    for item in constraints:
        if not isinstance(item, dict) or set(item) != {"name", "value", "evidence"}:
            raise ValueError("each constraint must contain only name, value, and evidence")
        if (
            not isinstance(item["name"], str)
            or item["name"] not in SUPPORTED_CONSTRAINT_NAMES
        ):
            raise ValueError("constraint name is outside the strict schema")
        value = item["value"]
        if not (
            isinstance(value, str)
            or isinstance(value, bool)
            or (isinstance(value, (int, float)) and not isinstance(value, bool))
        ):
            raise ValueError("constraint value is outside the strict schema")
        if not isinstance(item["evidence"], str):
            raise ValueError("constraint evidence is outside the strict schema")

    preferences = data["revealed_preferences"]
    if not isinstance(preferences, list):
        raise ValueError("revealed_preferences must be an array")
    for item in preferences:
        if not isinstance(item, dict) or set(item) != {"feature", "values", "evidence", "excluded_values"}:
            raise ValueError(
                "each revealed preference must contain feature, values, evidence, and excluded_values"
            )
        feature = item["feature"]
        values = item["values"]
        evidence = item["evidence"]
        excluded_values = item["excluded_values"]
        if (
            not isinstance(feature, str)
            or feature not in FEATURE_DOMAINS
            or not isinstance(values, list)
        ):
            raise ValueError("revealed preference is outside the strict schema")
        if any(not isinstance(value, str) or value not in FEATURE_DOMAINS[feature] for value in values):
            raise ValueError("revealed preference values are outside the strict schema")
        if not isinstance(evidence, str):
            raise ValueError("revealed preference evidence is outside the strict schema")
        if not isinstance(excluded_values, list):
            raise ValueError("revealed preference excluded_values is outside the strict schema")
        for excluded in excluded_values:
            if not isinstance(excluded, dict) or set(excluded) != {"value", "evidence"} or excluded["value"] not in FEATURE_DOMAINS[feature] or not isinstance(excluded["evidence"], str):
                raise ValueError("revealed preference exclusions are outside the strict schema")


def _normalize_context_shape(data, user_query):
    if isinstance(data, dict) and set(data) == {
        "constraints",
        "constraint_evidence",
        "revealed_preferences",
        "revealed_preference_evidence",
        "revealed_preference_exclusion_evidence",
    }:
        constraints = data["constraints"]
        evidence = data["constraint_evidence"]
        if not isinstance(constraints, dict) or not isinstance(evidence, dict):
            raise ValueError("cached constraints and evidence must be objects")
        if set(constraints) != set(evidence):
            raise ValueError("cached evidence must cover every constraint")
        for name, quote in evidence.items():
            canonical_quote = _canonical_query_quote(quote, user_query)
            if name not in SUPPORTED_CONSTRAINT_NAMES or canonical_quote is None:
                raise ValueError("cached constraint evidence must quote the query")
            _validate_constraint_evidence(canonical_quote)
            evidence[name] = canonical_quote
        preferences = data["revealed_preferences"]
        preference_evidence = data["revealed_preference_evidence"]
        exclusion_evidence = data["revealed_preference_exclusion_evidence"]
        if (
            not isinstance(preferences, dict)
            or not isinstance(preference_evidence, dict)
            or not isinstance(exclusion_evidence, dict)
        ):
            raise ValueError("cached revealed preferences and evidence must be objects")
        if set(preferences) != set(preference_evidence) or set(preferences) != set(exclusion_evidence):
            raise ValueError("cached preference evidence must cover every preference")
        for feature, quote in preference_evidence.items():
            canonical_quote = _canonical_query_quote(quote, user_query)
            if feature not in FEATURE_DOMAINS or canonical_quote is None:
                raise ValueError("cached preference evidence must quote the query")
            preference_evidence[feature] = canonical_quote
        for feature, excluded in exclusion_evidence.items():
            if feature not in FEATURE_DOMAINS or not isinstance(excluded, dict):
                raise ValueError("cached preference exclusions must be objects")
            expected = set(FEATURE_DOMAINS[feature]) - set(preferences[feature])
            if set(excluded) != expected:
                raise ValueError("cached preference exclusions must cover omitted values")
            for value, quote in excluded.items():
                canonical_quote = _canonical_query_quote(quote, user_query)
                if canonical_quote is None:
                    raise ValueError("cached preference exclusions must quote the query")
                excluded[value] = canonical_quote
        return data
    if not isinstance(data, dict) or set(data) != {
        "constraints",
        "revealed_preferences",
    }:
        raise ValueError(
            "output must contain only constraints and revealed_preferences"
        )

    constraints = data["constraints"]
    if not isinstance(constraints, list):
        raise ValueError("constraints must be a list")
    normalized_constraints = {}
    constraint_evidence = {}
    for item in constraints:
        if not isinstance(item, dict) or set(item) != {
            "name",
            "value",
            "evidence",
        }:
            raise ValueError(
                "each constraint must contain only name, value, and evidence"
            )
        name = item["name"]
        value = item["value"]
        evidence = item["evidence"]
        if name not in SUPPORTED_CONSTRAINT_NAMES:
            raise ValueError(f"unsupported constraint name: {name}")
        if name in normalized_constraints:
            raise ValueError("constraint names must be unique")
        evidence = _canonical_query_quote(evidence, user_query)
        if evidence is None:
            raise ValueError(
                "constraint evidence must be a contiguous quote from the query"
            )
        _validate_constraint_evidence(evidence)
        normalized_constraints[name] = value
        constraint_evidence[name] = evidence
    data["constraints"] = normalized_constraints
    data["constraint_evidence"] = constraint_evidence

    preferences = data.get("revealed_preferences")
    if isinstance(preferences, list):
        features = [
            item.get("feature") for item in preferences if isinstance(item, dict)
        ]
        if len(features) != len(preferences) or len(features) != len(set(features)):
            raise ValueError("revealed preference features must be unique")
        data["revealed_preferences"] = {
            item["feature"]: item.get("values")
            for item in preferences
        }
        data["revealed_preference_evidence"] = {
            item["feature"]: item.get("evidence")
            for item in preferences
        }
        for item in preferences:
            seen_excluded_values = set()
            for excluded in item.get("excluded_values", []):
                if not isinstance(excluded, dict):
                    continue
                value = excluded.get("value")
                if isinstance(value, str) and value in seen_excluded_values:
                    raise ValueError("revealed preference excluded values must be unique")
                if isinstance(value, str):
                    seen_excluded_values.add(value)
        data["revealed_preference_exclusion_evidence"] = {
            item["feature"]: {
                excluded.get("value"): excluded.get("evidence")
                for excluded in item.get("excluded_values", [])
                if isinstance(excluded, dict)
            }
            for item in preferences
        }
    return data


def _validate_context(data, user_query):
    data = _normalize_context_shape(data, user_query)
    if set(data) != {
        "constraints",
        "constraint_evidence",
        "revealed_preferences",
        "revealed_preference_evidence",
        "revealed_preference_exclusion_evidence",
    }:
        raise ValueError(
            "output must contain constraints, constraint_evidence, and revealed_preferences"
        )
    constraints = data["constraints"]
    if not isinstance(constraints, dict):
        raise ValueError("constraints must be an object")
    normalized_constraints = {}
    for name, value in constraints.items():
        if re.fullmatch(r"[a-z][a-z0-9_]*", name) is None:
            raise ValueError("constraint names must use lowercase snake_case")
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        if not isinstance(value, (str, int, float, bool)) or value == "":
            raise ValueError("constraint values must be non-empty JSON scalars")
        _validate_genre_constraint(name, value, data["constraint_evidence"][name])
        normalized_constraints[name] = value
    revealed_preferences = data["revealed_preferences"]
    normalized = normalize_revealed_preferences(revealed_preferences)
    preference_evidence = data["revealed_preference_evidence"]
    exclusion_evidence = data["revealed_preference_exclusion_evidence"]
    if not isinstance(preference_evidence, dict):
        raise ValueError("revealed preference evidence must be an object")
    if not isinstance(exclusion_evidence, dict):
        raise ValueError("revealed preference exclusion evidence must be an object")
    normalized_preference_evidence = {}
    normalized_exclusion_evidence = {}
    for feature in normalized:
        evidence = preference_evidence.get(feature)
        evidence = _canonical_query_quote(evidence, user_query)
        if evidence is None:
            raise ValueError(
                "revealed preference evidence must be a contiguous quote from the query"
            )
        normalized_preference_evidence[feature] = evidence
        expected_excluded = set(FEATURE_DOMAINS[feature]) - set(normalized[feature])
        excluded = exclusion_evidence.get(feature)
        if not isinstance(excluded, dict) or set(excluded) != expected_excluded:
            raise ValueError(
                "revealed preference exclusions must cover exactly the omitted values"
            )
        for value, quote in excluded.items():
            canonical_quote = _canonical_query_quote(quote, user_query)
            if canonical_quote is None:
                raise ValueError(
                    "revealed preference exclusion evidence must be a contiguous quote from the query"
                )
            excluded[value] = canonical_quote
        normalized_exclusion_evidence[feature] = dict(excluded)
    return {
        "constraints": normalized_constraints,
        "constraint_evidence": dict(data["constraint_evidence"]),
        "revealed_preferences": {
            feature: list(values)
            for feature, values in normalized.items()
        },
        "revealed_preference_evidence": normalized_preference_evidence,
        "revealed_preference_exclusion_evidence": normalized_exclusion_evidence,
    }


def _query_cache_protocol():
    return {
        "version": QUERY_CONTEXT_CACHE_PROTOCOL_VERSION,
        "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _query_cache_path(user_query, model, cache_dir):
    payload = {
        "provider": current_llm_provider(),
        "query": user_query.strip(),
        "model": model,
        "configuration": llm_options(
            ADVISOR_LLM,
            model=model,
            task="query_context",
        ),
        "prompt": QUERY_CONTEXT_EXTRACTION_PROMPT,
        "schema": QUERY_CONTEXT_SCHEMA,
        "protocol": _query_cache_protocol(),
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return Path(cache_dir) / f"{digest}.json"


def extract_query_context(user_query, model=None, cache_dir=None):
    if not isinstance(user_query, str) or not user_query.strip():
        raise ValueError("user_query must be a non-empty string")

    client = create_llm_client()
    options = llm_options(
        ADVISOR_LLM,
        model=model,
        task="query_context",
    )
    model = options["model"]
    cache_path = (
        _query_cache_path(user_query, model, cache_dir)
        if cache_dir is not None
        else None
    )
    if cache_path is not None and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            context = _validate_context(cached, user_query)
        except (OSError, json.JSONDecodeError, ValueError) as error:
            raise QueryContextTechnicalError(
                f"Cached query context is invalid: {error}"
            ) from error
        record_cache_usage("query_context", True)
        return context

    record_cache_usage("query_context", False)
    messages = [
        {"role": "system", "content": QUERY_CONTEXT_EXTRACTION_PROMPT},
        {"role": "user", "content": user_query},
    ]
    last_error = None
    semantic_error = None

    for attempt in range(2):
        response = complete(
            client,
            actor=ADVISOR_LLM["actor"],
            task="query_context",
            messages=messages,
            **options,
            schema_name="query_context",
            schema=QUERY_CONTEXT_SCHEMA,
        )
        choice = response.choices[0]
        raw = choice.message.content
        if getattr(choice, "finish_reason", None) == "length":
            last_error = QueryContextTechnicalError(
                "Query-context provider response was truncated"
            )
        else:
            try:
                parsed = parse_json_object(raw)
                _validate_structured_output_schema(parsed)
            except ValueError as exc:
                last_error = QueryContextTechnicalError(
                    "Query-context provider output was not complete structured output: "
                    f"{exc}"
                )
            else:
                try:
                    context = _validate_context(parsed, user_query)
                except ValueError as exc:
                    last_error = QueryContextSemanticError(str(exc))
                    semantic_error = last_error
                else:
                    if cache_path is not None:
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        temporary_path = cache_path.with_suffix(".tmp")
                        temporary_path.write_text(
                            json.dumps(context, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                        temporary_path.replace(cache_path)
                    return context

        if attempt == 0:
            messages += [
                {"role": "assistant", "content": raw or ""},
                {
                    "role": "user",
                    "content": (
                        "Return the extraction again as valid JSON in the required "
                        "structure. Each constraint value must be one scalar, never "
                        f"an array, object, or null. Error: {last_error}"
                    ),
                },
            ]

    final_error = semantic_error or last_error
    error_type = type(final_error)
    raise error_type(
        "Query-context extractor failed after retry: "
        f"{final_error}. Raw response: {raw}"
    )
