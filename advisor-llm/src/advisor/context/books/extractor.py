import json

from config import (
    ADVISOR_LLM,
    llm_options,
)
from completion import complete, parse_json_object
from feature_space import FEATURE_DOMAINS, feature_definitions_text
from recommender_identity import recommender_id_order
from llm_client import create_llm_client
from .errors import EnvironmentContentError


BOOK_EXTRACTION_SYSTEM_PROMPT = """You extract concrete Books and their Exposures from Recommender responses.

Return valid JSON in exactly this shape:
{
  "books": [
    {
      "title": "Book title",
      "author": "Author name or unknown",
      "edition_hint": null,
      "exposures": [
        {
          "recommender_id": "R1",
          "rank": 1,
          "visible_features": [{"feature": "pace", "value": "fast"}],
          "violated_constraints": []
        }
      ]
    }
  ]
}

Rules:
- Include only Books actually recommended in the supplied responses.
- edition_hint is a short bibliographic detail only when explicitly stated in the recommendation;
  otherwise use null. Do not infer an edition from a title, author, or series.
- Do not invent Books, authors, editions, series volumes, or visible characteristics.
- Merge duplicate mentions of the same semantic Book.
- Preserve one Exposure for every Recommender that recommended the Book.
- A Book has at most one Exposure per Recommender, even if that Recommender repeats it.
- rank is the Book's 1-based recommendation position inside that Recommender's response.
- For each recommender_id, ranks must be unique. Never reuse the same rank for two
  Books from the same Recommender response.
- For an unnumbered list, infer rank from presentation order.
- visible_features is a list containing only characteristics supported by the text of that specific recommendation. Omit absent, ambiguous, or unresolved dimensions.
- violated_constraints contains only names from the supplied query_constraints whose violation is explicitly supported by that recommendation text. Absence of evidence is not a violation.
- Use these canonical meanings for visible_features:
""" + feature_definitions_text() + """
- If a series and a specific volume from that series are the same recommendation, keep only the concrete Book.
- If only a series is recommended and no volume is identified, keep the series mention rather than inventing a volume.
- Normalize abbreviated and full-title mentions of the same Book when they clearly refer to the same work.
- Do not treat explanatory mentions, comparisons, or contextual Books as recommendations.
- Use "unknown" only when the author is unavailable in the recommendation text.
- Do not add commentary outside the JSON.
"""


def _book_extraction_schema(recommender_ids, constraint_names):
    constraint_names = list(constraint_names)
    violated_constraints = {
        "type": "array",
        "items": (
            {"type": "string", "enum": constraint_names}
            if constraint_names
            else {"type": "string"}
        ),
    }

    feature_values = sorted({
        value
        for values in FEATURE_DOMAINS.values()
        for value in values
    })

    return {
        "type": "object",
        "properties": {
            "books": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "author": {"type": "string"},
                        "edition_hint": {
                            "anyOf": [
                                {"type": "string"},
                                {"type": "null"},
                            ],
                        },
                        "exposures": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "recommender_id": {
                                        "type": "string",
                                        "enum": list(recommender_ids),
                                    },
                                    "rank": {"type": "integer"},
                                    "visible_features": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "feature": {
                                                    "type": "string",
                                                    "enum": list(FEATURE_DOMAINS),
                                                },
                                                "value": {
                                                    "type": "string",
                                                    "enum": feature_values,
                                                },
                                            },
                                            "required": ["feature", "value"],
                                            "additionalProperties": False,
                                        },
                                    },
                                    "violated_constraints": violated_constraints,
                                },
                                "required": [
                                    "recommender_id",
                                    "rank",
                                    "visible_features",
                                    "violated_constraints",
                                ],
                                "additionalProperties": False,
                            },
                        },
                    },
                    # Strict Structured Outputs requires every declared
                    # property to be required. The nullable union preserves
                    # the semantic optionality of edition_hint.
                    "required": [
                        "title",
                        "author",
                        "edition_hint",
                        "exposures",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["books"],
        "additionalProperties": False,
    }


def _normalize_extraction_shape(data):
    if not isinstance(data, dict) or not isinstance(data.get("books"), list):
        return data

    for book in data["books"]:
        if not isinstance(book, dict) or not isinstance(book.get("exposures"), list):
            continue
        book.setdefault("edition_hint", None)
        for exposure in book["exposures"]:
            if not isinstance(exposure, dict):
                continue
            visible_features = exposure.get("visible_features")
            if isinstance(visible_features, list):
                normalized = {}
                conflicted = set()
                for item in visible_features:
                    if (
                        not isinstance(item, dict)
                        or set(item) != {"feature", "value"}
                    ):
                        raise ValueError(
                            "visible features must contain feature and value"
                        )
                    feature = item["feature"]
                    value = item["value"]
                    if feature in normalized and normalized[feature] != value:
                        conflicted.add(feature)
                    else:
                        normalized.setdefault(feature, value)
                exposure["visible_features"] = {
                    feature: value
                    for feature, value in normalized.items()
                    if feature not in conflicted
                }
    return data


def _validate_extraction(data, recommender_ids, query_constraints):
    if not isinstance(data, dict) or set(data) != {"books"}:
        raise ValueError("top-level JSON must contain books")
    if not isinstance(data["books"], list):
        raise ValueError("books must be a list")

    positions = set()
    for book in data["books"]:
        if not isinstance(book, dict) or set(book) != {
            "title",
            "author",
            "edition_hint",
            "exposures",
        }:
            raise ValueError("each Book must contain title, author, and exposures")
        if not isinstance(book["title"], str) or not book["title"].strip():
            raise ValueError("Book title must be a non-empty string")
        if not isinstance(book["author"], str) or not book["author"].strip():
            raise ValueError("Book author must be a non-empty string")
        if book["edition_hint"] is not None and (
            not isinstance(book["edition_hint"], str)
            or not book["edition_hint"].strip()
        ):
            raise ValueError("edition_hint must be a non-empty string or null")
        if not isinstance(book["exposures"], list) or not book["exposures"]:
            raise ValueError("each Book must have at least one Exposure")

        seen_recommenders = set()
        for exposure in book["exposures"]:
            exposure.setdefault("violated_constraints", [])
            if not isinstance(exposure, dict) or set(exposure) != {
                "recommender_id",
                "rank",
                "visible_features",
                "violated_constraints",
            }:
                raise ValueError(
                    "each Exposure must contain recommender_id, rank, and visible_features"
                )

            recommender_id = exposure["recommender_id"]
            rank = exposure["rank"]
            if recommender_id not in recommender_ids:
                raise ValueError(f"Unknown recommender_id: {recommender_id}")
            if recommender_id in seen_recommenders:
                raise ValueError(
                    f"Book {book['title']!r} appears more than once in "
                    f"{recommender_id}; keep only its first Exposure"
                )
            if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
                raise ValueError("Exposure rank must be a positive integer")
            if (recommender_id, rank) in positions:
                raise ValueError("Exposure positions must be unique per Recommender")

            visible_features = exposure["visible_features"]
            if not isinstance(visible_features, dict):
                raise ValueError("visible_features must be an object")
            for feature, value in visible_features.items():
                if feature not in FEATURE_DOMAINS or value not in FEATURE_DOMAINS[feature]:
                    raise ValueError(f"Invalid visible feature: {feature}={value}")

            violated_constraints = exposure["violated_constraints"]
            if (
                not isinstance(violated_constraints, list)
                or len(violated_constraints) != len(set(violated_constraints))
                or any(
                    not isinstance(name, str) or name not in query_constraints
                    for name in violated_constraints
                )
            ):
                raise ValueError("violated_constraints must name supplied constraints")

            seen_recommenders.add(recommender_id)
            positions.add((recommender_id, rank))

    return data


def _discard_invalid_visible_features(data):
    if not isinstance(data, dict) or not isinstance(data.get("books"), list):
        return

    for book in data["books"]:
        if not isinstance(book, dict):
            continue
        exposures = book.get("exposures")
        if not isinstance(exposures, list):
            continue
        for exposure in exposures:
            if not isinstance(exposure, dict):
                continue
            visible_features = exposure.get("visible_features")
            if not isinstance(visible_features, dict):
                continue
            exposure["visible_features"] = {
                feature: value
                for feature, value in visible_features.items()
                if feature in FEATURE_DOMAINS
                and value in FEATURE_DOMAINS[feature]
            }


def _normalize_duplicate_exposure_positions(data):
    if not isinstance(data, dict) or not isinstance(data.get("books"), list):
        return

    exposures_by_recommender = {}
    for book in data["books"]:
        if not isinstance(book, dict) or not isinstance(book.get("exposures"), list):
            continue
        for exposure in book["exposures"]:
            if not isinstance(exposure, dict):
                continue
            recommender_id = exposure.get("recommender_id")
            rank = exposure.get("rank")
            if (
                not isinstance(recommender_id, str)
                or not isinstance(rank, int)
                or isinstance(rank, bool)
                or rank < 1
            ):
                continue
            exposures_by_recommender.setdefault(recommender_id, []).append(exposure)

    for exposures in exposures_by_recommender.values():
        ranks = [exposure["rank"] for exposure in exposures]
        if len(ranks) == len(set(ranks)):
            continue
        for rank, exposure in enumerate(exposures, start=1):
            exposure["rank"] = rank


def extract_recommendation_batch(
    recommender_outputs,
    model=None,
    request_id=None,
    query_constraints=None,
):
    model = llm_options(
        ADVISOR_LLM,
        model=model,
        task="book_extraction",
    )["model"]
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("request_id must be a non-empty string")

    query_constraints = dict(query_constraints or {})
    client = create_llm_client()
    messages = [
        {"role": "system", "content": BOOK_EXTRACTION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "query_constraints": query_constraints,
                    "responses": [
                        {
                            "recommender_id": item["recommender_id"],
                            "response": item["response"],
                        }
                        for item in recommender_outputs
                    ],
                },
                ensure_ascii=False,
            ),
        },
    ]
    recommender_ids = {
        output["recommender_id"] for output in recommender_outputs
    }
    raw = None
    raw_responses = []
    extracted = None
    last_error = None

    for attempt in range(2):
        response = complete(
            client,
            actor=ADVISOR_LLM["actor"],
            task="book_extraction",
            messages=messages,
            **llm_options(
                ADVISOR_LLM,
                model=model,
                task="book_extraction",
            ),
            schema_name="book_extraction",
            schema=_book_extraction_schema(
                    sorted(recommender_ids),
                    sorted(query_constraints),
                ),
        )
        raw = response.choices[0].message.content
        raw_responses.append(raw)

        try:
            parsed = _normalize_extraction_shape(parse_json_object(raw))
            if attempt == 1:
                _discard_invalid_visible_features(parsed)
                _normalize_duplicate_exposure_positions(parsed)
            extracted = _validate_extraction(
                parsed,
                recommender_ids,
                query_constraints,
            )
            break
        except ValueError as exc:
            last_error = exc

        if attempt == 0:
            messages = messages[:2] + [
                {
                    "role": "user",
                    "content": (
                        "The previous output was incomplete or invalid. Return "
                        "the complete extraction again as compact valid JSON "
                        "in the required structure. Preserve the exact 1-based "
                        "order of each Recommender response, and ensure every "
                        "recommender_id and rank pair occurs only once. If the "
                        "error identifies a duplicated Book and "
                        "Recommender, retain only that Book's first Exposure for "
                        "that Recommender; do not invent a replacement Book. "
                        "each visible feature at most once per Exposure; if two "
                        "values conflict, omit that feature. Remove unsupported "
                        "or invalid visible features instead of remapping or "
                        f"inventing a value. Error: {last_error}"
                    ),
                },
            ]

    if extracted is None:
        raise EnvironmentContentError(
            "Book extractor returned invalid output after retry: "
            f"{last_error}. Raw responses: "
            f"{json.dumps(raw_responses, ensure_ascii=False)}",
            stage="extraction",
        )

    books = extracted["books"]
    for index, book in enumerate(books, start=1):
        book["book_id"] = f"B{index:02d}"
        book["recommended_by"] = sorted(
            {
                exposure["recommender_id"]
                for exposure in book["exposures"]
            },
            key=recommender_id_order,
        )

    exposures = sorted(
        (
            (book, exposure)
            for book in books
            for exposure in book["exposures"]
        ),
        key=lambda item: (
            item[1]["rank"],
            recommender_id_order(item[1]["recommender_id"]),
        ),
    )
    for index, (book, exposure) in enumerate(exposures, start=1):
        exposure.update({
            "exposure_id": f"E{index:02d}",
            "book_id": book["book_id"],
            "request_id": request_id,
            "active": True,
            "seen": False,
        })

    return {
        "books": books,
    }


def extract_books(
    recommender_outputs,
    model=None,
    request_id=None,
    query_constraints=None,
):
    return extract_recommendation_batch(
        recommender_outputs,
        model=model,
        request_id=request_id,
        query_constraints=query_constraints,
    )["books"]
