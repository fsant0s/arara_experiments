"""Policy-specific parameter selection for a Planner-selected GUIDE."""

from hashlib import sha256
import json

from config import ADVISOR_LLM, llm_options, llm_task_provider, use_llm_provider
from completion import complete, complete_request_snapshot, parse_json_object, response_usage
from llm_client import create_llm_client

from ..selector_contract import assert_advisor_context
from .structural_parameters import structural_selection


GUIDE_SPECIALIST_SYSTEM_PROMPT = """
You are the GUIDE_PARAMETER_SPECIALIST for one already-fixed GUIDED_REVIEW
action. You cannot change the action or its order. Select exactly one
canonical, still-undisclosed feature for each Book whose disclosure domain is
non-empty. Use only the supplied public context. The
Planner intent is a high-level audit objective, never a constraint or a
parameter instruction. For REVEAL_NEW_FACTS, prefer an undisclosed fact that
corrects a public claim, resolves a public conflict, or is otherwise genuinely
new to the User; do not favor an empty confirmation when another valid
disclosure exists. For CORRECT_RECOMMENDER_CLAIMS, select a canonical fact that
conflicts with a public recommender claim when one is available. CHANGE_NEXT_BOOK
concerns the order, which the environment fixes. Do not infer latent
preferences, utility, reserve, attention, draws, or future processing.

PUBLIC_BOOK_PROJECTION is a deterministic summary of the supplied public
facts, not a prediction of acceptance. The environment orders eligible Books by decreasing
matching_revealed_preference_count and keeps their supplied eligible_book_ids
order for ties. For every eligible Book and under every Planner intent, first
choose an allowed disclosure from its matching_revealed_feature_ids that its
public description does not already show: a visible matching fact is the
reason a later book talk about that Book needs. Otherwise choose one that
corrects a conflicting
public recommender claim. If neither exists, choose another allowed disclosure
that is genuinely new rather than a bare public confirmation.

Return JSON only with guide_feature_ids. Do not include an order, an
action, a reason, an impossibility claim, or any other field.
""".strip()


def _domains(guide_context):
    books = guide_context.get("eligible_books", [])
    if not isinstance(books, list):
        raise ValueError("Guide specialist context requires eligible_books")
    book_ids = []
    domains = {}
    for book in books:
        if not isinstance(book, dict) or not isinstance(book.get("book_id"), str):
            raise ValueError("Guide specialist Book must have a book_id")
        book_id = book["book_id"]
        domain = book.get("disclosure_feature_ids", [])
        if (
            book_id in domains
            or not isinstance(domain, list)
            or not all(isinstance(feature_id, str) for feature_id in domain)
            or len(domain) != len(set(domain))
        ):
            raise ValueError("Guide specialist disclosure domains are invalid")
        book_ids.append(book_id)
        domains[book_id] = list(domain)
    return book_ids, domains


def guide_specialist_response_schema(*, guide_book_ids, guide_feature_domains):
    """Closed provider schema for a fixed GUIDE parameterization.

    Unlike the legacy generic selector schema, this has a fixed action and can
    therefore represent the Book-ID map directly as a strict object.
    """
    selected_domains = {
        book_id: list(guide_feature_domains[book_id])
        for book_id in guide_book_ids
        if guide_feature_domains.get(book_id)
    }
    return {
        "type": "object",
        "properties": {
            "guide_feature_ids": {
                "type": "object",
                "properties": {
                    book_id: {
                        "type": "string",
                        "enum": feature_ids,
                    }
                    for book_id, feature_ids in selected_domains.items()
                },
                "required": list(selected_domains),
                "additionalProperties": False,
            },
        },
        "required": ["guide_feature_ids"],
        "additionalProperties": False,
    }


def validate_guide_specialist_output(
    raw,
    *,
    guide_book_ids,
    guide_feature_domains,
    guide_order,
):
    """Validate the per-Book features; the environment supplies the order."""
    empty = {
        "validation_status": "INVALID",
        "validation_reason": None,
        "validation_violations": [],
        "parsed": None,
    }
    if raw is None or (isinstance(raw, str) and raw.strip().upper() == "NONE"):
        return {**empty, "validation_reason": "REFUSAL", "validation_violations": ["REFUSAL"]}
    try:
        parsed = dict(parse_json_object(raw))
    except ValueError:
        return {**empty, "validation_reason": "INVALID_JSON", "validation_violations": ["INVALID_JSON"]}
    expected_fields = {"guide_feature_ids"}
    if expected_fields - set(parsed):
        return {**empty, "validation_reason": "MISSING_FIELD", "validation_violations": ["MISSING_FIELD"]}
    if set(parsed) - expected_fields:
        return {**empty, "validation_reason": "EXTRA_FIELD", "validation_violations": ["EXTRA_FIELD"]}
    features = parsed["guide_feature_ids"]
    if not isinstance(features, dict):
        return {**empty, "validation_reason": "INCOMPATIBLE_PARAMETER", "validation_violations": ["INCOMPATIBLE_PARAMETER"]}
    expected_books = {
        book_id for book_id in guide_book_ids
        if guide_feature_domains.get(book_id)
    }
    if set(features) != expected_books:
        return {**empty, "validation_reason": "INVALID_GUIDE_FEATURE_BOOKS", "validation_violations": ["INVALID_GUIDE_FEATURE_BOOKS"]}
    invalid = [
        book_id for book_id, feature_id in features.items()
        if not isinstance(feature_id, str)
        or feature_id not in guide_feature_domains.get(book_id, [])
    ]
    if invalid:
        return {**empty, "validation_reason": "INVALID_GUIDE_FEATURE", "validation_violations": ["INVALID_GUIDE_FEATURE"]}
    return {
        **empty,
        "validation_status": "VALID",
        "parsed": {
            "guide_order": list(guide_order),
            "guide_feature_ids": dict(features),
        },
    }


def _projected_guide_order(guide_context, guide_book_ids):
    """Return the deterministic public order required when a projection exists."""
    projection = guide_context.get("public_book_projection")
    if projection is None:
        return None
    if not isinstance(projection, dict):
        raise ValueError("Guide public projection must be an object")
    rows = projection.get("books")
    if not isinstance(rows, list):
        raise ValueError("Guide public projection must contain Books")
    counts = {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("book_id"), str)
            or not isinstance(row.get("matching_revealed_preference_count"), int)
            or isinstance(row["matching_revealed_preference_count"], bool)
        ):
            raise ValueError("Guide public projection has an invalid Book row")
        counts[row["book_id"]] = row["matching_revealed_preference_count"]
    if set(counts) != set(guide_book_ids) or len(counts) != len(guide_book_ids):
        raise ValueError("Guide public projection does not match the Guide domain")
    index = {book_id: position for position, book_id in enumerate(guide_book_ids)}
    return sorted(
        guide_book_ids,
        key=lambda book_id: (-counts[book_id], index[book_id]),
    )


def _guide_order(guide_context, guide_book_ids):
    """The executed Guide order: the public projection's, else the supplied one.

    The order is never a specialist choice. Without a projection every Book
    ties, so the supplied eligible order is the projection order.
    """
    projected = _projected_guide_order(guide_context, guide_book_ids)
    return projected if projected is not None else list(guide_book_ids)


def structural_guide_selection(guide_context):
    """Return the unique Guide parameterization, or ``None`` if LLM work remains."""
    book_ids, domains = _domains(guide_context)
    action_card = {
        "action": "GUIDED_REVIEW",
        "parameters": {
            "guide_feature_ids": {"domains_by_book": domains},
        },
    }
    return structural_selection(
        "GUIDED_REVIEW",
        {
            "advisor_catalog": [
                {
                    "book_id": book_id,
                    "hard_constraint_violations": [],
                    "exposures": [{
                        "active": True,
                        "processed": False,
                        "rank": index,
                    }],
                }
                for index, book_id in enumerate(book_ids)
            ],
            "action_cards": [action_card],
        },
    )


def _public_claim_values(book, feature_id):
    """Return every public recommender claim for one Book feature."""
    return [
        claims[feature_id]
        for claims in book.get("recommender_feature_claims", [])
        if isinstance(claims, dict) and feature_id in claims
    ]


def _is_confirmatory_disclosure(book, feature_id):
    """Whether disclosing this canonical fact merely confirms public claims."""
    canonical_features = book.get("canonical_features", {})
    if feature_id not in canonical_features:
        return False
    claim_values = _public_claim_values(book, feature_id)
    return bool(claim_values) and all(
        value == canonical_features[feature_id]
        for value in claim_values
    )


def guide_intent_audit(intent, selection, guide_context):
    """Audit a Guide objective from its public, executed effect only."""
    if intent is None:
        return {"status": "NOT_PROVIDED"}
    book_ids, domains = _domains(guide_context)
    current_queue = guide_context.get("current_process_queue", [])
    current_next_book_id = current_queue[0] if current_queue else None
    objective = intent.get("objective")
    selected_order = selection.get("guide_order", [])
    selected_features = selection.get("guide_feature_ids", {})
    books_by_id = {
        book["book_id"]: book
        for book in guide_context.get("eligible_books", [])
        if isinstance(book, dict) and isinstance(book.get("book_id"), str)
    }
    correctable_pairs = {
        (book["book_id"], feature_id)
        for book in guide_context.get("eligible_books", [])
        for claims in book.get("recommender_feature_claims", [])
        if isinstance(claims, dict)
        for feature_id, claimed_value in claims.items()
        if book.get("canonical_features", {}).get(feature_id) != claimed_value
        and feature_id in domains.get(book["book_id"], [])
    }
    if objective == "CHANGE_NEXT_BOOK":
        satisfiable = (
            current_next_book_id is not None
            and any(book_id != current_next_book_id for book_id in book_ids)
        )
        satisfied = (
            isinstance(selected_order, list)
            and bool(selected_order)
            and selected_order[0] != current_next_book_id
        )
    elif objective == "REVEAL_NEW_FACTS":
        nonconfirming_pairs = {
            (book_id, feature_id)
            for book_id, domain in domains.items()
            for feature_id in domain
            if not _is_confirmatory_disclosure(
                books_by_id[book_id], feature_id,
            )
        }
        avoidable_confirmation_pairs = {
            (book_id, feature_id)
            for book_id, feature_id in selected_features.items()
            if (
                book_id in books_by_id
                and feature_id in domains.get(book_id, [])
                and _is_confirmatory_disclosure(
                    books_by_id[book_id], feature_id,
                )
                and any(
                    (book_id, alternative_feature_id) in nonconfirming_pairs
                    for alternative_feature_id in domains[book_id]
                    if alternative_feature_id != feature_id
                )
            )
        }
        satisfiable = bool(nonconfirming_pairs)
        # A valid Guide chooses one feature per eligible Book. A confirmation
        # is only a policy error when that same Book had a non-confirmatory
        # public disclosure available.
        satisfied = bool(selected_features) and not avoidable_confirmation_pairs
    elif objective == "CORRECT_RECOMMENDER_CLAIMS":
        satisfiable = bool(correctable_pairs)
        satisfied = any(
            (book_id, feature_id) in correctable_pairs
            for book_id, feature_id in selected_features.items()
        )
    else:
        satisfiable = False
        satisfied = False
    if not satisfiable:
        result = {
            "status": "UNSATISFIABLE",
            "objective": objective,
            "current_next_book_id": current_next_book_id,
        }
        if objective == "REVEAL_NEW_FACTS":
            result.update({
                "nonconfirming_disclosure_count": len(nonconfirming_pairs),
                "avoidable_confirmation_count": len(
                    avoidable_confirmation_pairs
                ),
            })
        return result
    result = {
        "status": (
            "SATISFIABLE_SATISFIED"
            if satisfied else "SATISFIABLE_NOT_SATISFIED"
        ),
        "objective": objective,
        "current_next_book_id": current_next_book_id,
        "next_book_id": selected_order[0] if selected_order else None,
    }
    if objective == "REVEAL_NEW_FACTS":
        result.update({
            "nonconfirming_disclosure_count": len(nonconfirming_pairs),
            "avoidable_confirmation_count": len(avoidable_confirmation_pairs),
        })
    return result


def _invalid_selection(raw, usage, finish_reason, reason):
    return {
        "validation_status": "INVALID",
        "validation_reason": reason,
        "guide_order": [],
        "guide_feature_ids": {},
        "attempt_count": 1,
        "logical_call_count": 1,
        "validation_attempts": [{
            "attempt": 1,
            "stage": "GUIDE_SPECIALIST_SELECTION",
            "validation_status": "INVALID",
            "validation_reason": reason,
            "response_sha256": sha256(str(raw).encode("utf-8")).hexdigest(),
            "usage": usage,
            "finish_reason": finish_reason,
            "truncated": finish_reason == "length",
        }],
    }


def select_llm_guide_specialist(guide_context, *, model=None):
    """Make one Guide-feature call for an already fixed action and order, with no retry."""
    assert_advisor_context({"guide_specialist_context": guide_context})
    book_ids, domains = _domains(guide_context)
    order = _guide_order(guide_context, book_ids)
    if not book_ids:
        raise ValueError("An empty Guide domain must use STRUCTURAL_SINGLETON")
    provider = llm_task_provider(ADVISOR_LLM, "guide_specialist")
    with use_llm_provider(provider):
        options = llm_options(ADVISOR_LLM, model=model, task="guide_specialist")
        messages = [
            {"role": "system", "content": GUIDE_SPECIALIST_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(guide_context, ensure_ascii=False, sort_keys=True)},
        ]
        schema = guide_specialist_response_schema(
            guide_book_ids=book_ids,
            guide_feature_domains=domains,
        )
        request_snapshot = complete_request_snapshot(
            actor=ADVISOR_LLM["actor"],
            task="guide_specialist",
            context=guide_context,
            messages=messages,
            schema_name="advisor_guide_parameters",
            schema=schema,
            options=options,
            decision_rule="A2_GUIDE_FIXED_ACTION_PARAMETERIZATION",
        )
        response = complete(
            create_llm_client(),
            actor=ADVISOR_LLM["actor"],
            task="guide_specialist",
            messages=messages,
            schema_name="advisor_guide_parameters",
            schema=schema,
            **options,
        )
    raw = response.choices[0].message.content
    usage = response_usage(response)
    finish_reason = getattr(response.choices[0], "finish_reason", None)
    if finish_reason == "length":
        return {
            **_invalid_selection(raw, usage, finish_reason, "TRUNCATED_OUTPUT"),
            "guide_request_snapshot": request_snapshot,
        }
    validation = validate_guide_specialist_output(
        raw,
        guide_book_ids=book_ids,
        guide_feature_domains=domains,
        guide_order=order,
    )
    if validation["validation_status"] != "VALID":
        return {
            **_invalid_selection(raw, usage, finish_reason, validation["validation_reason"]),
            "guide_request_snapshot": request_snapshot,
        }
    return {
        "validation_status": "VALID",
        "validation_reason": None,
        **validation["parsed"],
        "attempt_count": 1,
        "logical_call_count": 1,
        "guide_request_snapshot": request_snapshot,
        "validation_attempts": [{
            "attempt": 1,
            "stage": "GUIDE_SPECIALIST_SELECTION",
            "validation_status": "VALID",
            "validation_reason": None,
            "response_sha256": sha256(str(raw).encode("utf-8")).hexdigest(),
            "usage": usage,
            "finish_reason": finish_reason,
            "truncated": False,
        }],
    }
