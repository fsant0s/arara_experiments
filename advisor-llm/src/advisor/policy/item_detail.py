"""Parameter selection for a User-initiated ITEM_DETAIL.

The principal Model-1 path uses the deterministic common rule.  The LLM
specialist below is retained only for an explicitly enabled architecture
ablation.
"""

from hashlib import sha256
import json

from config import ADVISOR_LLM, llm_options, llm_task_provider, use_llm_provider
from completion import complete, complete_request_snapshot, parse_json_object, response_usage
from llm_client import create_llm_client

from ..selector_contract import assert_advisor_context
from .structural_parameters import structural_feature_parameterization


ITEM_DETAIL_SYSTEM_PROMPT = """
You are selecting one canonical feature to answer a User's generic request for
more detail about one Book. Select exactly one feature_id from D_EFF. D_EFF
contains only canonical facts whose disclosure can still change the User's
effective evidence. Prefer a concrete clarification or correction whose
relation to an already public preference is understandable to the User. Do not
choose arbitrarily when such a public relation distinguishes D_EFF features,
and do not claim that any feature guarantees a choice. Do not infer private
preference, reserve, utility, draws, or a future choice.
Return JSON only with one feature_id.
""".strip()


def item_detail_response_schema(feature_ids):
    """Return the schema for the only model-selected parameter.

    The environment fixes the Book before calling this specialist.  The model
    must therefore never receive a choice to redirect the request.
    """
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "feature_id": {"type": "string", "enum": list(feature_ids)},
        },
        "required": ["feature_id"],
    }


def _valid_selection(
    book_id,
    feature_id,
    policy,
    *,
    selection_origin=None,
    parameter_source=None,
):
    return {
        "validation_status": "VALID",
        "validation_reason": None,
        "book_id": book_id,
        "feature_id": feature_id,
        "policy": policy,
        "attempt_count": 0,
        "logical_call_count": 0,
        "validation_attempts": [],
        "selection_origin": selection_origin or policy,
        "parameter_source": parameter_source or (
            "STRUCTURAL_SINGLETON"
            if selection_origin == "STRUCTURAL_SINGLETON"
            else "ITEM_DETAIL_SPECIALIST"
            if policy == "LLM_ADVISOR_POLICY"
            else "FIXED_RULE"
            if policy == "FIXED_PRIORITY_POLICY"
            else "UNIFORM_DRAW"
            if policy == "UNIFORM_ACTION_POLICY"
            else "HEURISTIC_RULE"
        ),
    }


def select_common_item_detail_feature(book_id, feature_ids):
    """Choose the first valid D_eff gap in canonical feature order.

    ``effective_detail_feature_ids`` is already generated in FEATURE_DOMAINS
    order.  This rule is intentionally shared by every principal policy; it
    consumes neither a model call nor policy-specific RNG.
    """
    if not isinstance(feature_ids, list) or not all(
        isinstance(feature_id, str) for feature_id in feature_ids
    ):
        raise ValueError("ITEM_DETAIL D_eff must be a list of feature IDs")
    if not feature_ids:
        raise ValueError("ITEM_DETAIL D_eff must not be empty")
    return _valid_selection(
        book_id,
        feature_ids[0],
        "COMMON_ITEM_DETAIL_RULE",
        selection_origin="COMMON_ITEM_DETAIL_RULE",
        parameter_source="COMMON_ITEM_DETAIL_RULE",
    )


def structural_item_detail_selection(book_id, feature_ids, policy):
    """Return a unique D_eff choice without any policy/model call."""
    if not isinstance(feature_ids, list) or not all(
        isinstance(feature_id, str) for feature_id in feature_ids
    ):
        raise ValueError("ITEM_DETAIL D_eff must be a list of feature IDs")
    parameterization = structural_feature_parameterization(feature_ids)
    if parameterization["status"] == "EMPTY_DOMAIN":
        raise ValueError("ITEM_DETAIL D_eff must not be empty")
    if parameterization["status"] != "UNIQUE_PARAMETERIZATION":
        return None
    return _valid_selection(
        book_id,
        parameterization["feature_id"],
        policy,
        selection_origin="STRUCTURAL_SINGLETON",
    )


def _invalid_selection(book_id, raw, usage, finish_reason, reason):
    return {
        "validation_status": "INVALID",
        "validation_reason": reason,
        "book_id": book_id,
        "feature_id": None,
        "policy": "LLM_ADVISOR_POLICY",
        "failure_origin": "ITEM_DETAIL_SPECIALIST",
        "failure_consequence": "UNANSWERED",
        "attempt_count": 1,
        "logical_call_count": 1,
        "validation_attempts": [{
            "attempt": 1,
            "stage": "ITEM_DETAIL_SELECTION",
            "validation_status": "INVALID",
            "validation_reason": reason,
            "response_sha256": sha256(str(raw).encode("utf-8")).hexdigest(),
            "usage": usage,
            "finish_reason": finish_reason,
        }],
    }


def select_llm_item_detail_feature(detail_context, *, model=None):
    """Make one LLM call selecting a feature from D_eff, with no retry."""
    assert_advisor_context({"item_detail_context": detail_context})
    book = detail_context.get("book", {})
    book_id = book.get("book_id")
    feature_ids = detail_context.get("effective_detail_feature_ids", [])
    if not isinstance(book_id, str) or not book_id:
        raise ValueError("ITEM_DETAIL context requires a requested book_id")
    if not isinstance(feature_ids, list) or not all(
        isinstance(feature, str) for feature in feature_ids
    ):
        raise ValueError("ITEM_DETAIL context requires feature IDs")
    singleton = structural_item_detail_selection(
        book_id, feature_ids, "LLM_ADVISOR_POLICY",
    )
    if singleton is not None:
        return singleton

    provider = llm_task_provider(ADVISOR_LLM, "item_detail")
    with use_llm_provider(provider):
        options = llm_options(ADVISOR_LLM, model=model, task="item_detail")
        messages = [
            {"role": "system", "content": ITEM_DETAIL_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    detail_context,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            },
        ]
        schema = item_detail_response_schema(feature_ids)
        request_snapshot = complete_request_snapshot(
            actor=ADVISOR_LLM["actor"],
            task="item_detail",
            context=detail_context,
            messages=messages,
            schema_name="advisor_item_detail_feature",
            schema=schema,
            options=options,
            decision_rule="A2_USER_INITIATED_EFFECTIVE_DETAIL_FEATURE",
        )
        response = complete(
            create_llm_client(),
            actor=ADVISOR_LLM["actor"],
            task="item_detail",
            messages=messages,
            schema_name="advisor_item_detail_feature",
            schema=schema,
            **options,
        )
    raw = response.choices[0].message.content
    usage = response_usage(response)
    finish_reason = getattr(response.choices[0], "finish_reason", None)
    if _is_truncated_output(finish_reason):
        return {
            **_invalid_selection(
                book_id, raw, usage, finish_reason, "TRUNCATED_OUTPUT",
            ),
            "item_detail_request_snapshot": request_snapshot,
        }
    if raw is None or (isinstance(raw, str) and raw.strip().upper() == "NONE"):
        return {
            **_invalid_selection(book_id, raw, usage, finish_reason, "REFUSAL"),
            "item_detail_request_snapshot": request_snapshot,
        }
    try:
        parsed = parse_json_object(raw)
    except ValueError:
        return {
            **_invalid_selection(book_id, raw, usage, finish_reason, "INVALID_OUTPUT"),
            "item_detail_request_snapshot": request_snapshot,
        }
    if set(parsed) != {"feature_id"}:
        return {
            **_invalid_selection(book_id, raw, usage, finish_reason, "INVALID_OUTPUT"),
            "item_detail_request_snapshot": request_snapshot,
        }
    feature_id = parsed["feature_id"]
    if feature_id == "NONE":
        return {
            **_invalid_selection(book_id, raw, usage, finish_reason, "REFUSAL"),
            "item_detail_request_snapshot": request_snapshot,
        }
    if not isinstance(feature_id, str) or feature_id not in feature_ids:
        return {
            **_invalid_selection(book_id, raw, usage, finish_reason, "INVALID_OUTPUT"),
            "item_detail_request_snapshot": request_snapshot,
        }
    return {
        **_valid_selection(book_id, feature_id, "LLM_ADVISOR_POLICY"),
        "attempt_count": 1,
        "logical_call_count": 1,
        "item_detail_request_snapshot": request_snapshot,
        "validation_attempts": [{
            "attempt": 1,
            "stage": "ITEM_DETAIL_SELECTION",
            "validation_status": "VALID",
            "validation_reason": None,
            "response_sha256": sha256(str(raw).encode("utf-8")).hexdigest(),
            "usage": usage,
            "finish_reason": finish_reason,
        }],
    }


def _is_truncated_output(finish_reason):
    return isinstance(finish_reason, str) and finish_reason.lower() in {
        "length",
        "max_tokens",
        "max_output_tokens",
    }
