#!/usr/bin/env python3
"""Make one recorded A2 Planner call to verify its strict action schema.

This is provider QA, not an episode evaluation.  The synthetic public context
has exactly one eligible finite Query key, Q(pace). By default it admits only
Query; ``--all-actions`` instead exercises the complete A2 action union.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.advisor_context import build_advisor_context
from advisor.policy.llm_selector import select_llm_planner
from advisor.selector_contract import assert_advisor_context
from completion import (
    capture_llm_usage,
    llm_response_scope,
    llm_usage_metrics,
    use_llm_response_store,
)
from config import (
    ADVISOR_LLM,
    LLM_PROVIDER_NAMES,
    configure_llm_provider,
    llm_options,
    llm_task_provider,
)
from feature_space import FEATURE_DOMAINS
from session import _initial_session_state
from user import User


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--llm-provider", required=True, choices=LLM_PROVIDER_NAMES,
        help="Must equal the configured Planner task provider.",
    )
    parser.add_argument("--model")
    parser.add_argument(
        "--all-actions",
        action="store_true",
        help="Probe all four A2 Planner action branches in the strict anyOf.",
    )
    parser.add_argument("--llm-mode", choices=("record", "replay"), default="record")
    parser.add_argument("--llm-response-dir", required=True, type=Path)
    return parser.parse_args(argv)


def _probe_context():
    latent = {
        feature_id: values[0]
        for feature_id, values in FEATURE_DOMAINS.items()
    }
    user = User(latent_preferences=latent, user_id="planner-schema-probe")
    user.start_session()
    state = _initial_session_state("Find a science-fiction book", {}, user)
    # pace becomes public after Q0, making exactly Q(pace) eligible.  The
    # remaining 11 ASK domains stay available but are excluded by valid_actions.
    user.reveal_preference("pace", FEATURE_DOMAINS["pace"][0])
    state.update({
        "initiative": "ADVISOR",
        "recommender_round": 1,
        "current_request_id": "Q01",
        "current_request_query": "Find a science-fiction book",
        "books": [{
            "book_id": "PROBE_B01",
            "title": "Public probe book",
            "author": "Probe Author",
            "features": dict(latent),
            "advisor_constraint_violations": [],
        }],
        "exposures": [{
            "exposure_id": "PROBE_E01",
            "book_id": "PROBE_B01",
            "recommender_id": "R1",
            "rank": 1,
            "request_id": "Q01",
            "active": True,
            "seen": False,
            "visible_features": {},
            "violated_constraints": [],
        }],
    })
    context = build_advisor_context(
        state,
        user,
        trigger_type="USER_REQUEST",
        request_reason="CHOICE_FAILED",
    )
    assert_advisor_context(context)
    query_card = next(
        card for card in context["action_cards"]
        if card["action"] == "QUERY_REFORMULATION"
    )
    query_feature_ids = query_card["parameters"]["feature_id"]["allowed_values"]
    if query_feature_ids != ["pace"]:
        raise AssertionError("Probe must expose exactly Q(pace)")
    return context, query_feature_ids


def _query_branch(schema):
    for branch in schema["properties"]["selection"]["anyOf"]:
        if branch["properties"]["action"]["enum"] == ["QUERY_REFORMULATION"]:
            return branch
    raise AssertionError("Planner schema has no QUERY_REFORMULATION branch")


def _probe_report(
    *,
    context,
    valid_actions,
    query_feature_ids,
    selection,
    usage_events,
    provider,
    model,
):
    attempts = selection.get("validation_attempts", [])
    if selection.get("logical_call_count") != 1 or len(attempts) != 1:
        raise RuntimeError("Planner probe did not make exactly one logical call")
    if selection.get("validation_status") != "VALID":
        raise RuntimeError(
            "Planner probe returned invalid output: "
            + str(selection.get("validation_reason"))
        )
    if selection.get("action") not in valid_actions:
        raise RuntimeError("Planner probe selected an unavailable action")
    if valid_actions == ["QUERY_REFORMULATION"] and (
        selection.get("feature_id") not in query_feature_ids
    ):
        raise RuntimeError("Planner probe selected a feature outside Q(pace)")
    attempt = attempts[0]
    snapshot = selection.get("planner_request_snapshot")
    if not isinstance(snapshot, dict):
        raise RuntimeError("Planner probe did not produce a request snapshot")
    query_branch = _query_branch(snapshot["schema"])
    if query_branch["properties"]["feature_id"]["enum"] != query_feature_ids:
        raise RuntimeError("Planner schema QUERY branch does not match Action Card")
    schema_actions = sorted({
        action
        for branch in snapshot["schema"]["properties"]["selection"]["anyOf"]
        for action in branch["properties"]["action"]["enum"]
    })
    if schema_actions != sorted(valid_actions):
        raise RuntimeError("Planner schema branches do not match valid_actions")
    configured = llm_options(ADVISOR_LLM, model=model, task="selector")
    return {
        "method": "single_recorded_planner_schema_provider_probe",
        "source": "SYNTHETIC_PUBLIC_QUERY_ONLY_CONTEXT",
        "provider": provider,
        "model": model,
        "valid_actions": list(valid_actions),
        "query_feature_ids": list(query_feature_ids),
        "selection": {
            "validation_status": selection["validation_status"],
            "validation_reason": selection["validation_reason"],
            "action": selection["action"],
            "feature_id": selection["feature_id"],
            "logical_call_count": selection["logical_call_count"],
        },
        "provider_observation": {
            "schema_name": snapshot["schema_name"],
            "schema": snapshot["schema"],
            "finish_reason": attempt.get("finish_reason"),
            "truncated": attempt.get("finish_reason") in {
                "length", "max_tokens", "max_output_tokens",
            },
            "response_sha256": attempt["response_sha256"],
            "usage": llm_usage_metrics(usage_events),
        },
        "configured_budget": {
            key: configured.get(key)
            for key in ("model", "max_tokens", "temperature", "reasoning_effort")
            if key in configured
        },
        "request_sha256": snapshot["request_sha256"],
        "context_sha256": snapshot["context_sha256"],
    }


def main(argv=None):
    args = parse_args(argv)
    configured_provider = llm_task_provider(ADVISOR_LLM, "selector")
    if args.llm_provider != configured_provider:
        raise ValueError(
            "Planner task provider is " + configured_provider
            + "; pass it as --llm-provider"
        )
    configure_llm_provider(args.llm_provider)
    model = args.model or llm_options(ADVISOR_LLM, task="selector")["model"]
    context, query_feature_ids = _probe_context()
    valid_actions = (
        [
            "STAY_SILENT",
            "PREFERENCE_ELICITATION",
            "GUIDED_REVIEW",
            "QUERY_REFORMULATION",
        ]
        if args.all_actions else ["QUERY_REFORMULATION"]
    )
    scope_identity = json.dumps(
        {
            "provider": args.llm_provider,
            "model": model,
            "query": query_feature_ids,
            "valid_actions": valid_actions,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    usage_events = []
    with use_llm_response_store(args.llm_mode, args.llm_response_dir):
        with capture_llm_usage(usage_events), llm_response_scope(
            "planner_schema_provider_probe_"
            + sha256(scope_identity.encode("utf-8")).hexdigest()
        ):
            selection = select_llm_planner(
                valid_actions=valid_actions,
                trigger_type="USER_REQUEST",
                request_reason="CHOICE_FAILED",
                advisor_context=context,
                model=model,
            )
    report = _probe_report(
        context=context,
        valid_actions=valid_actions,
        query_feature_ids=query_feature_ids,
        selection=selection,
        usage_events=usage_events,
        provider=args.llm_provider,
        model=model,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(args.output.resolve())
    print(
        "planner_schema_probe: "
        f"status={report['selection']['validation_status']} "
        f"action={report['selection']['action']} "
        f"feature={report['selection']['feature_id']} "
        f"calls={report['selection']['logical_call_count']}"
    )


if __name__ == "__main__":
    main()
