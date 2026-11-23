#!/usr/bin/env python3
"""Make exactly one recorded ITEM_DETAIL specialist call for provider QA.

This is a schema and cost probe, not an episode or architecture evaluation.
It chooses the first deterministic current-contract detail context whose
effective domain has at least two features, so an LLM call is required.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.policy.item_detail import select_llm_item_detail_feature
from advisor.selector_model_evaluation import extract_frozen_item_detail_contexts
from advisor.selector_contract import assert_advisor_context
from completion import (
    capture_llm_usage,
    llm_response_scope,
    llm_usage_metrics,
    use_llm_response_store,
)
from config import ADVISOR_LLM, LLM_PROVIDER_NAMES, configure_llm_provider, llm_options


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs-dir", type=Path)
    source.add_argument(
        "--fixture",
        type=Path,
        help="Public ITEM_DETAIL context used only for this provider probe.",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--llm-provider", required=True, choices=LLM_PROVIDER_NAMES)
    parser.add_argument("--model", required=True)
    parser.add_argument("--llm-mode", choices=("record", "replay"), default="record")
    parser.add_argument("--llm-response-dir", required=True, type=Path)
    return parser.parse_args(argv)


def _probe_context(*, runs_dir=None, fixture=None):
    if fixture is not None:
        detail_context = json.loads(fixture.read_text(encoding="utf-8"))
        assert_advisor_context({"item_detail_context": detail_context})
        candidates = [{
            "source": {
                "kind": "SYNTHETIC_PROVIDER_CONTRACT_PROBE",
                "fixture": str(fixture),
            },
            "detail_context": detail_context,
        }]
    elif runs_dir is not None:
        candidates = extract_frozen_item_detail_contexts(runs_dir, 1)
    else:
        raise ValueError("ITEM_DETAIL probe requires --runs-dir or --fixture")
    candidates = [
        context for context in candidates
        if len(context["detail_context"]["effective_detail_feature_ids"]) >= 2
    ]
    if not candidates:
        raise ValueError(
            "No current-contract ITEM_DETAIL context with |D_eff| >= 2 found"
        )
    return candidates[0]


def _public_probe_report(context, selection, usage_events, *, provider, model):
    attempts = selection.get("validation_attempts", [])
    if selection.get("logical_call_count") != 1 or len(attempts) != 1:
        raise RuntimeError("ITEM_DETAIL probe did not make exactly one logical call")
    attempt = attempts[0]
    snapshot = selection.get("item_detail_request_snapshot")
    if not isinstance(snapshot, dict):
        raise RuntimeError("ITEM_DETAIL probe did not produce a request snapshot")
    detail_context = context["detail_context"]
    configured = llm_options(ADVISOR_LLM, model=model, task="item_detail")
    return {
        "method": "single_recorded_item_detail_provider_probe",
        "source": context["source"],
        "provider": provider,
        "model": model,
        "effective_detail_feature_ids": list(
            detail_context["effective_detail_feature_ids"]
        ),
        "effective_domain_size": len(
            detail_context["effective_detail_feature_ids"]
        ),
        "selection": {
            "validation_status": selection["validation_status"],
            "validation_reason": selection["validation_reason"],
            "feature_id": selection.get("feature_id"),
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
    }


def main(argv=None):
    args = parse_args(argv)
    context = _probe_context(runs_dir=args.runs_dir, fixture=args.fixture)
    configure_llm_provider(args.llm_provider)
    scope_identity = json.dumps(
        {"source": context["source"], "provider": args.llm_provider, "model": args.model},
        ensure_ascii=False,
        sort_keys=True,
    )
    usage_events = []
    with use_llm_response_store(args.llm_mode, args.llm_response_dir):
        with capture_llm_usage(usage_events), llm_response_scope(
            "item_detail_provider_probe_"
            + sha256(scope_identity.encode("utf-8")).hexdigest()
        ):
            selection = select_llm_item_detail_feature(
                context["detail_context"], model=args.model,
            )
    report = _public_probe_report(
        context,
        selection,
        usage_events,
        provider=args.llm_provider,
        model=args.model,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(args.output.resolve())
    print(
        "item_detail_probe: "
        f"domain={report['effective_domain_size']} "
        f"status={report['selection']['validation_status']} "
        f"calls={report['selection']['logical_call_count']}"
    )


if __name__ == "__main__":
    main()
