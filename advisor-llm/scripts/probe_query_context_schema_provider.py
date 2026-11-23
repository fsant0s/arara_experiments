#!/usr/bin/env python3
"""Make one recorded query-context extractor call to verify its strict schema.

This is provider QA, not an episode preparation.  It sends exactly the
extractor's first request for one frozen request (by default
GOODREADS:24893092, whose Q0 failed under the former union-of-values schema),
without the extractor's second attempt and without SDK transport retries. The
report states whether the provider accepted the per-feature schema, the output,
its finish reason, tokens, cost, and how both validation lines judge it.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.context.query_context import (
    QUERY_CONTEXT_EXTRACTION_PROMPT,
    QUERY_CONTEXT_SCHEMA,
    _validate_structured_output_schema,
    _validate_context,
)
from completion import (
    capture_llm_usage,
    complete,
    llm_response_scope,
    llm_usage_metrics,
    parse_json_object,
    use_llm_response_store,
)
from config import ADVISOR_LLM, LLM_PROVIDER_NAMES, configure_llm_provider, llm_options
from create_episode import request_query
from dataset import SPLITS, load_frozen_split
from experiment.snapshot import environment_version
from llm_client import create_llm_client


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--llm-provider", choices=LLM_PROVIDER_NAMES, default="openrouter")
    parser.add_argument("--model")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "datasets" / "goodreads")
    parser.add_argument("--split", choices=SPLITS, default="development")
    parser.add_argument("--record-id", default="24893092")
    parser.add_argument("--llm-mode", choices=("record", "replay"), default="record")
    parser.add_argument("--llm-response-dir", required=True, type=Path)
    return parser.parse_args(argv)


def probe_messages(query):
    """The extractor's first-attempt messages, with no retry turn."""
    return [
        {"role": "system", "content": QUERY_CONTEXT_EXTRACTION_PROMPT},
        {"role": "user", "content": query},
    ]


def schema_sha256():
    return sha256(
        json.dumps(QUERY_CONTEXT_SCHEMA, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def judge_output(raw, query):
    """Apply the strict schema and the validator once, without any repair."""
    try:
        data = parse_json_object(raw)
    except ValueError as error:
        return {"json": False, "schema_valid": False, "validator": str(error), "extracted": None}
    try:
        _validate_structured_output_schema(data)
        schema_valid = True
    except ValueError:
        schema_valid = False
    try:
        extracted = _validate_context(json.loads(json.dumps(data)), query)
        validator = "VALID"
    except ValueError as error:
        extracted = None
        validator = str(error)
    return {"json": True, "schema_valid": schema_valid, "validator": validator, "extracted": extracted}


def probe_report(*, request, query, provider, options, response, error, usage_events):
    if len(usage_events) != 1:
        raise RuntimeError("The probe must make exactly one provider call")
    status_code = getattr(error, "status_code", None)
    choice = response.choices[0] if response is not None else None
    raw = choice.message.content if choice is not None else None
    finish_reason = getattr(choice, "finish_reason", None) if choice is not None else None
    return {
        "method": "single_recorded_query_context_schema_provider_probe",
        "request": {
            "dataset": request["source"]["dataset"],
            "record_id": request["source"]["record_id"],
            "query_sha256": sha256(query.encode("utf-8")).hexdigest(),
        },
        "provider": provider,
        "task_options": options,
        "schema_sha256": schema_sha256(),
        "environment_version_sha256": environment_version()["sha256"],
        "provider_observation": {
            "call_status": "OK" if response is not None else "ERROR",
            # Only an explicit request rejection says the schema was refused;
            # timeouts or transport errors leave acceptance undetermined.
            "schema_accepted": (
                True if response is not None
                else False if status_code in {400, 422}
                else None
            ),
            "http_status": status_code,
            "error": None if error is None else f"{type(error).__name__}: {error}",
            "finish_reason": finish_reason,
            "truncated": finish_reason in {"length", "max_tokens", "max_output_tokens"},
            "raw_output": raw,
            "usage": llm_usage_metrics(usage_events),
        },
        "validation": None if raw is None else judge_output(raw, query),
    }


def main(argv=None):
    args = parse_args(argv)
    configure_llm_provider(args.llm_provider)
    options = llm_options(ADVISOR_LLM, model=args.model, task="query_context")
    split = load_frozen_split(args.dataset_root, args.split)
    request = next(
        (item for item in split["requests"] if item["source"]["record_id"] == args.record_id),
        None,
    )
    if request is None:
        raise ValueError(f"{args.record_id} is not in the {args.split} split")
    query = request_query(request)
    scope_identity = json.dumps(
        {
            "provider": args.llm_provider,
            "model": options["model"],
            "request": [split["dataset"], args.record_id],
            "schema_sha256": schema_sha256(),
        },
        sort_keys=True,
    )
    usage_events = []
    response = error = None
    with (
        use_llm_response_store(args.llm_mode, args.llm_response_dir),
        capture_llm_usage(usage_events),
        llm_response_scope(
            "query_context_schema_provider_probe_"
            + sha256(scope_identity.encode("utf-8")).hexdigest()
        ),
    ):
        try:
            response = complete(
                create_llm_client().with_options(max_retries=0),
                actor=ADVISOR_LLM["actor"],
                task="query_context",
                messages=probe_messages(query),
                **options,
                schema_name="query_context",
                schema=QUERY_CONTEXT_SCHEMA,
            )
        except Exception as caught:
            error = caught
    report = probe_report(
        request=request,
        query=query,
        provider=args.llm_provider,
        options=options,
        response=response,
        error=error,
        usage_events=usage_events,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    observation = report["provider_observation"]
    validation = report["validation"] or {}
    usage = observation["usage"]
    print(args.output.resolve())
    print(
        "query_context_schema_probe: "
        f"call={observation['call_status']} schema_accepted={observation['schema_accepted']} "
        f"finish={observation['finish_reason']} schema_valid={validation.get('schema_valid')} "
        f"validator={validation.get('validator')} tokens={usage.get('llm_total_tokens')} "
        f"cost_usd={usage.get('llm_cost_usd')}"
    )
    return 0 if observation["schema_accepted"] and validation.get("validator") == "VALID" else 1


if __name__ == "__main__":
    raise SystemExit(main())
